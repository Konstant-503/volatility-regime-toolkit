#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vol_overlay.py
--------------
Сайзинг-оверлей (vol-targeting) поверх ЛЮБОГО потока доходностей.

Стоит на том, что у нас пережило OOS: воля прогнозируема и режимы
разделяют forward-риск. Размер позиции = target_vol / forecast_vol
(прогноз — трейлинг-реализованная воля, причинно, со сдвигом на день).
В stress/crash экспозиция автоматически режется, в normal растёт —
риск портфеля держится примерно постоянным.

ЧЕСТНО: оверлей стабилизирует риск, режет ЗАТЯЖНЫЕ просадки и хвост
распределения, улучшает риск-профиль. Но первый ГЭП-удар не лечит
(размер ставится по вчерашней воле, а скачок приходит из спокойствия).
И на нулевом по краю потоке он управляет риском, а не делает деньги —
его дом поверх стратегии/беты, у которой экспозиция уже осмысленна.

Универсален: --returns CSV (колонки date,ret) подложит твою стратегию.
По умолчанию демонстрация на BTC long (бета).

Запуск:
  python vol_overlay.py --symbol BTCUSDT --split 2026-01-02
  python vol_overlay.py --returns my_strategy.csv --split 2026-01-02
"""

import argparse
import sys
import time
import numpy as np
import pandas as pd

BYBIT = "https://api.bybit.com"


def _get(url, params, max_retry=5):
    import requests
    for a in range(max_retry):
        r = requests.get(url, params=params, timeout=20)
        if r.status_code == 200 and "result" in r.json():
            return r.json()["result"]
        time.sleep(1.0 + a)
    raise RuntimeError(f"HTTP {url}: {r.text[:150]}")


def download_daily(symbol, category="linear"):
    rows, end = [], None
    while True:
        p = {"category": category, "symbol": symbol, "interval": "D", "limit": 1000}
        if end is not None:
            p["end"] = end
        lst = _get(BYBIT + "/v5/market/kline", p).get("list", [])
        if not lst:
            break
        rows.extend(lst)
        ne = sorted(int(x[0]) for x in lst)[0] - 1
        if end is not None and ne >= end:
            break
        end = ne
        if len(lst) < 1000:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["start", "o", "h", "l", "c", "v", "to"]).drop_duplicates("start")
    df["date"] = pd.to_datetime(df["start"].astype("int64"), unit="ms", utc=True).dt.date
    df["close"] = df["c"].astype(float)
    return df[["date", "close"]].sort_values("date").reset_index(drop=True)


def metrics(ret):
    ret = np.asarray(ret, float)
    ret = ret[~np.isnan(ret)]
    if len(ret) < 5:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan, maxdd=np.nan, worst=np.nan, q05=np.nan)
    ann_ret = np.mean(ret) * 365
    ann_vol = np.std(ret) * np.sqrt(365)
    cum = np.cumprod(1 + np.clip(ret, -0.95, None))
    dd = cum / np.maximum.accumulate(cum) - 1
    return dict(ann_ret=ann_ret, ann_vol=ann_vol,
                sharpe=ann_ret / ann_vol if ann_vol > 0 else np.nan,
                maxdd=dd.min(), worst=ret.min(), q05=np.quantile(ret, 0.05))


def show(name, m):
    print(f"  {name:>10} | ann_ret={m['ann_ret']:>+7.1%} | ann_vol={m['ann_vol']:>6.1%} | "
          f"Sharpe={m['sharpe']:>+5.2f} | maxDD={m['maxdd']:>+7.1%} | "
          f"worst_day={m['worst']:>+6.1%} | q05={m['q05']:>+6.2%}")


def regime_label(rv_pct, ret1):
    if (ret1 < -0.08) or (rv_pct >= 0.90):
        return "crash"
    if rv_pct >= 0.66:
        return "stress"
    return "normal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--returns", default=None, help="CSV с колонками date,ret (твоя стратегия)")
    ap.add_argument("--split", default="2026-01-02")
    ap.add_argument("--span", type=int, default=20, help="окно прогноза волы (дней)")
    ap.add_argument("--cap", type=float, default=1.0, help="макс. плечо (1.0 = только срезать риск, не наращивать)")
    args = ap.parse_args()

    print("Качаю daily BTC...")
    px = download_daily(args.symbol)
    px["btc_ret"] = px["close"].pct_change()

    # базовый поток доходностей
    if args.returns:
        ext = pd.read_csv(args.returns)
        ext["date"] = pd.to_datetime(ext["date"]).dt.date
        d = pd.merge(px, ext[["date", "ret"]], on="date", how="inner")
        d["base_ret"] = d["ret"]
        base_name = "стратегия"
    else:
        d = px.copy()
        d["base_ret"] = d["btc_ret"]
        base_name = "BTC long"

    # прогноз волы из ЦЕНЫ BTC (трейлинг, причинно), общий риск-измеритель
    d["fvol"] = d["btc_ret"].rolling(args.span).std() * np.sqrt(365)
    d["fvol_lag"] = d["fvol"].shift(1)               # вчерашний прогноз -> без заглядывания
    d["tvol"] = d["fvol_lag"].rolling(252, min_periods=60).median()  # адаптивный target, причинно
    d["rv_pct"] = d["fvol"].rolling(365, min_periods=60).apply(lambda w: (w.iloc[-1] >= w).mean())
    d["regime"] = [regime_label(p, r) for p, r in zip(d["rv_pct"], d["btc_ret"])]
    d = d.dropna(subset=["base_ret", "fvol_lag", "tvol"]).reset_index(drop=True)

    sd = pd.to_datetime(args.split).date()
    is_mask = d["date"] < sd
    # АДАПТИВНЫЙ target (трейлинг-медиана волы) + cap: scale = clip(target/вола, 0, cap)
    d["scale"] = np.clip(d["tvol"] / d["fvol_lag"], 0.0, args.cap)
    d["ov_ret"] = d["scale"] * d["base_ret"]

    print(f"База: {base_name} | target=адаптивная трейлинг-медиана волы | "
          f"cap={args.cap} ({'только режет' if args.cap <= 1 else 'может наращивать'}) | "
          f"среднее плечо={d['scale'].mean():.2f}\n")

    for tag, g in [("IN-SAMPLE", d[is_mask]), ("OUT-OF-SAMPLE", d[~is_mask])]:
        print("=" * 86)
        print(f"{tag}  (дней: {len(g)})")
        print("=" * 86)
        show("база", metrics(g["base_ret"]))
        show("оверлей", metrics(g["ov_ret"]))
        # среднее плечо по режимам — проверка, что оверлей делает что должен
        sc = g.groupby("regime")["scale"].mean()
        print("  среднее плечо по режимам: " +
              "  ".join(f"{k}={sc.get(k, float('nan')):.2f}" for k in ["normal", "stress", "crash"]))
        print()

    print("=" * 86)
    print("КАК ЧИТАТЬ")
    print("=" * 86)
    print("""\
  - ann_vol оверлея должна быть стабильнее и ниже, maxDD — мельче,
    q05 (хвост дневной доходности) — менее экстремальным. Sharpe обычно
    чуть лучше или схожий: оверлей улучшает РИСК, не доходность.
  - worst_day улучшается слабо — это и есть гэп-предел: в одиночный
    скачок входишь полным по вчерашней воле размером. Честно и ожидаемо.
  - среднее плечо: normal высокое, crash низкое -> оверлей делает ровно
    то, что должен (режет риск там, где forward-воля выше).
  - На потоке без края оверлей лишь управляет риском. Подложи через
    --returns доходности стратегии с реальным краем — и он улучшит её
    профиль (просадки, хвост), а не создаст прибыль из ничего.
""")


if __name__ == "__main__":
    sys.exit(main())
