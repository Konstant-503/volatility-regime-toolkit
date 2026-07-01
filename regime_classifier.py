#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
regime_classifier.py
--------------------
ФИЛЬТР ВЫЖИВАНИЯ, не поиск альфы. Классифицируем режим (normal / stress /
crash) по СОВРЕМЕННЫМ стресс-признакам (без заглядывания вперёд) и
проверяем, годен ли он как hard-filter "где торговать можно, где нельзя".

Что проверяем (это и есть честный тест фильтра):
  1) УСТОЙЧИВОСТЬ: режим сегодня предсказывает режим завтра? (если воля
     кластеризуется — да, и тогда на режим можно действовать).
  2) РАЗДЕЛЕНИЕ РИСКА (не доходности!): forward-воля и forward-просадка
     должны резко расти от normal к crash. Доходность по режимам —
     печатаем честно, но не ждём чистого разделения (направление мёртво).
  3) ЗАХВАТ ХВОСТА: какая доля худших forward-исходов уже была в
     stress/crash на момент сигнала? Высокая = фильтр выводит из-под
     катка; около базовой ставки = хвост приходит из 'normal' (скачок,
     который не предвидеть).
  4) Всё это держится на OOS.

Признаки режима (только прошлое): краткосрочная realized vol и её
перцентиль за трейлинг-год; недавняя просадка; уровень DVOL; дневной
обвал. Правила простые и пред-регистрированные — не тюнить под результат.

Запуск:
  python regime_classifier.py --symbol BTCUSDT --split 2026-01-02
"""

import argparse
import sys
import time
import numpy as np
import pandas as pd

BYBIT = "https://api.bybit.com"
DERIBIT = "https://www.deribit.com/api/v2"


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


def download_dvol(currency="BTC", start_year=2021):
    cur = int(pd.Timestamp(f"{start_year}-01-01", tz="UTC").timestamp() * 1000)
    now = int(pd.Timestamp.utcnow().timestamp() * 1000)
    step = 300 * 86400 * 1000
    rows = []
    while cur < now:
        end = min(cur + step, now)
        res = _get(DERIBIT + "/public/get_volatility_index_data",
                   {"currency": currency, "start_timestamp": cur, "end_timestamp": end, "resolution": "1D"})
        rows.extend(res.get("data", []))
        cur = end + 1
        time.sleep(0.1)
    df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "dvol"]).drop_duplicates("ts")
    df["date"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True).dt.date
    return df[["date", "dvol"]].sort_values("date").reset_index(drop=True)


def annvol(x):
    return np.std(x) * np.sqrt(365) * 100 if len(x) > 1 else np.nan


def build(symbol, with_dvol=True):
    d = download_daily(symbol)
    d["ret"] = np.log(d["close"]).diff()
    r = d["ret"].values; n = len(d)
    # СОВРЕМЕННЫЕ признаки (только прошлое)
    d["rv7"] = [annvol(r[max(0, i - 6):i + 1]) for i in range(n)]
    d["rv_pct"] = d["rv7"].rolling(365, min_periods=60).apply(
        lambda w: (w.iloc[-1] >= w).mean(), raw=False)        # перцентиль за трейлинг-год
    d["ret1"] = d["ret"]
    # недавняя просадка за 7 дней
    dd = []
    for i in range(n):
        seg = d["close"].values[max(0, i - 6):i + 1]
        dd.append((seg.min() / seg.max() - 1) if len(seg) > 1 else 0.0)
    d["dd7"] = dd
    if with_dvol:
        try:
            dv = download_dvol("BTC")
            d = pd.merge(d, dv, on="date", how="left")
        except Exception as e:
            print(f"[DVOL недоступен: {e}] — режим по цене"); d["dvol"] = np.nan
    else:
        d["dvol"] = np.nan

    # ПРАВИЛА (пред-регистрированы)
    def regime(x):
        if (x.ret1 < -0.08) or (x.rv_pct >= 0.90):
            return "crash"
        if x.rv_pct >= 0.66:
            return "stress"
        return "normal"
    d["regime"] = d.apply(regime, axis=1)

    # forward-метрики РИСКА (7 дней вперёд)
    fwd_vol, fwd_dd, fwd_ret = [], [], []
    for i in range(n):
        w = r[i + 1:i + 8]
        seg = d["close"].values[i + 1:i + 8]
        fwd_vol.append(annvol(w) if len(w) == 7 else np.nan)
        fwd_dd.append((seg.min() / d["close"].values[i] - 1) if len(seg) == 7 else np.nan)
        fwd_ret.append((seg[-1] / d["close"].values[i] - 1) if len(seg) == 7 else np.nan)
    d["fwd_vol"], d["fwd_dd"], d["fwd_ret"] = fwd_vol, fwd_dd, fwd_ret
    d["regime_next"] = d["regime"].shift(-1)
    return d.dropna(subset=["rv_pct"]).reset_index(drop=True)


ORDER = ["normal", "stress", "crash"]


def validate(d, tag):
    b = d.dropna(subset=["fwd_vol", "fwd_dd", "fwd_ret"])
    print("=" * 66)
    print(f"БЛОК: {tag}   (дней: {len(b)})")
    print("=" * 66)
    if len(b) == 0:
        print("  пусто"); return
    # доли режимов
    sh = b["regime"].value_counts(normalize=True)
    print("  доли режимов: " + "  ".join(f"{k}={sh.get(k,0):.2f}" for k in ORDER))
    # устойчивость
    print("\n  Устойчивость P(завтра тот же режим):")
    for k in ORDER:
        g = b[b["regime"] == k]
        if len(g):
            p = (g["regime_next"] == k).mean()
            print(f"    {k:>7}: {p:.2f}  (n={len(g)})")
    # разделение РИСКА
    print(f"\n  {'режим':>7} | {'fwd vol ср':>10} | {'fwd worst dd ср':>15} | {'fwd ret ср':>10}")
    for k in ORDER:
        g = b[b["regime"] == k]
        if len(g):
            print(f"  {k:>7} | {g['fwd_vol'].mean():>9.1f}% | {g['fwd_dd'].mean():>14.2%} | {g['fwd_ret'].mean():>+9.2%}")
    # захват хвоста
    thr = b["fwd_ret"].quantile(0.05)              # худшие 5% forward-исходов
    tail = b[b["fwd_ret"] <= thr]
    base = (b["regime"] != "normal").mean()
    caught = (tail["regime"] != "normal").mean()
    print(f"\n  ЗАХВАТ ХВОСТА (худшие 5% forward-доходности, порог {thr:.1%}):")
    print(f"    доля хвоста, уже бывшая в stress/crash: {caught:.2f}")
    print(f"    базовая доля stress/crash вообще       : {base:.2f}")
    print(f"    -> lift {caught - base:+.2f}: насколько фильтр концентрирует хвост")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--split", default="2026-01-02")
    ap.add_argument("--no-dvol", action="store_true")
    args = ap.parse_args()

    print("Качаю daily BTC" + ("" if args.no_dvol else " + DVOL") + "...")
    d = build(args.symbol, with_dvol=not args.no_dvol)
    print(f"Данные {d['date'].min()}..{d['date'].max()}\n")

    validate(d, "ВСЯ ИСТОРИЯ")
    sd = pd.to_datetime(args.split).date()
    validate(d[d["date"] < sd], f"IN-SAMPLE (< {args.split})")
    validate(d[d["date"] >= sd], f"OUT-OF-SAMPLE (>= {args.split})")

    print("\n" + "=" * 66)
    print("ЧТО ЭТО ЗНАЧИТ")
    print("=" * 66)
    print("""\
  - Устойчивость высокая (>0.6) и разделение РИСКА явное (fwd vol и
    worst dd резко растут normal->crash), причём на OOS — значит режим
    реальный и actionable: запрет торговли в stress/crash = меньше
    экспозиции к хаосу. Это рабочий фильтр выживания.
  - Захват хвоста: lift>0 и большой -> фильтр выводит из-под катка.
    lift около нуля -> худшие дни приходят из 'normal' (скачок-начало,
    который не предвидеть), и тогда фильтр режет затяжной стресс, но
    не первый удар. Это честный предел.
  - fwd_ret по режимам, скорее всего, без чистого знака — это ожидаемо:
    режим говорит про РИСК, а не про направление. Фильтр не делает
    денег сам; он бережёт капитал стратегии, у которой край уже есть.
""")


if __name__ == "__main__":
    sys.exit(main())
