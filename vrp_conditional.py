#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vrp_conditional.py
------------------
Соединяем два выживших результата:
  A) HAR-прогноз realized vol (он пережил OOS);
  B) variance risk premium (implied DVOL систематически > realized, но
     среднее заложник хвоста).

Идея: продавать волу НЕ всегда, а только когда implied (DVOL) заметно
выше НАШЕГО прогноза realized — т.е. когда премия по нашей же модели
толстая. Стоять в стороне, когда тонкая; покупать волу, когда implied
ниже прогноза.

Главная проверка — не только среднее, но ХВОСТ:
  в дни крупного убытка продавца (actual VRP < -10) фильтр держал нас
  в шорте (ловушка — мы максимально проданы прямо в шип) или вывел в
  сторону/в лонг (укрощает хвост)?

Пред-регистрация: прогноз realized_fwd30 ~ rv(5d)+rv(22d)+rv(60d),
бета учится на IS; порог thr=0 (продаём, когда implied>прогноза). НЕ
тюнить порог под результат.

Запуск:
  python vrp_conditional.py --symbol BTCUSDT --split 2026-01-02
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
    return np.std(x) * np.sqrt(365) * 100


def stats(v, tag, pos=None):
    if len(v) == 0:
        print(f"  [{tag}] пусто"); return
    line = (f"  [{tag:>4}] n={len(v):>4}  mean={np.mean(v):+6.2f}  median={np.median(v):+6.2f}  "
            f"%>0={np.mean(np.array(v) > 0):.2f}  worst={np.min(v):+7.2f}  %<-10={np.mean(np.array(v) < -10):.2f}")
    if pos is not None:
        line += f"  %время_в_позиции={np.mean(np.array(pos) != 0):.2f}"
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--split", default="2026-01-02")
    ap.add_argument("--thr", type=float, default=0.0, help="порог edge=DVOL-прогноз для продажи волы")
    args = ap.parse_args()

    print("Качаю daily BTC + DVOL...")
    px = download_daily(args.symbol)
    dv = download_dvol("BTC")
    d = pd.merge(px, dv, on="date", how="inner").sort_values("date").reset_index(drop=True)
    d["ret"] = np.log(d["close"]).diff()

    # признаки (только прошлое) и таргет (forward 30д realized)
    r = d["ret"].values
    n = len(d)
    rv5 = [annvol(r[max(0, i - 5 + 1):i + 1]) if i >= 5 else np.nan for i in range(n)]
    rv22 = [annvol(r[max(0, i - 22 + 1):i + 1]) if i >= 22 else np.nan for i in range(n)]
    rv60 = [annvol(r[max(0, i - 60 + 1):i + 1]) if i >= 60 else np.nan for i in range(n)]
    fwd = [annvol(r[i + 1:i + 31]) if i + 31 <= n else np.nan for i in range(n)]
    d["rv5"], d["rv22"], d["rv60"], d["rv_fwd30"] = rv5, rv22, rv60, fwd
    d["actual_vrp"] = d["dvol"] - d["rv_fwd30"]
    d = d.dropna(subset=["rv5", "rv22", "rv60", "rv_fwd30", "dvol"]).reset_index(drop=True)

    sd = pd.to_datetime(args.split).date()
    is_mask = d["date"] < sd
    is_, oos = d[is_mask], d[~is_mask]

    # прогноз forward-realized: бета учится на IS
    Xi = np.column_stack([np.ones(len(is_)), is_["rv5"], is_["rv22"], is_["rv60"]])
    beta, *_ = np.linalg.lstsq(Xi, is_["rv_fwd30"].values, rcond=None)
    Xall = np.column_stack([np.ones(len(d)), d["rv5"], d["rv22"], d["rv60"]])
    d["forecast"] = Xall @ beta
    d["edge"] = d["dvol"] - d["forecast"]              # implied минус НАШ прогноз
    d["pos"] = np.where(d["edge"] > args.thr, 1, np.where(d["edge"] < -args.thr, -1, 0))
    d["strat"] = d["pos"] * d["actual_vrp"]            # short vol PnL = +VRP

    is_, oos = d[d["date"] < sd], d[d["date"] >= sd]

    print(f"\nDVOL {d['date'].min()}..{d['date'].max()}  (окна 30д перекрываются: "
          f"эфф. независимых ~ IS {int(len(is_)/30)}, OOS {int(len(oos)/30)})")

    print("\n" + "=" * 64)
    print("БЕЗУСЛОВНАЯ продажа волы (всегда short) = actual VRP")
    print("=" * 64)
    stats(is_["actual_vrp"].values, "IS")
    stats(oos["actual_vrp"].values, "OOS")

    print("\n" + "=" * 64)
    print(f"УСЛОВНАЯ (short если DVOL-прогноз>{args.thr}, flat если ~0, long если < -{args.thr})")
    print("=" * 64)
    stats(is_["strat"].values, "IS", is_["pos"].values)
    stats(oos["strat"].values, "OOS", oos["pos"].values)

    # диагностика хвоста: в дни крупного убытка продавца — где мы были?
    print("\n" + "=" * 64)
    print("ДИАГНОСТИКА ХВОСТА: дни actual_vrp < -10 (продавец влетает)")
    print("=" * 64)
    for tag, g in [("IS", is_), ("OOS", oos)]:
        bad = g[g["actual_vrp"] < -10]
        if len(bad) == 0:
            print(f"  [{tag}] таких дней нет"); continue
        short_in = np.mean(bad["pos"].values == 1)
        print(f"  [{tag}] дней={len(bad):>4}  доля,где мы в ШОРТЕ (под убытком)={short_in:.2f}  "
              f"(низкая = фильтр выводит из-под катка; высокая = ловушка)")
    print("""
  Как читать:
   - Условное среднее должно быть ВЫШЕ безусловного, а worst и %<-10 —
     МЕНЬШЕ. Тогда фильтр реально укрощает хвост.
   - Но если в дни actual_vrp<-10 мы в шорте часто (доля высокая) —
     значит HAR не видит шипов (перед крахом realized низкая ->
     прогноз низкий -> edge большой -> мы максимально проданы в шип).
     Это известная ловушка продажи волы, и тогда фильтр не спасает.
   - И всё это должно держаться на OOS (помни про ~эфф. независимых).
""")


if __name__ == "__main__":
    sys.exit(main())
