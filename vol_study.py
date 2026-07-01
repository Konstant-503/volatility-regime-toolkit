#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vol_study.py
------------
Смена таргета: НЕ направление, а ВОЛАТИЛЬНОСТЬ — единственное, что в наших
данных раз за разом выглядело прогнозируемым.

Часть A — прогнозируема ли realized vol вне выборки?
  Модель HAR (дневная + недельная + месячная воля -> следующая) против
  наивного "завтра = сегодня". Метрика: OOS R². Чистый ценовой тест.

Часть B — есть ли variance risk premium (VRP)?
  VRP = implied (индекс DVOL Deribit, 30д annualized %) - последующая
  realized 30д. Если устойчиво >0 и держится через режим — продажа волы
  имеет +EV (но с толстым левым хвостом: смотри worst-строки).

Данные: Bybit kline (realized) + Deribit DVOL (implied).

Запуск:
  python vol_study.py --symbol BTCUSDT --split 2026-01-02
  (часть A берёт hourly из trend_cache; B качает daily + DVOL)
"""

import argparse
import os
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
        if r.status_code == 200:
            j = r.json()
            if "result" in j:
                return j["result"]
        time.sleep(1.0 + a)
    raise RuntimeError(f"HTTP error {url}: {r.text[:200]}")


# ----------------------------- DATA -----------------------------
def download_kline(symbol, interval, category="linear"):
    rows, end = [], None
    while True:
        p = {"category": category, "symbol": symbol, "interval": interval, "limit": 1000}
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
    df["ts"] = pd.to_datetime(df["start"].astype("int64"), unit="ms", utc=True)
    df["close"] = df["c"].astype(float)
    return df[["ts", "close"]].sort_values("ts").reset_index(drop=True)


def download_dvol(currency="BTC", start_year=2021):
    cur = int(pd.Timestamp(f"{start_year}-01-01", tz="UTC").timestamp() * 1000)
    now = int(pd.Timestamp.utcnow().timestamp() * 1000)
    step = 300 * 86400 * 1000  # окна по ~300 дней
    rows = []
    while cur < now:
        end = min(cur + step, now)
        res = _get(DERIBIT + "/public/get_volatility_index_data",
                   {"currency": currency, "start_timestamp": cur,
                    "end_timestamp": end, "resolution": "1D"})
        data = res.get("data", [])
        if data:
            rows.extend(data)
        cur = end + 1
        time.sleep(0.1)
    df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "dvol"]).drop_duplicates("ts")
    df["date"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True).dt.date
    return df[["date", "dvol"]].sort_values("date").reset_index(drop=True)


# ----------------------------- PART A: HAR -----------------------------
def daily_realized_vol(px_hourly):
    d = px_hourly.copy()
    d["ret"] = np.log(d["close"]).diff()
    d["date"] = d["ts"].dt.date
    # дневная реализованная дисперсия = сумма квадратов часовых логдоходностей
    rv = d.groupby("date")["ret"].apply(lambda x: np.sum(x.dropna() ** 2))
    ann = np.sqrt(rv * 365) * 100.0   # annualized %
    return ann.rename("rv").reset_index()


def har_oos(rv_df, split_date):
    d = rv_df.copy()
    d["rv_w"] = d["rv"].rolling(5).mean()
    d["rv_m"] = d["rv"].rolling(22).mean()
    d["target"] = d["rv"].shift(-1)
    d = d.dropna().reset_index(drop=True)
    sd = pd.to_datetime(split_date).date()
    is_ = d[d["date"] < sd]; oos = d[d["date"] >= sd]

    def fit_pred(tr, te):
        X = np.column_stack([np.ones(len(tr)), tr["rv"], tr["rv_w"], tr["rv_m"]])
        y = tr["target"].values
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        Xe = np.column_stack([np.ones(len(te)), te["rv"], te["rv_w"], te["rv_m"]])
        return Xe @ beta

    def r2(y, yhat):
        ss = np.sum((y - yhat) ** 2); st = np.sum((y - y.mean()) ** 2)
        return 1 - ss / st if st > 0 else np.nan

    pred_is = fit_pred(is_, is_)
    pred_oos = fit_pred(is_, oos)
    naive_oos = oos["rv"].values  # "завтра = сегодня"
    print("=" * 60)
    print("ЧАСТЬ A: прогнозируемость realized vol (HAR)")
    print("=" * 60)
    print(f"  IS  R² (HAR)            : {r2(is_['target'].values, pred_is):+.3f}")
    print(f"  OOS R² (HAR)            : {r2(oos['target'].values, pred_oos):+.3f}")
    print(f"  OOS R² (наив: завтра=сегодня): {r2(oos['target'].values, naive_oos):+.3f}")
    print(f"  corr(прогноз, факт) OOS : {np.corrcoef(pred_oos, oos['target'].values)[0,1]:+.3f}")
    print("  -> Если OOS R² заметно >0, воля прогнозируема (в отличие от направления).\n")


# ----------------------------- PART B: VRP -----------------------------
def vrp(px_daily, dvol_df, split_date):
    d = px_daily.copy()
    d["date"] = d["ts"].dt.date
    d["ret"] = np.log(d["close"]).diff()
    # forward realized 30д (annualized %)
    fwd = []
    r = d["ret"].values
    for i in range(len(d)):
        w = r[i + 1:i + 31]
        fwd.append(np.std(w) * np.sqrt(365) * 100 if len(w) == 30 else np.nan)
    d["rv_fwd30"] = fwd
    m = pd.merge(d[["date", "rv_fwd30"]], dvol_df, on="date", how="inner").dropna()
    m["vrp"] = m["dvol"] - m["rv_fwd30"]
    sd = pd.to_datetime(split_date).date()

    def rep(g, tag):
        if len(g) == 0:
            print(f"  [{tag}] пусто"); return
        v = g["vrp"]
        print(f"  [{tag:>4}] n={len(g):>4}  mean VRP={v.mean():+6.2f} vol-пунктов  "
              f"%>0={ (v>0).mean():.2f}  median={v.median():+6.2f}  worst={v.min():+7.2f}")
    print("=" * 60)
    print("ЧАСТЬ B: variance risk premium (DVOL implied - realized 30д)")
    print("=" * 60)
    print(f"  DVOL история: {m['date'].min()} .. {m['date'].max()}")
    rep(m, "ALL")
    rep(m[m["date"] < sd], "IS")
    rep(m[m["date"] >= sd], "OOS")
    # хвост: доля периодов с большим отрицательным VRP (продавец волы влетел)
    big_neg = (m["vrp"] < -10).mean()
    print(f"\n  доля периодов VRP < -10 (реализованная сильно выше implied,\n"
          f"  т.е. продавец волы в крупном минусе): {big_neg:.2%}")
    print("  -> Mean VRP > 0 и устойчив IS/OOS = премия есть. Но 'worst' и доля\n"
          "     VRP<-10 показывают тот самый толстый левый хвост (Volmageddon).\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--split", default="2026-01-02")
    ap.add_argument("--cache", default="trend_cache")
    ap.add_argument("--no-dvol", action="store_true", help="пропустить часть B")
    args = ap.parse_args()

    # Часть A — hourly из кэша (или качаем)
    hpath = f"{args.cache}_{args.symbol}_60.csv"
    if os.path.exists(hpath):
        pxh = pd.read_csv(hpath, parse_dates=["ts"])
        if "close" not in pxh.columns and "c" in pxh.columns:
            pxh["close"] = pxh["c"].astype(float)   # кэш от трендового скрипта
    else:
        print("Качаю hourly...")
        pxh = download_kline(args.symbol, "60"); pxh.to_csv(hpath, index=False)
    rv_df = daily_realized_vol(pxh)
    har_oos(rv_df, args.split)

    # Часть B — daily + DVOL
    if not args.no_dvol:
        print("Качаю daily BTC + DVOL (Deribit)...")
        pxd = download_kline(args.symbol, "D")
        dv = download_dvol("BTC")
        print(f"  daily: {len(pxd)}, DVOL: {len(dv)}\n")
        vrp(pxd, dv, args.split)


if __name__ == "__main__":
    sys.exit(main())
