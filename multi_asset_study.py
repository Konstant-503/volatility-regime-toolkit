#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
multi_asset_study.py
--------------------
Асет-агностичная версия ВЫЖИВШЕЙ инфраструктуры. Гоняет на любом ряде цен:
  A) HAR-прогноз forward realized vol (OOS R²) — прогнозируема ли воля
  B) режимы normal/stress/crash: устойчивость + разделение РИСКА + хвост
  C) vol-overlay (только срезает риск, адаптивный target) — base vs overlay
  D) VRP (если дан индекс implied-волы): implied - forward realized

Источник цен: --csv (колонки date,close) ИЛИ --yf TICKER (нужен yfinance).
Источник implied-волы (для D): --iv-csv (date,iv) ИЛИ --iv-yf TICKER.

Тикеры yfinance:
  индексы:  ^GSPC (S&P500)  ^NDX (Nasdaq100)  ^IXIC
  золото:   GC=F  (фьючерс)   или  XAUUSD=X
  FX:       EURUSD=X  GBPUSD=X  JPY=X  AUDUSD=X
  impl.vol: ^VIX (S&P)  ^VXN (Nasdaq)  ^GVZ (золото)

Внимание: для не-крипто активов год ~252 торговых дня (--periods 252,
по умолчанию). Для 24/7 крипты ставь --periods 365.

Примеры:
  python multi_asset_study.py --yf ^GSPC --iv-yf ^VIX --asset "S&P 500" --split 2026-01-02
  python multi_asset_study.py --yf "EURUSD=X" --asset "EUR/USD" --split 2026-01-02
  python multi_asset_study.py --csv xauusd_daily.csv --iv-csv gvz.csv --asset XAUUSD
"""

import argparse
import sys
import numpy as np
import pandas as pd

# ----------------------------- DATA -----------------------------
def from_yf(ticker):
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("Нужен yfinance:  pip install yfinance   (или используй --csv)")
    df = yf.download(ticker, period="max", interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        sys.exit(f"yfinance не вернул данные по {ticker}")
    df = df.reset_index()
    close_col = "Close" if "Close" in df.columns else df.columns[-1]
    out = pd.DataFrame({"date": pd.to_datetime(df["Date"]).dt.date,
                        "close": np.asarray(df[close_col]).astype(float).ravel()})
    return out.dropna().reset_index(drop=True)


def from_csv(path, value="close"):
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    dcol = cols.get("date") or list(df.columns)[0]
    vcol = cols.get(value) or cols.get("close") or cols.get("adj close") or list(df.columns)[-1]
    out = pd.DataFrame({"date": pd.to_datetime(df[dcol]).dt.date,
                        value: pd.to_numeric(df[vcol], errors="coerce")})
    return out.dropna().sort_values("date").reset_index(drop=True)


def annvol(x, periods):
    x = np.asarray(x, float)
    return np.std(x) * np.sqrt(periods) * 100 if len(x) > 1 else np.nan


# ----------------------------- BUILD -----------------------------
def build(px, periods):
    d = px.copy()
    d["ret"] = np.log(d["close"]).diff()
    r = d["ret"].values; n = len(d)
    d["rv5"] = [annvol(r[max(0, i - 4):i + 1], periods) for i in range(n)]
    d["rv22"] = [annvol(r[max(0, i - 21):i + 1], periods) for i in range(n)]
    d["rv60"] = [annvol(r[max(0, i - 59):i + 1], periods) for i in range(n)]
    d["rv_pct"] = d["rv22"].rolling(252, min_periods=60).apply(lambda w: (w.iloc[-1] >= w).mean())
    d["fvol_fwd22"] = [annvol(r[i + 1:i + 23], periods) if i + 23 <= n else np.nan for i in range(n)]
    d["fwd_dd7"] = [(d["close"].values[i + 1:i + 8].min() / d["close"].values[i] - 1)
                    if i + 8 <= n else np.nan for i in range(n)]
    d["fwd_ret7"] = [(d["close"].values[i + 7] / d["close"].values[i] - 1)
                     if i + 8 <= n else np.nan for i in range(n)]

    def regime(x):
        if (x.ret < -0.06) or (x.rv_pct >= 0.90):
            return "crash"
        if x.rv_pct >= 0.66:
            return "stress"
        return "normal"
    d["regime"] = d.apply(regime, axis=1)
    d["regime_next"] = d["regime"].shift(-1)
    return d.dropna(subset=["rv60", "rv_pct"]).reset_index(drop=True)


def split_masks(d, split):
    sd = pd.to_datetime(split).date()
    return d["date"] < sd, d["date"] >= sd


# ----------------------------- A: HAR -----------------------------
def part_a(d, split):
    b = d.dropna(subset=["fvol_fwd22"]).reset_index(drop=True)
    is_m, oos_m = split_masks(b, split)
    is_, oos = b[is_m], b[oos_m]
    if len(is_) < 80 or len(oos) < 20:
        print("\n[A] недостаточно данных"); return
    X = lambda g: np.column_stack([np.ones(len(g)), g["rv5"], g["rv22"], g["rv60"]])
    beta, *_ = np.linalg.lstsq(X(is_), is_["fvol_fwd22"].values, rcond=None)
    pred = X(oos) @ beta
    y = oos["fvol_fwd22"].values
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    naive = oos["rv22"].values
    r2n = 1 - np.sum((y - naive) ** 2) / np.sum((y - y.mean()) ** 2)
    print("\n[A] ПРОГНОЗ ВОЛЫ (HAR), OOS:")
    print(f"    OOS R² (HAR)={r2:+.3f}   OOS R² (наив rv22)={r2n:+.3f}   "
          f"corr={np.corrcoef(pred, y)[0,1]:+.3f}")
    print("    -> R²>0 заметно = воля прогнозируема (обычно да на всех активах)")


# ----------------------------- B: REGIME -----------------------------
ORDER = ["normal", "stress", "crash"]
def part_b(d, split):
    print("\n[B] РЕЖИМЫ (устойчивость / forward-РИСК / захват хвоста):")
    for tag, m in [("IS", split_masks(d, split)[0]), ("OOS", split_masks(d, split)[1])]:
        g = d[m].dropna(subset=["fvol_fwd22", "fwd_dd7", "fwd_ret7"])
        if len(g) < 30:
            print(f"  [{tag}] мало данных"); continue
        sh = g["regime"].value_counts(normalize=True)
        print(f"  [{tag}] доли: " + " ".join(f"{k}={sh.get(k,0):.2f}" for k in ORDER))
        pers = " ".join(f"{k}:{(g[g.regime==k]['regime_next']==k).mean():.2f}" for k in ORDER if (g.regime==k).any())
        print(f"        устойчивость P(тот же завтра): {pers}")
        for k in ORDER:
            gg = g[g.regime == k]
            if len(gg):
                print(f"        {k:>7}: fwd_vol={gg['fvol_fwd22'].mean():5.1f}%  "
                      f"fwd_dd7={gg['fwd_dd7'].mean():+.2%}  fwd_ret7={gg['fwd_ret7'].mean():+.2%}")
        thr = g["fwd_ret7"].quantile(0.05); tail = g[g["fwd_ret7"] <= thr]
        base = (g["regime"] != "normal").mean(); caught = (tail["regime"] != "normal").mean()
        print(f"        захват хвоста: в stress/crash {caught:.2f} vs база {base:.2f}  (lift {caught-base:+.2f})")


# ----------------------------- C: OVERLAY -----------------------------
def metrics(ret, periods):
    ret = np.asarray(ret, float); ret = ret[~np.isnan(ret)]
    if len(ret) < 5:
        return None
    ar = np.mean(ret) * periods; av = np.std(ret) * np.sqrt(periods)
    cum = np.cumprod(1 + np.clip(ret, -0.95, None)); dd = cum / np.maximum.accumulate(cum) - 1
    return ar, av, (ar / av if av > 0 else np.nan), dd.min(), ret.min(), np.quantile(ret, 0.05)


def part_c(d, split, periods, cap=1.0):
    d = d.copy()
    d["fvol_lag"] = (d["ret"].rolling(20).std() * np.sqrt(periods) * 100).shift(1)
    d["tvol"] = d["fvol_lag"].rolling(252, min_periods=60).median()
    d = d.dropna(subset=["fvol_lag", "tvol"]).reset_index(drop=True)
    d["scale"] = np.clip(d["tvol"] / d["fvol_lag"], 0.0, cap)
    d["ov"] = d["scale"] * d["ret"]
    print(f"\n[C] VOL-OVERLAY (только режет, cap={cap}, ср.плечо={d['scale'].mean():.2f}):")
    for tag, m in [("IS", split_masks(d, split)[0]), ("OOS", split_masks(d, split)[1])]:
        g = d[m]
        mb, mo = metrics(g["ret"], periods), metrics(g["ov"], periods)
        if not mb:
            continue
        print(f"  [{tag}] база   : ret={mb[0]:+.0%} vol={mb[1]:.0%} Sharpe={mb[2]:+.2f} "
              f"maxDD={mb[3]:+.0%} q05={mb[5]:+.2%}")
        print(f"  [{tag}] оверлей: ret={mo[0]:+.0%} vol={mo[1]:.0%} Sharpe={mo[2]:+.2f} "
              f"maxDD={mo[3]:+.0%} q05={mo[5]:+.2%}")
    print("    (при отриц. доходности Sharpe вводит в заблуждение; смотри 'потерял меньше' + vol/maxDD)")


# ----------------------------- D: VRP -----------------------------
def part_d(d, iv, split, periods):
    m = pd.merge(d[["date", "close", "ret"]], iv, on="date", how="inner").sort_values("date").reset_index(drop=True)
    r = m["ret"].values; n = len(m)
    m["rv_fwd"] = [annvol(r[i + 1:i + 22], periods) if i + 22 <= n else np.nan for i in range(n)]
    m["vrp"] = m["iv"] - m["rv_fwd"]
    m = m.dropna(subset=["vrp"])
    print("\n[D] VRP (implied - forward realized):")
    for tag, mask in [("IS", split_masks(m, split)[0]), ("OOS", split_masks(m, split)[1])]:
        v = m[mask]["vrp"]
        if len(v) < 20:
            print(f"  [{tag}] мало данных"); continue
        print(f"  [{tag}] n={len(v):>4} mean={v.mean():+6.2f} median={v.median():+6.2f} "
              f"%>0={(v>0).mean():.2f} worst={v.min():+7.2f}")
    print("    -> mean>0 устойчиво = премия есть; worst = тот же толстый хвост")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--yf")
    ap.add_argument("--iv-csv"); ap.add_argument("--iv-yf")
    ap.add_argument("--asset", default="ASSET")
    ap.add_argument("--split", default="2026-01-02")
    ap.add_argument("--periods", type=int, default=252, help="торговых дней в году (крипта=365)")
    args = ap.parse_args()

    if args.yf:
        px = from_yf(args.yf)
    elif args.csv:
        px = from_csv(args.csv)
    else:
        sys.exit("Дай источник цен: --yf TICKER или --csv FILE")

    d = build(px, args.periods)
    print("=" * 70)
    print(f"АКТИВ: {args.asset} | {d['date'].min()}..{d['date'].max()} | "
          f"дней={len(d)} | split={args.split} | periods={args.periods}")
    print("=" * 70)

    part_a(d, args.split)
    part_b(d, args.split)
    part_c(d, args.split, args.periods)

    iv = None
    if args.iv_yf:
        iv = from_yf(args.iv_yf).rename(columns={"close": "iv"})
    elif args.iv_csv:
        iv = from_csv(args.iv_csv, value="iv")
    if iv is not None:
        part_d(d, iv, args.split, args.periods)
    else:
        print("\n[D] VRP пропущен (нет implied-волы; дай --iv-yf ^VIX/^GVZ/^VXN или --iv-csv)")


if __name__ == "__main__":
    sys.exit(main())
