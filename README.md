# Volatility & Regime Toolkit

The tools that **survived** out-of-sample validation. Where directional
prediction failed (see `../systematic-trading-research`), *volatility* and
*regime* proved forecastable — and these tools turn that into practical
risk management, validated across crypto, US equities, gold and FX.

Nothing here promises to predict direction. Everything here manages risk on
the one thing that is genuinely predictable: volatility.

## Components

### `vol_study.py` — is volatility forecastable?
A HAR model (daily/weekly/monthly realized vol → next-period vol) versus a
naive baseline, scored by out-of-sample R².
**Result (BTC):** out-of-sample R² ≈ **+0.27**, correlation +0.53 — vs
+0.006 for naive. Volatility *level* is predictable even where direction is
not. Also measures the variance risk premium (implied DVOL − realized).

### `regime_classifier.py` — normal / stress / crash
Classifies the market regime from contemporaneous stress features and
validates three things out-of-sample: **persistence** (does today's regime
predict tomorrow's?), **forward-risk separation** (does forward volatility
and drawdown rise from normal → crash?), and **tail capture**.
**Result:** persistence 0.7–0.9+, monotonic forward-risk separation, holding
out-of-sample. A genuine survival filter — it identifies *when* conditions
are dangerous, though it cannot predict a jump's onset.

### `vol_overlay.py` — volatility-targeting sizing overlay
A reusable overlay that scales any return stream by target/forecast
volatility (de-risk only — it never adds leverage). Feed it any strategy's
returns via `--returns file.csv`.
**Result:** consistently lowers realized volatility and drawdown; on BTC's
2026 out-of-sample it lost less with lower risk than buy-and-hold. Honestly
bounded: it cannot fix a single gap day, and it only adds value on a stream
worth holding.

### `vrp_conditional.py` — conditional variance-risk-premium
Tests whether selling volatility *only when implied exceeds a HAR forecast*
beats selling unconditionally. **Result:** it does **not** — a clean,
instructive negative that reveals why (the forecast can't see the jumps the
premium pays for).

### `multi_asset_study.py` — cross-asset validation
Runs the forecast / regime / overlay / VRP battery on **any** asset via a
CSV or a yfinance ticker.
**Results across assets:** regime persistence 0.82–0.99 everywhere;
tail-capture in-sample lift stronger on equities/FX (+0.19 to +0.22) than on
BTC (+0.06) — traditional-asset turbulence telegraphs itself, crypto jumps
from calm. The **equity variance risk premium** (S&P via VIX) was the single
strongest edge found: mean +4.4 vol points, positive 87% of the time — with
the classic fat left tail.

## Running

```bash
pip install requests pandas numpy yfinance

python vol_study.py --symbol BTCUSDT --split 2026-01-02
python regime_classifier.py --symbol BTCUSDT --split 2026-01-02
python vol_overlay.py --symbol BTCUSDT --split 2026-01-02
python multi_asset_study.py --yf "^GSPC" --iv-yf "^VIX" --asset "S&P 500" --periods 252
```

## The through-line

Direction is unpredictable; volatility is not. These tools don't
manufacture an edge — they make whatever edge (or beta) you *do* hold more
survivable. That is what real desks actually do with volatility.
