# AI Trader 2.0 — Phase 3.1 Portfolio Backtest Audit & Validation Repair Report (`PHASE3_1_REPORT.md`)

**Branch:** `phase-3-1-portfolio-audit` (branched from `phase-3-out-of-sample-validation`)  
**Date:** 2026-12-02  
**Status:** Phase 3.1 Complete (Original `PHASE3_REPORT.md` preserved untouched for historical comparison)

---

## 1. Executive Summary — Does Any Horizon Have a Credible Edge?

**No.** After fixing the historical cache bug, separating passive NIFTY 50 from rebalanced universe benchmarks, enforcing fold-boundary non-overlapping ledger simulation, and replacing tail-overfitting Isotonic calibration with Platt/Raw calibration:
- **Horizons `1d`, `3d`, `5d`, `10d`, `15d`, and `20d` are all `UNDERPERFORMING`.**
- **Horizon `30d` is `INCONCLUSIVE`** (`+8.90%` vs NIFTY 50 Passive `-3.05%`, but turns **`-10.39%`** when excluding the best 3 periods, with `LOW_CONFIDENCE` calibration and only `15` rebalances).
- **The Phase 3 `20d` result (`+26.54%`) was NOT a genuine edge:** In Phase 3.1, `20d` ML Top-5 dropped to **`-22.27%`** (`ExBest3 = -40.09%`, `AUC = 0.4916`, `LOW_CONFIDENCE`).

---

## 2. Dataset & Cache Fix Verification

- **Universe Requested:** 61 liquid NSE equities (`DEFAULT_UNIVERSE`) + `^NSEI` (NIFTY 50), `period="5y"`, `min_rows=500`, **no synthetic fallback**.
- **Downloaded:** **58 stocks** + `^NSEI` (`71,251` pooled feature rows).
  - `INFY.NS`, `LT.NS`, and `SUNPHARMA.NS` — previously rejected in Phase 3 due to a stale `6mo` (`126`-row) cache — were now properly bypassed by `MarketDataCache.read(..., min_span_days=1450)` and fetched for the full 5-year history.
- **Rejected (3 stocks):** `LTIM.NS`, `TATAMOTORS.NS`, `ZOMATO.NS` (Yahoo Finance HTTP 404 / empty data).
- **Period Covered:** `2021-12-02` to `2026-12-02` (`0d old` freshness).
- **Providers Used:** `yfinance` (5), `cache:yfinance` (54).

---

## 3. Corrected Benchmarks & Old vs. New Comparison

| Horizon | Phase 3 Old Top-5 | Phase 3.1 ML Top-5 | Phase 3.1 ML Top-10 | NIFTY 50 Passive | Equal-Weight Univ. (Rebal) | Momentum Top-5 | No-Trade | Decision |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1d** | -83.12% | **-83.11%** | -81.47% | **+8.66%** | -83.24% | -88.50% | 0.00% | **UNDERPERFORMING** |
| **3d** | -31.89% | **-39.97%** | -38.83% | **+7.11%** | -41.58% | -52.82% | 0.00% | **UNDERPERFORMING** |
| **5d** | -22.08% | **-32.91%** | -36.79% | **+13.67%** | -25.05% | -44.17% | 0.00% | **UNDERPERFORMING** |
| **10d** | -10.82% | **-2.12%** | -10.12% | **+7.43%** | -13.37% | -12.68% | 0.00% | **UNDERPERFORMING** |
| **15d** | +6.37% | **-14.42%** | -5.09% | **+1.28%** | -8.20% | -15.94% | 0.00% | **UNDERPERFORMING** |
| **20d** | +26.54% | **-22.27%** | -20.78% | **-6.10%** | -4.59% | -26.40% | 0.00% | **UNDERPERFORMING** |
| **30d** | +2.76% | **+8.90%** | +12.09% | **-3.05%** | -1.57% | -0.40% | 0.00% | **INCONCLUSIVE** |

*(Note: `NIFTY 50 Passive` is true buy-and-hold price return over each fold's `[first_date, last_date]` without rebalancing costs; `Equal-Weight Universe (Rebalanced)` deducts `0.32%` round-trip cost every `H` days.)*

---

## 4. Deep-Dive Investigation: 20-Day ML Top-5 Result (`-22.27%`)

- **Model & Calibrator:** `LogisticRegression` (`Platt` / `LOW_CONFIDENCE`, `AUC = 0.4916`, `Brier = 0.2522`, `ECE = 0.0303`)
- **Rebalance Periods:** `24` (`10` profitable, `14` losing, `Win Rate = 41.7%`, `120` trades, `100%` exposure, `0.888` avg turnover, `₹68,440.00` total txn costs)
- **Period Return Distribution:**
  - Mean: `-0.895%` | Median: `-1.328%`
  - Best Period: `+13.948%` | Worst Period: `-10.745%`
  - Max Drawdown: `-26.20%` | Sharpe: `-0.579`
  - **Excluding Best 3 Periods:** **`-40.09%`**
  - **Excluding Worst 3 Periods:** `+2.70%`
- **Per-Fold Attribution:**
  - Fold 0 (`8` rebalances): `-5.67%` (WR `37.5%`, Sharpe `-0.286`, MaxDD `-14.29%`)
  - Fold 1 (`8` rebalances): `-15.89%` (WR `37.5%`, Sharpe `-1.658`, MaxDD `-18.11%`)
  - Fold 2 (`8` rebalances): `-2.03%` (WR `50.0%`, Sharpe `-0.083`, MaxDD `-10.10%`)
- **Per-Year Attribution:** `2024` (`1` rebal): `-3.71%`; `2025` (`14` rebals): `+13.90%` (WR `57.1%`); `2026` (`11` rebals): `-3.02%` (WR `45.5%`).
- **Per-Regime Attribution (NIFTY 50 backward-looking):**
  - `Bullish` (`11` rebals): `-5.60%` (WR `54.5%`)
  - `Bearish` (`10` rebals): `-8.89%` (WR `50.0%`)
  - `Sideways` (`7` rebals): `-0.43%` (WR `42.9%`)
  - `High-Volatility` (`13` rebals): `-12.54%` (WR `53.8%`)
  - `Low-Volatility` (`14` rebals): `-11.34%` (WR `35.7%`)

---

## 5. Probability Calibration Comparison (20d & 30d Per-Fold Unseen Test)

Comparing **Raw**, **Isotonic**, **Platt**, and **Baseline Prior** (all fitted strictly on Calibration folds, never Test):

| Horizon / Fold | Model | Raw (Brier / ECE) | Isotonic (Brier / ECE) | Platt (Brier / ECE) | Baseline Prior (Brier / ECE) |
|---|---|---:|---:|---:|---:|
| **20d Fold 0** (`N=9,048`) | LogisticRegression | 0.2575 / 0.0636 | 0.2577 / 0.0624 | 0.2537 / 0.0550 | **0.2520 / 0.0459** |
| **20d Fold 1** (`N=9,047`) | RandomForest | 0.2617 / 0.1003 | 0.2518 / 0.0409 | **0.2509 / 0.0443** | 0.2509 / 0.0444 |
| **20d Fold 2** (`N=9,038`) | LogisticRegression | 0.2576 / 0.0615 | 0.2533 / 0.0198 | 0.2519 / **0.0101** | **0.2505** / 0.0227 |
| **30d Fold 0** (`N=8,700`) | LogisticRegression | 0.2585 / 0.0497 | 0.2558 / 0.0425 | 0.2515 / 0.0333 | **0.2498 / 0.0263** |
| **30d Fold 1** (`N=8,699`) | RandomForest | 0.2684 / 0.1264 | 0.2517 / **0.0380** | 0.2516 / 0.0461 | **0.2515** / 0.0485 |
| **30d Fold 2** (`N=8,690`) | LogisticRegression | 0.2580 / 0.0953 | 0.2499 / 0.0266 | **0.2487** / 0.0156 | 0.2499 / **0.0017** |

**Key Calibration Finding:** In `5d–30d`, the simple **Baseline Prior** achieves Brier scores equal to or better than the ML models, confirming why those horizons are flagged `LOW_CONFIDENCE`. On `20d`, Platt calibration kept `70%+` band to just `15` samples (`insufficient_samples=True`, `0.467` actual) instead of forcing hundreds of false `75–95%` predictions as Isotonic did in Phase 3.

---

## 6. Automated Tests & Verification
- Added `tests/test_phase3_1_audit.py` (5 deterministic tests: 6mo-vs-5y cache rejection, min_rows & stale cache, hand-calculated portfolio compounding/weights/costs, fold-boundary & NIFTY passive alignment, and OOS reproducibility).
- **Full Test Suite (`python -m pytest -v`):** **29 passed in 98.44s**.
- **`python -m py_compile app.py`:** exited with code `0`.
