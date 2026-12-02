# AI Trader 2.0 — Phase 3 Out-of-Sample Validation Report (`PHASE3_REPORT.md`)

**Branch:** `phase-3-out-of-sample-validation`  
**Date:** 2026-12-02  
**Status:** Phase 3 Complete (Stopped before Phase 4)

---

## 1. Real NSE Historical Universe Download Summary

- **Target Universe:** 61 liquid NSE stocks across 11 sectors (`DEFAULT_UNIVERSE`) + `^NSEI` (NIFTY 50)
- **Period Requested:** `5y` daily (`1d`), minimum `500` rows, `allow_stale_cache=False`, **no synthetic fallback**
- **Downloaded Successfully:** **55 stocks** + `^NSEI` (`67,543` pooled feature rows)
- **Historical Period Covered:** `2021-12-02` to `2026-12-02`
- **Data Freshness:** `2026-12-02 (0d old)`
- **Actual Providers Used:** `yfinance` (55), `cache:yfinance` (1)
- **Rejected (6 stocks) & Reasons:**
  - `LTIM.NS`, `TATAMOTORS.NS`, `ZOMATO.NS`: Yahoo Finance returned HTTP 404 / empty data (ticker/corporate action changes).
  - `INFY.NS`, `LT.NS`, `SUNPHARMA.NS`: Rejected due to `Insufficient history (126 rows < 500)` — caused by an earlier `6mo` (`126`-row) Parquet cache entry still within the `12h` TTL (a genuine cache-key limitation identified for Phase 4: cache keys should include `period` or minimum row count).

---

## 2. Strict 3-Way Walk-Forward Design

For every horizon $H \in \{1, 3, 5, 10, 15, 20, 30\}$ trading days, each of 3 chronological folds enforces:
1. **Train:** Earliest expanding window, purged by `H + 2` trading days before Calibration.
2. **Calibrate & Model-Select:** Middle out-of-sample window where `LogisticRegression`, `RandomForest`, and `HistGradientBoosting` (`XGBoost`, `LightGBM`, `CatBoost` not installed) are compared and `IsotonicRegression` is fitted, purged by `H + 2` trading days before Test.
3. **Unseen Test:** Final out-of-sample window never touched during preprocessing, model selection, or calibration.

---

## 3. Per-Horizon Unseen Test Performance & Final Classification

| Horizon | Selected Model | Unseen $N$ | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Cal ECE | P@5 | P@10 | Decision |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1d** | LogisticRegression | 27,709 | 0.4533 | 0.0033 | 0.0065 | 0.5279 | 0.3946 | 0.2340 | 0.0181 | 0.3933 | 0.3847 | **UNDERPERFORMING** |
| **3d** | LogisticRegression | 27,544 | 0.5151 | 0.0187 | 0.0361 | 0.5069 | 0.4410 | 0.2461 | 0.0141 | 0.4423 | 0.4523 | **INCONCLUSIVE** |
| **5d** | LogisticRegression | 27,379 | 0.4027 | 0.0197 | 0.0376 | 0.4926 | 0.4420 | 0.2502 | 0.0264 | 0.4394 | 0.4486 | **INCONCLUSIVE** |
| **10d** | LogisticRegression | 26,884 | 0.4718 | 0.0464 | 0.0845 | 0.4811 | 0.4519 | 0.2555 | 0.0336 | 0.4728 | 0.4679 | **INCONCLUSIVE** |
| **15d** | LogisticRegression | 26,224 | 0.5314 | 0.0832 | 0.1439 | 0.4848 | 0.4746 | 0.2557 | 0.0301 | 0.4834 | 0.4740 | **INCONCLUSIVE** |
| **20d** | RandomForest | 25,729 | 0.5114 | 0.2324 | 0.3195 | 0.4916 | 0.4920 | 0.2560 | 0.0396 | 0.5085 | 0.4908 | **INCONCLUSIVE** |
| **30d** | RandomForest | 24,739 | 0.5344 | 0.2931 | 0.3786 | 0.5282 | 0.5213 | 0.2508 | 0.0270 | 0.5173 | 0.5267 | **INCONCLUSIVE** |

---

## 4. Model Comparison Summary (Calibration Window Averages)

*(Note: `XGBoost`, `LightGBM`, and `CatBoost` are not installed in this environment.)*

| Horizon | LogisticRegression (AUC / Brier / Sharpe) | RandomForest (AUC / Brier / Sharpe) | HistGradientBoosting (AUC / Brier / Sharpe) |
|---:|---|---|---|
| **1d** | 0.5349 / 0.2308 / +1.183 | 0.5292 / 0.2310 / 0.000 | 0.5280 / 0.2312 / +0.870 |
| **3d** | 0.5220 / 0.2457 / +0.685 | 0.5186 / 0.2460 / -0.095 | 0.5105 / 0.2470 / -1.218 |
| **5d** | 0.5151 / 0.2493 / +0.027 | 0.5167 / 0.2491 / -0.248 | 0.5090 / 0.2513 / -1.082 |
| **10d** | 0.5159 / 0.2515 / +0.079 | 0.5070 / 0.2519 / +0.253 | 0.5043 / 0.2561 / +0.062 |
| **15d** | 0.5139 / 0.2529 / +0.314 | 0.5033 / 0.2535 / +0.598 | 0.5054 / 0.2584 / +0.220 |
| **20d** | 0.5197 / 0.2526 / +0.523 | 0.5137 / 0.2531 / +0.838 | 0.5056 / 0.2585 / +0.316 |
| **30d** | 0.5026 / 0.2551 / +0.451 | 0.5036 / 0.2549 / +0.990 | 0.4934 / 0.2618 / +0.596 |

---

## 5. Non-Overlapping Portfolio Simulation vs. Baselines (Unseen Test Dates)

Every rebalance steps by `H` trading days (no overlapping capital), enters at `T+1 Open`, exits at `T+H Close`, and deducts `0.32%` round-trip Indian delivery costs & slippage. **No-Trade baseline = 0.00% return, 0.00% drawdown, ₹0 cost.**

| Horizon | ML Top-5 (Ret / WR / Sharpe / MaxDD / Turn / Cost / Trades) | ML Top-10 (Ret / Sharpe / MaxDD) | Buy & Hold Univ. (Ret / Sharpe / MaxDD) | Momentum Top-5 (Ret / Sharpe / MaxDD) |
|---:|---|---|---|---|
| **1d** | -83.12% / 36.9% / -5.12 / -83.36% / 0.773 / ₹7,16,617 / 2,520 | -80.98% / -5.41 / -81.01% | -83.08% / -7.69 / -83.11% | -88.25% / -6.83 / -88.33% |
| **3d** | -31.89% / 43.1% / -0.81 / -40.78% / 0.784 / ₹4,84,371 / 835 | -18.25% / -0.48 / -30.05% | -33.57% / -1.39 / -41.69% | -47.95% / -1.84 / -50.71% |
| **5d** | -22.08% / 44.0% / -0.58 / -32.08% / 0.813 / ₹2,84,252 / 500 | -15.62% / -0.45 / -26.37% | -22.74% / -0.88 / -32.57% | -40.36% / -1.43 / -44.27% |
| **10d** | -10.82% / 38.8% / -0.23 / -19.62% / 0.756 / ₹1,45,132 / 245 | -4.90% / -0.07 / -13.67% | -17.12% / -0.60 / -23.72% | -28.27% / -1.02 / -30.25% |
| **15d** | **+6.37%** / 62.5% / +0.27 / -14.92% / 0.760 / ₹1,00,580 / 160 | +0.50% / +0.10 / -13.99% | -4.64% / -0.10 / -13.54% | -14.31% / -0.42 / -18.83% |
| **20d** | **+26.54%** / 58.3% / **+0.69** / -17.70% / 0.798 / ₹86,476 / 120 | **+25.34%** / **+0.73** / -12.17% | +1.03% / +0.11 / -11.83% | -15.31% / -0.37 / -21.98% |
| **30d** | +2.76% / 46.7% / +0.17 / -13.41% / 0.847 / ₹50,863 / 75 | **+15.77%** / **+0.65** / -10.20% | -0.67% / +0.00 / -9.59% | -0.31% / +0.07 / -18.57% |

---

## 6. Market Regime Analysis (ML Top-5, Backward-Looking NIFTY 50 Regimes)

Regimes are computed strictly from `^NSEI` data available up to timestamp $t$:
- **Trend:** `Bullish` (`Close > SMA50` & `SMA20 > SMA50`), `Bearish` (`Close < SMA50` & `SMA20 < SMA50`), `Sideways` (otherwise).
- **Volatility:** `High-Volatility` (`20d vol > expanding median 20d vol` up to $t$), `Low-Volatility` (`<= expanding median`).

| Horizon | Bullish (Ret% / WR%) | Bearish (Ret% / WR%) | Sideways (Ret% / WR%) | High-Vol (Ret% / WR%) | Low-Vol (Ret% / WR%) |
|---:|---|---|---|---|---|
| **5d** | -6.16% / 27.3% | -9.08% / 52.6% | -15.99% / 35.0% | -9.01% / 35.3% | -23.26% / 31.2% |
| **15d** | -0.94% / 33.3% | +5.73% / 57.1% | +1.21% / 57.1% | +12.50% / 60.0% | -6.44% / 54.5% |
| **20d** | -4.17% / 33.3% | -3.01% / 60.0% | +4.31% / 40.0% | -0.79% / 75.0% | +1.42% / 37.5% |
| **30d** | -3.40% / 0.0% | -3.09% / 66.7% | -3.97% / 50.0% | -2.57% / 0.0% | **+11.65%** / 66.7% |

---

## 7. Calibration Band Verification (Sample Counts & Actual Win Rates)

*(Bands with `count < 20` are flagged as insufficient samples and cannot be considered calibrated.)*

| Horizon | `<50%` (N / Pred / Actual) | `50–55%` (N / Pred / Actual) | `55–60%` (N / Pred / Actual) | `60–65%` (N / Pred / Actual) | `65–70%` (N / Pred / Actual) | `70%+` (N / Pred / Actual) |
|---:|---|---|---|---|---|---|
| **5d** | 24,443 / 0.444 / 0.443 | 2,340 / 0.524 / 0.469 | 365 / 0.575 / 0.449 | 0 / — / — | 231 / 0.656 / 0.329 | 0 / — / — |
| **15d** | 16,127 / 0.469 / 0.487 | 8,140 / 0.531 / 0.443 | 1,240 / 0.572 / 0.560 | 126 / 0.633 / 0.508 | 192 / 0.675 / 0.385 | 399 / 0.940 / 0.521 |
| **20d** | 13,612 / 0.477 / 0.497 | 6,436 / 0.525 / 0.441 | 4,821 / 0.572 / 0.510 | 4 *(insuff.)* / 0.613 / 0.750 | 480 / 0.658 / 0.502 | 376 / 0.953 / 0.532 |
| **30d** | 7,441 / 0.479 / 0.477 | 10,559 / 0.520 / 0.487 | 5,810 / 0.557 / 0.524 | 338 / 0.626 / 0.678 | 266 / 0.671 / 0.590 | 325 / 0.759 / 0.520 |

---

## 8. Honest Conclusions & Limitations

1. **No Horizon Earned `PROMISING` Yet:**
   - **Short horizons (`1d–10d`)** suffer severe transaction-cost drag (`0.32%` round-trip delivery cost per rebalance), causing negative net returns across ML, Buy & Hold, and Momentum. `1d` is clearly **UNDERPERFORMING**.
   - **Medium/Positional horizons (`15d, 20d, 30d`)** outperformed Buy & Hold and Momentum in Top-5/Top-10 simulations (`20d` Top-5 `+26.54%`, Sharpe `0.69` vs Buy & Hold `+1.03%`; `30d` Top-10 `+15.77%`, Sharpe `0.65` vs Buy & Hold `-0.67%`), **but** overall cross-sectional `ROC-AUC` (`0.485–0.528`) and high-confidence band calibration (`70%+` band actually won `52–53%`) remain weak, so all 6 horizons (`3d–30d`) are honestly classified as **INCONCLUSIVE**.
2. **Calibration Over-Confidence at Tails:** Isotonic calibration had very few samples in `65%+` bands during calibration folds, causing `70%+` predictions on unseen test data to over-estimate actual win rates (`~52%` actual vs `75–95%` predicted).
3. **Cache Key Limitation:** `MarketDataCache` keys by `(symbol, interval)` rather than `(symbol, interval, period)`, which caused `INFY.NS`, `LT.NS`, `SUNPHARMA.NS` to serve a fresh `6mo` cache (`126` rows) during a `5y` request.

---

## 9. Automated Tests & Verification
- Added `tests/test_phase3_oos.py` (3 tests: strict 3-way non-overlapping splits, portfolio simulation & NIFTY regimes, small-sample calibration band flagging).
- **Full Test Suite (`python -m pytest -v`):** **24 passed in 18.20s**.
- **`python -m py_compile app.py`:** exited with code `0`.
