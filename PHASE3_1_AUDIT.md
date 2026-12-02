# AI Trader 2.0 — Phase 3.1 Portfolio Backtest & Validation Audit (`PHASE3_1_AUDIT.md`)

**Branch:** `phase-3-1-portfolio-audit` (branched from `phase-3-out-of-sample-validation`)  
**Date:** 2026-12-02

---

## 1. Audited Issues in Phase 3 Implementation

### Issue 1 — Misnamed Benchmark (`Buy & Hold (Universe)`)
- **Location:** `core/ml/oos_validator.py` (`validate_horizon_oos`, line 438)
- **Bug:** `simulate_non_overlapping_portfolio(..., top_k=None, label="Buy & Hold (Universe)")` rebalanced all stocks every `H` trading days and deducted `0.32%` round-trip transaction costs on every rebalance. On the `1d` horizon, this caused `-83.08%` cost drag and was mislabeled as passive Buy & Hold.
- **Repair:** Separate into distinct benchmarks over identical evaluation dates:
  1. `NIFTY 50 Passive` (`^NSEI` passive price return over fold dates, zero rebalancing cost)
  2. `Equal-Weight Universe (Rebalanced)` (explicit periodic rebalancing with `0.32%` cost)
  3. `Momentum Top-5` (top 5 by `ret_20d` with `0.32%` cost)
  4. `No-Trade` (`0.00%` return, `0.00%` drawdown, `₹0` cost)
  5. `ML Top-5` and `ML Top-10`

### Issue 2 — Portfolio Ledger, Exposure & Fold-Boundary Handling
- **Location:** `core/ml/oos_validator.py` (`simulate_non_overlapping_portfolio`)
- **Gaps:**
  - No structured trade/rebalance ledger recording `entry_date`, `exit_date`, `fold`, `selected_symbols`, `weights`, `gross_return_pct`, `txn_cost_inr`, `net_return_pct`, and `equity_after`.
  - Fold boundaries were concatenated into `test_all` before stepping `[::horizon]`, risking a rebalance period spanning across fold boundaries or skipping exposure tracking.
  - `target_net_ret_{H}d` in `dataset_builder.py` already deducted `round_trip_cost_pct`, so `gross_return` vs `cost` was implicit rather than explicitly reconciled in a ledger.
- **Repair:** Step strictly within each fold (`fold_id`) with non-overlapping `[t, t + H]` windows (`next_allowed_idx >= current_idx + horizon`), record a full `PortfolioLedgerRow` per rebalance, reconcile `equity_after = equity_before * (1 + gross_ret - cost_pct)` and `cost_inr = equity_before * cost_pct`, and compute exact period stats (win/loss counts, median, mean, best, worst, excluding best 3, excluding worst 3, exposure, per-fold, per-year, and per-regime).

### Issue 3 — Historical Data Cache Period Ignored
- **Location:** `core/data/data_cache.py` and `core/data/market_data_manager.py`
- **Bug:** Cache key only used `(symbol, interval)`. A fresh `6mo` (`126`-row) cache entry satisfied a subsequent `5y` request, causing `INFY.NS`, `LT.NS`, and `SUNPHARMA.NS` to be rejected in Phase 3 (`126 rows < 500`).
- **Repair:** Record `period` and `span_days` in `.meta.json` and enforce minimum required history/span in `MarketDataCache.read(...)` / `MarketDataManager.get_ohlcv(...)` so a `6mo` cache never satisfies a `5y` request.

### Issue 4 — Tail Overconfidence in Isotonic Calibration
- **Location:** `core/ml/oos_validator.py` (`validate_horizon_oos`)
- **Finding:** Isotonic regression fitted on small/noisy calibration windows pushed unseen test predictions into `70%+` (`0.75–0.95` predicted) where actual win rates were `52–53%`.
- **Repair:** Evaluate **Raw**, **Isotonic**, **Platt/Sigmoid**, and **Baseline Prior** per unseen test fold (fitted strictly on `Cal`), report per-fold calibration, and mark poorly calibrated bands/folds as `LOW_CONFIDENCE` / `UNCALIBRATED`.

### Issue 5 — 20-Day Result Concentration Check Needed
- **Finding:** Phase 3 showed `20d` ML Top-5 `+26.54%` (Sharpe `0.69`, `AUC 0.4916`), which could be driven by a few outlier periods rather than a consistent edge.
- **Repair:** Add full 20-day concentration diagnostics (exact rebalance count, profitable vs. losing periods, median vs. mean, best/worst period, excluding best 3, excluding worst 3, per-fold, per-year, per-regime).
