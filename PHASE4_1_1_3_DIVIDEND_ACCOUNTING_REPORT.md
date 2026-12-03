# PHASE 4.1.1.3 — Dividend Accounting & Price-Return Consistency Report

**Branch:** `phase-4-1-1-3-dividend-accounting`  
**Base Commit:** `0ef8c3d` (`phase-4-1-1-2-ml-target-quarantine`)  
**Scope:** Inspect and clarify how dividends are represented across OHLCV ingestion, ML targets, and portfolio backtesting without altering default executable price-return conventions.

---

## 1. Current Dividend Data Flow

1. **Provider (`core/data/yfinance_provider.py`):** `auto_adjust=False` returns split-adjusted `Open/High/Low/Close` (`price_basis="yfinance_split_adjusted"`), dividend+split-adjusted `Adj Close`, and Yahoo `.actions` (`Dividends`, `Stock Splits`). If `auto_adjust=False` returns empty, fallback `auto_adjust=True` is explicitly tagged `price_basis="yfinance_auto_adjusted"` (`has_executable_ohlc=False`).
2. **Standardization & Cache (`core/data/data_validator.py`, `core/data/data_cache.py`):** `standardize_ohlcv_df()` retains `adj_close` when present and drops `Dividends` / `Stock Splits` from the OHLCV table.
3. **ML Targets (`core/ml/dataset_builder.py`) & Portfolio Simulation (`core/ml/oos_validator.py`):** Both use executable `open` (`T+1 Open`) and `close` (`T+H Close`), computing **price return** (`exit_close / entry_open - 1 - round_trip_cost_pct`). Neither uses `adj_close` nor credits dividend cashflows.
4. **Bar-by-Bar Backtester (`core/backtester.py`):** `_normalize_for_backtest()` selects strictly `Open, High, Low, Close, Volume` (never `adj_close`), executing at next-session `Open`.

---

## 2. Price-Return Convention vs. Optional Total-Return Accounting

Updated `compute_ca_aware_trade_return()` in [core/data/corporate_actions.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/corporate_actions.py) to clearly separate:
- `price_return` / `price_return_net`: executable `(exit_close / entry_open) - 1` (and `- cost_pct`), **unchanged**.
- `dividend_cash` / `dividend_return`: eligible cash dividend per share and `dividend_cash / entry_open` (or `NaN` when unavailable).
- `total_return_gross` / `total_return_net`: `((exit_close + dividend_cash) / entry_open) - 1` (and `- cost_pct`), marked unavailable (`NaN`) whenever entitlement or data cannot be reliably established.
- `adj_close_return`: optional `(exit_adj_close / entry_adj_close) - 1` proxy reported separately when `adj_close` is available, never substituted for executable `open`/`close`.

---

## 3. Dividend Entitlement Assumptions

- **Corrected Timing Rule (`entry_date < ex_date <= exit_date`):**
  - Buying at `entry_date` Open when `entry_date == ex_date` is buying **ex-dividend** and does **not** entitle the holder to the dividend (`dividend_cash = 0.0`). Previously, `compute_ca_aware_trade_return()` used `entry_date <= ev.ex_date <= exit_date`, which erroneously credited dividends for `entry_date == ex_date`.
  - Holding overnight into `ex_date` (`entry_date < ex_date`) and exiting at or after `ex_date` Close (`ex_date <= exit_date`) **does** entitle the holder to the dividend.
- **Missing / Unverified / Dividend-Adjusted Safeguards:**
  - `dividend_events=None` $\rightarrow$ `total_return_status="unavailable_missing_dividend_data"` (`NaN`, not silently `0.0`), with warning.
  - Unverified or incomplete dividend (`reliability_status != "verified"` or missing `ex_date`/`ratio_or_amount`) in window $\rightarrow$ `total_return_status="unavailable_unverified_dividend"` (`NaN`), with warning.
  - `price_basis="yfinance_auto_adjusted"` $\rightarrow$ `total_return_status="unavailable_dividend_adjusted_ohlc"` (`NaN`), refusing to mix additive dividends onto already dividend-adjusted OHLC.

---

## 4. Did Any Existing Historical Outputs Change?

**No.** `core/ml/dataset_builder.py`, `core/ml/oos_validator.py`, and `core/backtester.py` were not modified; all existing ML target labels, price-return calculations, and historical backtest results remain completely unchanged.

---

## 5. Tests and Results

Executed:
- `python -m pytest -v tests/test_phase4_1_1_3_dividend_accounting.py tests/test_phase4_1_1_corporate_actions.py tests/test_phase4_1_1_1_adjustment_provenance.py tests/test_phase4_1_1_2_ml_target_quarantine.py tests/test_core.py`
  - **Result:** **37 passed** in `11.87s` (0 failed, 0 skipped).
- `python -m py_compile app.py`
  - **Result:** exited with code `0`.

---

## 6. Remaining / Unresolved Accounting Limitations

- Phase 4.1 `data/raw_parquet/` files do not currently store Yahoo `.actions` dividend tables locally; `CorporateActionRegistry.fetch_yfinance_actions()` must be queried/cached per symbol before optional total-return comparison can populate `dividend_events` on historical trades.
- Tax withholding on dividends (TDS) and dividend reinvestment timing lag between `ex_date` and actual cash payout date (`payment_date`) are not modeled; `compute_ca_aware_trade_return()` assumes gross pre-tax dividend per share credited on `ex_date` entitlement.
