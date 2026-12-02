# AI Trader 2.0 — Phase 3.4 Per-Symbol Trading-Date Alignment Audit (`PHASE3_4_DATE_ALIGNMENT_AUDIT.md`)

**Branch:** `phase-3-4-date-alignment-audit` (branched from `phase-3-3-execution-integrity`)  
**Date:** 2026-12-02

---

## 1. Investigation & Root Cause

### Inspected Files
- `core/ml/dataset_builder.py` (`compute_stock_features`, `build_multi_stock_dataset`)
- `core/ml/oos_validator.py` (`PortfolioLedgerRow`, `simulate_non_overlapping_portfolio`, `compute_nifty_aligned_benchmarks`)
- `tests/test_phase3_3_integrity.py`

### Root Cause Found
1. **Per-Stock Row Shifting vs. Global Exchange Calendar (`core/ml/dataset_builder.py`, lines 156–162):**
   - `compute_stock_features()` computed multi-horizon targets using `next_open = o.shift(-1)` and `exit_close = c.shift(-h_days)`.
   - Both `.shift(-1)` and `.shift(-h_days)` operate on **that stock's own row index**, not on the NSE exchange trading calendar.
   - If a stock has a missing trading session at `T+1` or anywhere inside `[T+1, T+H]`, `.shift(-1)` / `.shift(-h_days)` silently shifts onto a **later** trading date (`T+2`, `T+H+1`, etc.).
   - Meanwhile, `simulate_non_overlapping_portfolio()` in `core/ml/oos_validator.py` constructs `entry_date = unique_dates[idx + 1]` and `exit_date = unique_dates[idx + horizon]` from the global unique trading dates.
   - Consequently, a stock with missing dates could enter the portfolio ledger with `entry_date` / `exit_date` from the global calendar while using a `target_net_ret_{H}d` calculated from **different actual dates**.
2. **Matched-Period Comparison Gap (`core/ml/oos_validator.py`, `compute_nifty_aligned_benchmarks`):**
   - When NIFTY is missing a date (`periods_matched < total_periods`), `compute_nifty_aligned_benchmarks()` reported `periods_matched / total_periods`, but did not compute the **ML portfolio return over that exact same subset of matched periods** alongside the full ML portfolio return.

---

## 2. Required Corrections

1. **Exchange-Calendar Target Alignment (`core/ml/dataset_builder.py`):**
   - Construct an explicit common exchange trading calendar (`exchange_dates` — sorted union of `nifty_df` and `stock_dfs` timestamps, or `nifty_df` / stock timestamps when called standalone).
   - Map each stock's signal timestamp `t` to its position `cal_idx` on `exchange_dates`.
   - Look up `entry_ts = exchange_dates[cal_idx + 1]` and `exit_ts = exchange_dates[cal_idx + H]` **by exact timestamp** in the stock's actual observed OHLCV rows (never forward-filling or substituting a later row).
   - If `entry_ts` or `exit_ts` is missing (or OHLC is NaN / non-positive), set `target_net_ret_{H}d = np.nan` and `target_up_{H}d = np.nan`.
   - Record explicit `target_entry_date` and `target_exit_date_{H}d` columns on each row.
2. **Simulator Date-Match Enforcement & Matched-Period ML Return (`core/ml/oos_validator.py`):**
   - In `simulate_non_overlapping_portfolio()`, exclude any stock whose `target_entry_date != entry_date` or `target_exit_date_{H}d != exit_date` (when those columns are present).
   - In `compute_nifty_aligned_benchmarks()`, also compute `ml_matched_return_pct` using the exact same matched periods as the NIFTY aligned benchmark, and report both matched-period ML return and full ML portfolio return separately.
