# AI Trader 2.0 — Phase 3.4 Per-Symbol Trading-Date Alignment Report (`PHASE3_4_REPORT.md`)

**Branch:** `phase-3-4-date-alignment-audit` (branched from `phase-3-3-execution-integrity`)  
**Date:** 2026-12-02  
**Status:** Phase 3.4 Complete (`PHASE3_REPORT.md`, `PHASE3_1_REPORT.md`, `PHASE3_2_REPORT.md`, and `PHASE3_3_REPORT.md` preserved untouched)

---

## 1. Issue & Root Cause
- **Issue:** In `core/ml/dataset_builder.py`, `compute_stock_features()` previously computed multi-horizon targets using per-stock row shifts (`o.shift(-1)` and `c.shift(-h_days)`), while `simulate_non_overlapping_portfolio()` in `core/ml/oos_validator.py` recorded ledger `entry_date` and `exit_date` from the global unique trading-date index.
- **Root Cause:** If a stock missed a trading session at `T+1` or during `[T+1, T+H]`, `.shift(-1)` / `.shift(-h_days)` silently pulled prices from a **later** date (`T+2`, `T+H+1`, etc.), causing target returns and ledger execution dates to diverge. Additionally, `compute_nifty_aligned_benchmarks()` did not compute the ML return over the exact same subset of matched periods when NIFTY had missing dates.

---

## 2. Corrections Implemented

1. **Exchange-Calendar Target Alignment ([dataset_builder.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/ml/dataset_builder.py)):**
   - `build_multi_stock_dataset()` constructs a common sorted `exchange_dates` calendar across `^NSEI` and all stock histories.
   - `compute_stock_features()` looks up exact `T+1` Open and `T+H` Close timestamps on `exchange_dates` (never forward-filling or substituting a later row).
   - Missing `T+1` or `T+H` prices mark `target_net_ret_{H}d` and `target_up_{H}d` as `NaN`, and explicit `target_entry_date` / `target_exit_date_{H}d` columns are recorded on every row.
2. **Simulator Date-Match Enforcement & Matched-Period ML Return ([oos_validator.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/ml/oos_validator.py)):**
   - `simulate_non_overlapping_portfolio()` excludes any stock whose `target_entry_date != entry_date` or `target_exit_date_{H}d != exit_date`.
   - `compute_nifty_aligned_benchmarks()` now computes `ml_matched_return_pct` and `unmatched_periods` over the exact same matched periods as NIFTY, reported separately from the full ML portfolio return (`top5_sim.total_return_pct`).

---

## 3. Do Historical Phase 3.3 Results Need Recalculation?

**No.** Checking the 58-stock 5-year cached NSE dataset (`71,251` rows; row counts `[810, 1235, 1236]`):
- Valid targets under exact exchange-calendar alignment: `1d: 71,182` (vs `71,193` shift-based, `0.015%` diff), `3d: 71,075`, `5d: 70,959`, `10d: 70,669`, `15d: 70,379`, `20d: 70,089` (vs `70,091`, `0.003%` diff), `30d: 69,509` (vs `69,511`, `0.003%` diff).
- Because `< 0.02%` of rows were affected in this liquid 58-stock universe, **Phase 3.3 conclusions (`1d–20d` `UNDERPERFORMING`, `30d` `INCONCLUSIVE`, no credible live edge) remain unchanged**, and re-running the expensive 5-year multi-model experiment is unnecessary. However, this fix is essential for broader universes (mid/small-caps with trading halts or staggered listings).

---

## 4. Tests & Verification
- Added [test_phase3_4_date_alignment.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/tests/test_phase3_4_date_alignment.py) (3 deterministic tests using extreme `9999.0` trap prices on later dates to prove missing `T+1` / `T+H` sessions yield `NaN`, mid-hold missing sessions still use exact `T+H` Close, incomplete/mismatched targets are excluded from the ledger, and `ml_matched_return_pct` matches only NIFTY-matched periods).
- **Full Test Suite (`python -m pytest -v`):** **37 passed in 146.24s** (Phase 1, Phase 2, Phase 3, Phase 3.1, Phase 3.2, Phase 3.3, and Phase 3.4).
- **`python -m py_compile app.py`:** exited with code `0`.

---

## 5. Limitations
- Exchange calendar is derived from the union of `^NSEI` and loaded stock timestamps rather than an external NSE holiday calendar file; if every single stock and `^NSEI` simultaneously lack a date, that date is absent from the calendar.
