# AI Trader 2.0 — Phase 3.3 Fold-Boundary & Execution Integrity Report (`PHASE3_3_REPORT.md`)

**Branch:** `phase-3-3-execution-integrity` (branched from `phase-3-2-final-validation-audit`)  
**Date:** 2026-12-02  
**Status:** Phase 3.3 Complete (`PHASE3_REPORT.md`, `PHASE3_1_REPORT.md`, and `PHASE3_2_REPORT.md` preserved untouched)

---

## 1. Execution & Fold-Boundary Integrity Fixes

1. **No Clipped Incomplete Tail Trades (`simulate_non_overlapping_portfolio`):**
   - Removed `exit_idx = min(idx + horizon, len(unique_dates) - 1)` clipping.
   - A signal is only traded if both `T+1` entry and `T+H` exit lie strictly inside the same fold (`idx + horizon < len(unique_dates)`).
   - Incomplete tail signals at each fold boundary (1 per fold = **3 skipped signals per horizon**) are skipped and logged in `skipped_incomplete_signals` / `skipped_reasons`.
2. **Explicit `entry_date` & Non-Overlap Checks (`PortfolioLedgerRow`):**
   - Added `entry_date` (`unique_dates[idx + 1]`) and runtime assertions verifying `signal_date < entry_date <= exit_date` and `entry_date_next > prev_exit_date`.
3. **Strict NIFTY Missing-Date Handling (`compute_nifty_aligned_benchmarks`):**
   - Removed silent `sig_idx + horizon` fallback when a NIFTY exit date is missing.
   - Tracks `missing_signal_dates`, `missing_entry_dates`, and `missing_exit_dates` separately, and reports exact coverage (`periods_matched / total_periods`).

---

## 2. Old (Phase 3.2) vs. Corrected (Phase 3.3) 5-Year NSE Results (`58` Stocks, `71,251` Rows)

| Horizon | Phase 3.2 Top-5 | Phase 3.3 Top-5 (Rebal / Skipped) | Phase 3.3 Top-5 Excl. Best 3 | Phase 3.3 Top-10 | NIFTY Aligned (`Coverage`) | NIFTY Cont. B&H | Decision |
|---:|---:|---:|---:|---:|---:|---:|---|
| **1d** | -83.11% | **-82.92%** (`501` / `3`) | -84.67% | -81.13% | -3.15% (`499/501`) | +10.40% | **UNDERPERFORMING** |
| **3d** | -39.97% | **-39.93%** (`165` / `3`) | -49.13% | -39.48% | -0.59% (`164/165`) | +8.88% | **UNDERPERFORMING** |
| **5d** | -26.68% | **-23.23%** (`99` / `3`) | -37.48% | -29.05% | +10.57% (`98/99`) | +10.58% | **UNDERPERFORMING** |
| **10d** | -7.79% | **-3.83%** (`48` / `3`) | -17.62% | +2.27% | +6.91% (`46/48`) | +4.58% | **UNDERPERFORMING** |
| **15d** | -14.42% | **-6.26%** (`30` / `3`) | -24.26% | +0.41% | +0.03% (`30/30`) | +1.49% | **UNDERPERFORMING** |
| **20d** | -22.27% | **-12.30%** (`21` / `3`) | -31.79% | -15.49% | +2.23% (`21/21`) | -4.51% | **UNDERPERFORMING** |
| **30d** | +8.90% | **+8.13%** (`12` / `3`) | -10.82% | +19.17% | +6.90% (`12/12`) | -2.45% | **INCONCLUSIVE** |

---

## 3. Honest Assessment
- Skipping the 3 incomplete fold-boundary tail trades per horizon removed cross-fold return leakage (`20d` moved from `-22.27%` to `-12.30%`; `15d` from `-14.42%` to `-6.26%`; `30d` from `+8.90%` to `+8.13%`).
- **No horizon demonstrates a credible live trading edge:** `1d–20d` are all `UNDERPERFORMING` after costs, and `30d` (`+8.13%` vs NIFTY Aligned `+6.90%`) turns **`-10.82%`** when excluding its best 3 periods with only `12` non-overlapping rebalances (`INCONCLUSIVE`).

---

## 4. Tests & Verification
- Added `tests/test_phase3_3_integrity.py` (3 deterministic tests covering 25-date/20d-horizon fold-boundary skip & Fold-2 isolation, no overlapping periods, and missing NIFTY signal/entry/exit dates + coverage).
- Updated `tests/test_phase3_1_audit.py` (`test_hand_calculated_portfolio_compounding_weights_and_costs` extended to 5 dates so Period 2's `T+2` exit is complete inside the fold).
- **Full Test Suite (`python -m pytest -v`):** **34 passed in 58.68s** (Phase 1, Phase 2, Phase 3, Phase 3.1, Phase 3.2, and Phase 3.3).
- **`python -m py_compile app.py`:** exited with code `0`.
