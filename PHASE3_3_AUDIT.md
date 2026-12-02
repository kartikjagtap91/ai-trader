# AI Trader 2.0 — Phase 3.3 Fold-Boundary & Execution Integrity Audit (`PHASE3_3_AUDIT.md`)

**Branch:** `phase-3-3-execution-integrity` (branched from `phase-3-2-final-validation-audit`)  
**Date:** 2026-12-02

---

## 1. Inspected Bugs in `core/ml/oos_validator.py`

### Bug 1 — Incomplete Tail Horizon Trades Clipped at Fold Boundaries
- **Location:** `simulate_non_overlapping_portfolio()`, line ~282:
  ```python
  exit_idx = min(idx + horizon, len(unique_dates) - 1)
  ```
- **Why this is invalid:**
  - When `idx + horizon >= len(unique_dates)` inside a fold, the ledger's `exit_date` is clipped to the fold's final date (`unique_dates[-1]`), pretending the trade exited early.
  - Meanwhile, `target_net_ret_{horizon}d` (precomputed in `core/ml/dataset_builder.py` across the full dataset) still uses the **actual `T+H` Close**, which lies in the **next fold**!
  - This causes cross-fold return leakage and overlapping capital at fold boundaries.
- **Repair:**
  - Require `idx + horizon < len(unique_dates)` (and `idx + 1 < len(unique_dates)`) strictly within the same fold.
  - Skip any incomplete tail signal where `T+H` lies outside the fold, record `skipped_incomplete_signals` and `skipped_reasons`, and never use its return.
  - Add explicit `entry_date` (`unique_dates[idx + 1]`) to `PortfolioLedgerRow` and enforce execution-date integrity (`signal_date < entry_date <= exit_date`, exact `T+H` index match, zero overlapping invested periods).

### Bug 2 — Silent Fallback for Missing NIFTY Exit Dates
- **Location:** `compute_nifty_aligned_benchmarks()`, lines ~428–432:
  ```python
  if exit_idx is None:
      exit_idx = min(sig_idx + horizon, len(n_work) - 1)
      missing_dates.append(row.exit_date)
  ```
- **Why this is invalid:**
  - When `row.exit_date` is missing from NIFTY data, it silently substituted `sig_idx + horizon` and still incremented `periods_matched += 1`, inflating coverage and potentially using an unintended date.
- **Repair:**
  - Never substitute a different exit date.
  - Track `missing_signal_dates`, `missing_entry_dates`, and `missing_exit_dates` separately.
  - Only increment `periods_matched` when `signal_date`, `entry_date`, and `exit_date` all exist in `nifty_df`.
  - Report explicit coverage (`periods_matched / total_ml_periods`).
