# AI Trader 2.0 — Phase 3.2 Final Benchmark Alignment & Ranking Audit (`PHASE3_2_AUDIT.md`)

**Branch:** `phase-3-2-final-validation-audit` (branched from `phase-3-1-portfolio-audit`)  
**Date:** 2026-12-02

---

## 1. Inspection of `core/ml/oos_validator.py` & `core/ml/dataset_builder.py`

### Finding 1 — NIFTY Benchmark Entry/Exit & Fold-Boundary Gap
- **Location:** `core/ml/oos_validator.py` (`compute_nifty_passive_return`, lines 346–361)
- **Issues Identified:**
  1. `compute_nifty_passive_return` computed `sub["close"].iloc[-1] / sub["close"].iloc[0]` inside each fold separately, multiplying fold returns together. This **omits returns between fold boundaries** (`[fold_k_end, fold_{k+1}_start]`).
  2. It used **Close-to-Close** prices instead of the ML portfolio's exact execution convention (`T+1 Open` entry to `T+H Close` exit from `dataset_builder.py`).
  3. It did not report missing NIFTY dates.
- **Repair:** Implement `compute_nifty_aligned_benchmarks(ledger, test_df, nifty_df)` returning:
  - `nifty_rebal_aligned_return_pct`: Enters NIFTY at `T+1 Open` and exits at `T+H Close` for every non-overlapping rebalance period in the ML ledger, logging any missing NIFTY dates.
  - `nifty_continuous_buy_hold_pct`: Conventional continuous NIFTY Close-to-Close return from the very first unseen test date to the very last unseen test date (including between fold boundaries).

### Finding 2 — Platt Calibration Coefficient & Silent Ranking Reversal
- **Location:** `core/ml/oos_validator.py` (`_fit_platt_calibrator`, lines 387–390, and `validate_horizon_oos`, lines 468–481)
- **Issues Identified:**
  1. `_fit_platt_calibrator` fits `LogisticRegression` on `cal_probs` vs `y_cal`. When `cal_probs` has a negative correlation with `y_cal` on a noisy calibration fold, `platt.coef_[0][0]` becomes **negative**.
  2. When `chosen_p = te_platt_p` is used both for probability calibration **and** for Top-5 stock ranking (`sort_values("prob_up", ascending=False)`), a negative Platt slope **silently reverses the entire stock ranking** (lowest raw probability stocks are picked as Top-5!).
- **Repair:**
  1. Decouple probability calibration from stock ranking (`rank_by="raw"` vs `rank_by="calibrated"`, defaulting to `"raw"` whenever `platt_coef <= 0` so a negative slope never silently reverses rankings).
  2. Record per-fold `platt_coef`, `platt_slope_sign`, Spearman `rank_corr_raw_vs_platt`, Raw Top-5 vs Platt Top-5 symbol overlap, and Raw Top-5 return vs Platt Top-5 return across all 7 horizons.

### Finding 3 — Attribution of the 20-Day Result Change (`+26.54%` → `-22.27%`)
- **Need:** Run a controlled A–E ablation on the exact 5-year NSE dataset to isolate how much of the change came from:
  - (A) Original 55-stock universe + old continuous `unique_dates[::20]` + Isotonic
  - (B) Expanded 58-stock universe + old continuous `unique_dates[::20]` + Isotonic
  - (C) Expanded 58-stock universe + fold-boundary simulation + Isotonic
  - (D) Expanded 58-stock universe + fold-boundary simulation + Raw probability ranking
  - (E) Expanded 58-stock universe + fold-boundary simulation + Platt probability ranking
