# AI Trader 2.0 — Phase 3.2 Final Benchmark Alignment & Ranking Audit (`PHASE3_2_REPORT.md`)

**Branch:** `phase-3-2-final-validation-audit` (branched from `phase-3-1-portfolio-audit`)  
**Date:** 2026-12-02  
**Status:** Phase 3.2 Complete (`PHASE3_REPORT.md` and `PHASE3_1_REPORT.md` preserved untouched)

---

## 1. NIFTY Benchmark Alignment (`T+1 Open -> T+H Close` vs. Continuous Buy & Hold)

Both NIFTY benchmarks were computed over the exact 58-stock unseen test windows (`2021-12-02..2026-12-02` dataset; `nifty_missing_dates = []` across all 7 horizons):
- **`NIFTY Rebal-Aligned (T+1 Open -> T+H Close)`:** Enters NIFTY at `T+1 Open` and exits at `T+H Close` on the exact same signal/exit dates as the ML ledger, compounding non-overlapping periods.
- **`NIFTY Continuous Buy & Hold (Close-to-Close)`:** Passive Close-to-Close return from the first unseen test date to the last unseen test date, **including returns between fold boundaries**.

| Horizon | ML Top-5 (`rank_by=auto`) | Raw Top-5 | Platt Top-5 | NIFTY Aligned (`T+1 Open -> T+H Close`) | NIFTY Continuous Buy & Hold | Decision |
|---:|---:|---:|---:|---:|---:|---|
| **1d** | -83.11% (`raw`) | -83.11% | -83.11% | -3.74% | +10.40% | **UNDERPERFORMING** |
| **3d** | -39.97% (`calibrated`) | -39.97% | -39.97% | -2.89% | +8.88% | **UNDERPERFORMING** |
| **5d** | **-26.68%** (`raw`) | -26.68% | -32.91% | +9.07% | +10.58% | **UNDERPERFORMING** |
| **10d** | -7.79% (`calibrated`) | -7.79% | -2.12% | +7.33% | +4.58% | **UNDERPERFORMING** |
| **15d** | -14.42% (`calibrated`) | -14.42% | -14.42% | +4.09% | +1.49% | **UNDERPERFORMING** |
| **20d** | -22.27% (`calibrated`) | -22.27% | -22.27% | -6.19% | -4.51% | **UNDERPERFORMING** |
| **30d** | +8.90% (`calibrated`) | +8.90% | +8.90% | -0.52% | -2.45% | **INCONCLUSIVE** |

---

## 2. Platt Calibration Slope Audit & Ranking Reversal Prevention

Audited `platt.coef_[0][0]`, Spearman rank correlation (`Raw` vs `Platt`), and Top-5 symbol overlap across all 3 unseen test folds per horizon:

- **Negative Platt Slopes Detected:**
  - **`5d` Fold 0:** `platt_coef = -0.0344` (`negative`), `rank_corr = -1.0`, `avg_top5_overlap = 0.0` → `rank_by=auto` fell back to `raw`.
  - **`5d` Fold 2:** `platt_coef = -0.1120` (`negative`), `rank_corr = -1.0`, `avg_top5_overlap = 0.0` → `rank_by=auto` fell back to `raw`.
  - **`10d` Fold 2:** `platt_coef = -0.0723` (`negative`), `rank_corr = -1.0`, `avg_top5_overlap = 0.0` → `rank_by=auto` fell back to `raw`.
- **Positive Platt Slopes:** On `1d, 3d, 15d, 20d, 30d`, all 3 folds had positive `platt_coef` (`+0.0215` to `+3.1656`), `rank_corr = +1.0`, and `avg_top5_overlap = 5.0 / 5.0`.
- **Impact:** Preventing negative Platt slopes from reversing rankings improved `5d` ML Top-5 from `-32.91%` (Platt reversed) to `-26.68%` (Raw), while `20d` and `30d` were unaffected (`rank_corr = +1.0`).

---

## 3. Controlled 20-Day Result Comparison (A–E)

Executed on the exact same cached 5-year NSE dataset (`58` stocks vs `55` stocks excluding `INFY.NS`, `LT.NS`, `SUNPHARMA.NS`):

| Config | Description | Rebalances | Total Return | Sharpe | Max Drawdown | Win Rate |
|---|---|---:|---:|---:|---:|---:|
| **A** | 55 stocks, continuous `unique_dates[::20]`, Isotonic | 24 | **-28.58%** | -0.751 | -29.36% | 37.5% |
| **B** | 58 stocks, continuous `unique_dates[::20]`, Isotonic | 24 | **-16.22%** | -0.375 | -22.97% | 33.3% |
| **C** | 58 stocks, fold-boundary sim, Isotonic | 24 | **-29.56%** | -0.840 | -33.17% | 29.2% |
| **D** | 58 stocks, fold-boundary sim, **Raw** | 24 | **-22.27%** | -0.579 | -26.20% | 41.7% |
| **E** | 58 stocks, fold-boundary sim, **Platt** | 24 | **-22.27%** | -0.579 | -26.20% | 41.7% |

**Conclusion on 20d:** Platt calibration (`E`) and Raw ranking (`D`) produced identical `-22.27%` returns (`rank_corr = +1.0` on all 3 folds). Therefore, **Platt calibration did NOT cause the 20d drop**; the 20d strategy shows no consistent positive edge across any of the 5 controlled configurations.

---

## 4. Tests & Verification
- Added `tests/test_phase3_2_audit.py` (2 tests: multi-fold NIFTY aligned/continuous benchmarks + missing NIFTY date handling; Platt slope audit + negative-slope ranking protection).
- **Full Test Suite (`python -m pytest -v`):** **31 passed in 59.44s**.
- **`python -m py_compile app.py`:** exited with code `0`.
