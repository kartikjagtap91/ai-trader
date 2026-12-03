# AI Trader — Locked ML Validation Protocol (`ML_VALIDATION_PROTOCOL.md`)

**Status:** Proposed Protocol (Inspection & Documentation Only — Not Yet Implemented)  
**Branch:** `phase-4-1-1-3-dividend-accounting`  
**Date:** 2026-12-03

---

## 1. Current Validation Status

- **Historical Verdict (Phases 3–3.4):** No horizon currently demonstrates credible live ML alpha. After fixing cache span bugs, benchmark alignment (`T+1 Open -> T+H Close`), fold-boundary clipping, and negative Platt slopes (`PHASE3_1_REPORT.md`, `PHASE3_2_REPORT.md`), horizons `1d–20d` were `UNDERPERFORMING` and `30d` was `INCONCLUSIVE` (`+8.90%` overall, `-10.39%` excluding best 3 periods, `15` rebalances, `LOW_CONFIDENCE` calibration).
- **Data Integrity Upgrades (Phases 4.1–4.1.1.3):** Exchange-calendar target alignment, persistent `price_basis` provenance, `569`-observation corporate-action jump quarantine, and dividend entitlement rules are in place, though pre-Task-1 `data/raw_parquet/` files still need a provenance refresh and historical universe survivorship bias (`2,640` active vs `8` historical symbols) remains unresolved.
- **Prediction Logging Status:** `core/ml/predictor.py` (`MultiStockPredictor.predict_horizon`) scores stocks on demand and returns `HorizonPredictionOutput` in memory; **no immutable, timestamped prospective prediction ledger exists yet**.

---

## 2. Evidence of Previously Used Data (No Untouched Holdout Exists)

Direct inspection of `core/ml/oos_validator.py` and Phase 3–3.4 reports confirms that **no genuinely untouched historical holdout remains** in the current 5-year dataset:

1. **Date Range & Universe Exhausted:** `PHASE3_REPORT.md` (`55` stocks) and `PHASE3_1_REPORT.md`–`PHASE3_4_REPORT.md` (`58` stocks + `^NSEI`, `71,251` pooled rows) all span **`2021-12-02` to `2026-12-02`** (`1,236` trading days in `nse_trading_calendar.parquet`).
2. **Split Geometry Consumes the End of History:** In `core/ml/oos_validator.py` (`strict_three_way_splits`, lines 230–264), `test_end_idx = n_dates - (n_folds - 1 - k) * test_len`, meaning Fold 2's test window always runs up to `n_dates` (`2026-12-02`).
3. **Repeated Evaluation & Ablation:** The 2024–2026 unseen test folds were evaluated repeatedly across Phase 3, Phase 3.1 (20d deep dive), Phase 3.2 (20d A–E ablation across `raw`, `isotonic`, `platt`), Phase 3.3, and Phase 3.4. Even the remaining `94` symbols in Phase 4.1 (`152` accepted minus `58` Phase 3 symbols) share the same `2021-12-02..2026-12-02` macro/market regime and cannot serve as an independent future holdout.

**Conclusion:** Any credible validation of future ML changes requires a **prospective, forward-only locked evaluation** starting from a frozen commit/model date (`T_lock`).

---

## 3. Proposed Locked Validation Protocol

### A. Four-Stage Responsibility Separation

| Stage | Window / Scope | Permitted Actions | Prohibited Actions |
|---|---|---|---|
| **1. Development (Train)** | Expanding window `[T_0, T_tr_end]`, purged by `H + 2` days | Feature engineering, model fitting, imputation | Peeking at Cal, Val, or Prospective data |
| **2. Calibration & Selection (Cal)** | Purged middle window `[T_cal_start, T_cal_end]`, purged by `H + 2` days | Fit `Platt` / `Isotonic` calibrators, select model family & `rank_by` | Training base estimators; peeking at Val/Prospective |
| **3. Retrospective Audit (Val)** | Historical OOS folds (e.g., Phase 4.1 `152+` universe with jump quarantine) | Regression checks, bug fixes, sanity gating before promotion | Iterating hyperparameters to chase Val metrics |
| **4. Locked Final Evaluation (Prospective)** | Strictly future dates `T > T_lock` using frozen `model_version` | Append-only prediction logging before `09:15 IST`, outcome reconciliation after `T+H` Close | **Any** tuning, feature edits, threshold changes, or retroactive re-scoring |

### B. Tamper-Evident Prospective Prediction Ledger

Before `T+1` market open (`09:15 IST`), every candidate prediction must be written to an append-only ledger (SQLite + immutable JSONL) containing:
- **Identity & Versioning:** `prediction_id`, `logged_at_utc`, `logged_at_ist`, `model_version`, `feature_version`, `git_commit`, `price_basis`.
- **Timing & Trade Window:** `signal_date` (`T`), `target_entry_date` (`T+1`), `target_exit_date` (`T+H`), `horizon_days` (`H`).
- **Inputs & Outputs:** `symbol`, `feature_hash` (SHA-256 of canonical `FEATURE_COLUMNS` vector), `raw_prob_up`, `calibrated_prob_up`, `predicted_net_ret`, `rank_score`, `rank`, `decision` (`QUALIFIED` vs `NO TRADE`).
- **Tamper Evidence:** `prev_record_hash` and `record_hash` (SHA-256 chain) so predictions cannot be altered or cherry-picked after `T+1` Open.

A separate **Outcome Reconciliation** job runs only after `T+H` Close (`15:30 IST`), appending `actual_entry_open`, `actual_exit_close`, `actual_net_ret` (price return after `0.32%` cost), `actual_up`, `quarantined_jump_flag`, `nifty_aligned_ret`, and `resolution_status` (`RESOLVED` / `QUARANTINED` / `MISSING_DATA`) without mutating the original prediction record.

---

## 4. Explicit Pass / Fail Rules

A frozen `model_version` passes prospective validation for horizon `H` **only if ALL of the following hold**:

1. **Net Returns After Costs (`0.32%` round-trip):**
   - Compounded net portfolio return `> 0.0%` AND positive mean & median period net return.
2. **Baseline Outperformance:**
   - Beats `NIFTY Rebal-Aligned (T+1 Open -> T+H Close)` net return & Sharpe.
   - Beats `Equal-Weight Universe (Rebalanced)` net return & Sharpe.
   - Beats `Momentum Top-5` net return & `NO TRADE` (`0.00%` return, `0.00%` drawdown).
3. **Drawdown & Tail Robustness:**
   - Max Drawdown `<= 1.25x` NIFTY Aligned MaxDD (and `< 20%` for `5d–30d` sleeves).
   - Net return remains `> 0.0%` after excluding the best `10%` (minimum `3`) rebalance periods (`ExBest > 0%`).
4. **Sample Size & Statistical Reliability:**
   - Minimum **`N >= 30` non-overlapping rebalance periods** (`>= 150` Top-5 trades), with `p < 0.05` (one-sided block-bootstrap / t-test) on period excess return vs. `Equal-Weight Universe` (or annualized Sharpe `> 0.50`).
5. **Regime & Temporal Consistency:**
   - Positive net return in `>= 50%` of calendar quarters and in `>= 2` of `3` NIFTY regimes (no catastrophic collapse in Bear regimes).
6. **Calibration & Ranking Quality:**
   - Unseen `ROC-AUC > 0.52`, `Calibration ECE <= 0.04`, positive Platt slope (`platt_coef > 0`), and `Top-5` net return `> Equal-Weight Universe`.

**Automatic Fail:** Any negative net return, failure to beat `Equal-Weight Universe`, `ExBest <= 0%`, or `ROC-AUC <= 0.50` over the minimum sample.

---

## 5. Evaluation Duration & Sample Size Justification

For non-overlapping periods of horizon `H` trading days, statistical precision of the mean period return scales as $\text{SE} = \sigma / \sqrt{N}$. Requiring `N >= 30` independent non-overlapping periods yields:
- **`5d` horizon:** `30 * 5 = 150` trading days ($\approx 7.5$ months).
- **`10d` horizon:** `30 * 10 = 300` trading days ($\approx 15$ months).
- **`20d` horizon:** `30 * 20 = 600` trading days ($\approx 2.5$ years) for full `N = 30` power; an interim **fail-fast gate** at `N = 15` periods ($\approx 15$ months) can retire failing models early, but cannot promote an edge unless statistically significant.
- **`30d` horizon:** `30 * 30 = 900` trading days ($\approx 3.6$ years) for `N = 30`.

**Recommendation:** Prioritize `5d` and `10d` for prospective validation (fastest path to `N >= 30` independent periods), or use staggered-cohort prospective tracking with Newey-West HAC standard errors only as a secondary diagnostic—never as a substitute for non-overlapping period accounting.

---

## 6. Handling Model Changes, Retraining & Failed Evaluations

1. **Frozen Candidate Rule:** Each candidate `model_version` is locked at `T_lock`. Any code, feature, or hyperparameter edit creates a **new** `model_version` and restarts the prospective clock at its new `T_lock`.
2. **Failed Evaluations:** A model that fails Section 4 is permanently marked `FAILED` in `ModelStore` metadata; its prospective window is archived and **never** reused to tune or validate its successor on those same dates.
3. **Scheduled Retraining:** Only pre-registered, zero-tuning automated retraining (e.g., quarterly expanding-window refit using a frozen pipeline hash) may continue under the same protocol evaluation, with each refit stamped by its `model_version` and `feature_hash`.

---

## 7. Implementation Steps (Priority Order)

1. Refresh `data/raw_parquet/` and `data/parquet_cache/` with `price_basis` provenance (`Phase 4.1.1.1`).
2. Implement append-only SHA-256 hash-chained `PredictionLedger` + post-close `OutcomeReconciler` integrated with `MultiStockPredictor.predict_horizon()`.
3. Add a `validate_prospective_ledger()` evaluator enforcing Section 4 pass/fail rules and `detect_quarantined_jumps_for_df()` filtering.
4. Mitigate survivorship bias in `nse_symbol_master.py` before running any new historical Phase 4.2 OOS benchmark.

---

## 8. Unresolved Questions & Limitations

- **Survivorship Bias:** Until historical index constituent snapshots and delisted series are added, retrospective `Val` metrics remain upper-bound estimates; prospective logging avoids survivorship bias by construction.
- **No-Trade Periods:** If `NO TRADE` triggers frequently, calendar time required to reach `N = 30` active rebalance periods will extend proportionally.
- **Dividend Cashflows:** Prospective `OutcomeReconciler` should log `price_return` by default and optionally record `dividend_cash` once `.actions` ingestion is automated.
