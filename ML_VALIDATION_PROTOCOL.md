# AI Trader — Locked ML Validation Protocol (`ML_VALIDATION_PROTOCOL.md`)

**Status:** Proposed Protocol — Statistically Revised (Inspection & Documentation Only; Not Yet Implemented)  
**Branch:** `phase-4-1-1-3-dividend-accounting`  
**Date:** 2026-12-03

> **Notice:** Nothing in this document claims the system is validated or profitable. All numeric cutoffs not derived directly from statistical theory or observed data are explicitly labeled **PROVISIONAL** pending empirical variance estimation.

---

## 1. Current Validation Status

- **Historical Verdict (Phases 3–3.4):** No horizon currently demonstrates credible live ML alpha. After fixing cache span bugs, benchmark alignment (`T+1 Open -> T+H Close`), fold-boundary clipping, and negative Platt slopes (`PHASE3_1_REPORT.md`, `PHASE3_2_REPORT.md`), horizons `1d–20d` were `UNDERPERFORMING` and `30d` was `INCONCLUSIVE` (`+8.90%` overall, `-10.39%` excluding best 3 periods, `15` rebalances, `LOW_CONFIDENCE` calibration).
- **Data Integrity Upgrades (Phases 4.1–4.1.1.3):** Exchange-calendar target alignment, persistent `price_basis` provenance, `569`-observation corporate-action jump quarantine, and dividend entitlement rules are implemented, though pre-Task-1 `data/raw_parquet/` files still require a provenance refresh and historical universe survivorship bias (`2,640` active vs `8` historical symbols) remains unresolved.
- **Prediction Logging Status:** `core/ml/predictor.py` (`MultiStockPredictor.predict_horizon`) scores stocks in memory; **no immutable, externally anchored prospective prediction ledger exists yet**.

---

## 2. Evidence of Previously Used Data (No Untouched Holdout Exists)

Direct inspection of `core/ml/oos_validator.py` and Phase 3–3.4 reports confirms that **no genuinely untouched historical holdout remains** in the current 5-year dataset:

1. **Date Range & Universe Exhausted:** `PHASE3_REPORT.md` (`55` stocks) and `PHASE3_1_REPORT.md`–`PHASE3_4_REPORT.md` (`58` stocks + `^NSEI`, `71,251` pooled rows) all span **`2021-12-02` to `2026-12-02`** (`1,236` trading days in `nse_trading_calendar.parquet`).
2. **Split Geometry Consumes History End:** In `core/ml/oos_validator.py` (`strict_three_way_splits`, lines 230–264), `test_end_idx = n_dates - (n_folds - 1 - k) * test_len`, consuming all dates up to `2026-12-02`.
3. **Repeated Evaluation & Ablation:** The 2024–2026 test folds were repeatedly evaluated across Phases 3, 3.1, 3.2 (20d A–E ablation), 3.3, and 3.4. Even the remaining `94` Phase 4.1 symbols share the same `2021-12-02..2026-12-02` macro/market regime and are not an independent future holdout.

**Conclusion:** Credible validation of any future ML model requires a **prospective, forward-only locked evaluation** starting from a frozen `T_lock`.

---

## 3. Proposed Four-Stage Architecture & Ledger Integrity

### A. Responsibility Separation

| Stage | Window / Scope | Permitted Actions | Prohibited Actions |
|---|---|---|---|
| **1. Development (Train)** | Expanding window `[T_0, T_tr_end]`, purged by `H + 2` days | Feature engineering, model fitting, imputation | Peeking at Cal, Val, or Prospective data |
| **2. Calibration & Selection (Cal)** | Purged middle window `[T_cal_start, T_cal_end]`, purged by `H + 2` days | Fit `Platt` / `Isotonic` calibrators, select model family & `rank_by` | Training base estimators; peeking at Val/Prospective |
| **3. Retrospective Audit (Val)** | Historical OOS folds (e.g., Phase 4.1 `152+` universe with jump quarantine) | Regression checks, bug fixes, sanity gating before promotion | Iterating hyperparameters to chase Val metrics |
| **4. Locked Final Evaluation (Prospective)** | Strictly future dates `T > T_lock` using frozen `strategy_version` / `model_version` | Pre-open prediction logging; post-close outcome reconciliation | **Any** tuning, feature edits, threshold changes, or post-hoc filtering |

### B. Tamper-Resistant Prospective Prediction Ledger

A local SHA-256 hash chain alone is **not sufficient** for tamper resistance because an operator with filesystem access can rewrite or regenerate the entire chain retrospectively. Therefore, the ledger requires:

1. **Independent Daily Hash Anchoring:** Before `09:15 IST` (`T+1` NSE market open), compute the daily tip `record_hash` (or Merkle root of all predictions for `signal_date = T`) and anchor it to an **independent external append-only store** (e.g., signed Git commit/tag pushed to remote, WORM cloud object-lock storage, or external timestamping service).
2. **Full Reproducibility Payload (Not Just a Feature Hash):** Each logged record must store enough immutable inputs to reproduce the prediction bit-for-bit without relying on mutable local caches:
   - `prediction_id`, `logged_at_utc`, `logged_at_ist`, `git_commit`, `model_version`, `feature_version`, `artifact_sha256`, `ranking_cfg_json`, `cost_cfg_json`
   - `signal_date` (`T`), `target_entry_date` (`T+1`), `target_exit_date` (`T+H`), `horizon_days` (`H`)
   - `symbol`, `price_basis`, `data_max_timestamp`, exact serialized `FEATURE_COLUMNS` vector (plus its `feature_hash`)
   - `raw_prob_up`, `calibrated_prob_up`, `predicted_net_ret`, `rank_score`, `rank`, `decision` (`QUALIFIED` vs `NO TRADE`), `prev_record_hash`, `record_hash`
3. **Timestamp & Session Cutoff Verification:**
   - External anchor timestamp must strictly precede `09:15:00 IST` on `target_entry_date` (`T+1`). Any prediction anchored at or after `09:15:00 IST` is automatically flagged `LATE_INVALID` and excluded from evaluation.
   - `signal_date < target_entry_date <= target_exit_date` must be verified against `NSETradingCalendar`.
4. **Separate Post-Close Outcome Reconciliation:** Runs only after `15:30 IST` on `target_exit_date`, writing to a separate outcome table (`actual_entry_open`, `actual_exit_close`, `actual_net_ret`, `actual_up`, `nifty_aligned_ret`, `quarantined_jump_flag`, `resolution_status`) without modifying the prediction record.

---

## 4. Statistical Reliability & Pass / Fail Rules

### A. Why `N >= 30` Is NOT Automatically Sufficient
- **Not Independent / Non-Normal:** Equity period returns exhibit fat tails, skewness, volatility clustering, and regime persistence; even non-overlapping `H`-day returns can have residual autocorrelation across macro regimes.
- **Low Statistical Power:** For an annualized excess Sharpe ratio of `0.50`, `N = 30` periods at `H = 5d` spans only `150` trading days ($\approx 0.60$ years), giving an expected $t$-stat of $\text{SR}\sqrt{T} \approx 0.50\sqrt{0.60} \approx 0.39$ ($p \approx 0.35$). Even at `H = 20d` (`2.4` years), $\text{SR}\sqrt{T} \approx 0.77$ ($p \approx 0.22$).
- **Rule:** **`Sharpe > 0.50` MUST NOT substitute for statistical significance.** `N >= 30` non-overlapping periods is treated only as a **PROVISIONAL operational minimum** for variance/CI estimation, not proof of significance.

### B. Required Statistical Tests, Confidence Intervals & Multiple-Testing Control
1. **Primary Hypothesis Test:** Paired one-sided **stationary/circular block bootstrap** (10,000 resamples, automatic block length) and **Newey-West HAC $t$-test** on period excess returns $e_t = r_{\text{ML},t} - r_{\text{bench},t}$ (and log excess returns $\log(1+r_{\text{ML},t}) - \log(1+r_{\text{bench},t})$) against `Equal-Weight Universe` and `NIFTY Rebal-Aligned`.
2. **Confidence Intervals:** Report **95% BCa/percentile bootstrap CIs** for mean period excess return, compounded excess return, and annualized Sharpe. Statistical evidence requires **lower 95% CI bound `> 0`** (one-sided $p < 0.05$).
3. **Multiple Horizons & Repeated Comparisons:** Because 7 horizons (`1d..30d`) and multiple models exist:
   - Either **pre-register one primary `(horizon, strategy_version)`** before `T_lock` (exact $p < 0.05$ applies to that single pre-registered hypothesis), **OR**
   - Apply **Benjamini-Hochberg FDR** (or **Romano-Wolf stepdown**) across all evaluated `(horizon, candidate)` hypotheses simultaneously.

### C. Prediction Quality Metrics (Separated from Trading Profitability)
Predictive skill and trading profitability are evaluated **independently** (a model can have `AUC > 0.50` yet lose money after costs/turnover, or have positive short-sample returns by luck with `AUC <= 0.50`):
1. **ROC-AUC:** Do not rely on an arbitrary `0.52` cutoff alone. Require **lower 95% DeLong/block-bootstrap CI bound `> 0.50`** (`AUC > 0.52` is retained only as a **PROVISIONAL** operational target pending prospective variance data).
2. **Expected Calibration Error (ECE) & Brier Skill Score (BSS):**
   - Computed over the fixed probability bands in `verify_calibration_bands()` (`core/ml/oos_validator.py:542-566`: `<50%, 50-55%, 55-60%, 60-65%, 65-70%, 70%+`) as $\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}|\text{acc}(b)-\text{conf}(b)|$, flagging any bin with $n_b < 20$ as `insufficient_samples` (and switching to equal-mass quantile bins if fewer than 3 bands reach $n_b \ge 20$).
   - Primary proper scoring rule: **Brier Skill Score $\text{BSS} = 1 - \text{Brier}/\text{Brier}_{\text{prior}} > 0$**. `ECE <= 0.04` is marked **PROVISIONAL** (anchored to Phase 3.1/3.2 observed `0.014–0.040`).
3. **Platt Slope (`platt_coef > 0`):** Required strictly as a **monotonicity sanity check** (preventing rank inversion seen in Phase 3.2 `5d`/`10d`), **not** as proof of calibration quality or profitability.

### D. Realistic Trading Costs (Audit of `0.32%` Assumption)
Inspection of `CostConfig` (`config.py:25-34`) and `DEFAULT_ROUND_TRIP_COST_PCT = 0.0032` (`dataset_builder.py:19`) shows:
- **Modeled in `CostConfig`:** `brokerage_pct = 0.03%` (capped Rs 20/order), `stt_delivery_pct = 0.10%` per side, `exchange_txn_pct = 0.00325%` per side, `sebi_charges_pct = 0.0001%` per side, `gst_pct = 18%` on brokerage + exchange txn, and `slippage_pct = 5 bps` per side.
- **Missing from `CostConfig` and `0.32%` flat assumption:** **Stamp duty** (buy-side delivery), **DP/CDSL demat debit charges** (sell-side delivery), and an explicit **bid/ask spread** component (critical for mid/small-cap stocks in the expanded 152-stock universe, where `5 bps` slippage can be optimistic; also small tickets where Rs 20/order exceeds `0.03%`).
- **Requirement:** Do **not** hardcode unverified current statutory rates. All cost components (brokerage, STT, exchange, GST, stamp duty, SEBI, DP, spread, slippage) must be **configurable and versioned** in `CostConfig` before live evaluation, and prospective returns must be reported under **`1.0x` configured cost** plus **`1.5x` and `2.0x` cost/spread stress tests**.

### E. Fair Benchmark Comparison & Construction Rules
All portfolios use identical `signal_date`, `entry_date` (`T+1 Open`), `exit_date` (`T+H Close`), initial capital, `0%` leverage, configurable costs, and matched-period exclusion when NIFTY has missing dates (`ml_matched_return_pct`):
- **`ML Top-5`:** Top 5 by `rank_score` among `rank_stocks()`-eligible symbols (`1/k` equal weight; earns `0%` cash return on `NO TRADE` dates, tracking actual exposure `%`).
- **`Momentum Top-5`:** Top 5 by trailing `ret_20d` among the exact same eligible universe on `signal_date`, equal weight, identical costs.
- **`Equal-Weight Universe (Rebalanced)`:** `1/N` across all valid universe symbols on `signal_date`, identical costs.
- **`NIFTY Rebal-Aligned`:** `^NSEI` `T+1 Open -> T+H Close` on identical rebalance dates (reported alongside `NIFTY Continuous Buy & Hold` as a passive reference; any ETF-tracking friction is noted explicitly).
- **`NO TRADE` Baseline:** Cash floor (`0.00%` return, `0.00%` drawdown, `₹0` cost). `ML Top-5` must outperform `NO TRADE` overall, and active `ML Top-5` dates must outperform `Equal-Weight Universe` on those same active dates.

### F. Robustness, Drawdown & Anti-Cherry-Picking Rules
- **Best-Period Exclusion (`ExBest`):** Exclude the top $\max(1, \lceil 0.10 N \rceil)$ periods as a **PROVISIONAL concentration diagnostic** (identifying single-event luck without penalizing genuine positive-skew strategies as an automatic hard fail).
- **Drawdown Comparison:** Replace arbitrary `1.25x` / `20%` rules with **Calmar / Return-to-MaxDD ratio** and **Ulcer Index / 95% CDaR** compared directly against `NIFTY Rebal-Aligned` and `Equal-Weight Universe` over the same window (any fixed `20%` cap is **PROVISIONAL** risk-budget policy).
- **Quarantined Events & Missing Outcomes:** Quarantined jumps (`detect_quarantined_jumps_for_df()`) and missing prices must follow **pre-registered deterministic rules** — never selective post-hoc exclusion. Report **both** (1) the deterministic quarantine-filtered return and (2) a conservative sensitivity bound (imputing `-default_stop_loss_pct` or raw return for unresolved outcomes if `> 1%` of trades are affected).

---

## 5. Model Versioning & Retraining Rules

- **What Constitutes a New `model_version`:** Any change to model family, hyperparameters, `FEATURE_VERSION`, training-universe rules, calibrator type, `RankingConfig`, or `CostConfig` creates a new immutable `model_version` + `artifact_sha256` and **restarts the prospective clock (`T_lock`)**.
- **Scheduled Retraining:** Pre-registered, zero-tuning automated retraining (e.g., quarterly expanding-window refit using a frozen `pipeline_sha256`, `FEATURE_VERSION`, and `RankingConfig`) evaluates the **pipeline** as a single `strategy_version` across refits, stamping each refit with `strategy_version.retrain_seq` so both cumulative and per-refit results remain auditable.
- **Failed Evaluations:** Marked `FAILED` permanently; its prospective window is never reused to tune or validate its successor.

---

## 6. Implementation Steps (Priority Order)

1. Refresh `data/raw_parquet/` and `data/parquet_cache/` with `price_basis` provenance (`Phase 4.1.1.1`).
2. Update `CostConfig` to parameterize stamp duty, DP charges, and explicit bid/ask spread, and verify current statutory Indian equity rates.
3. Implement `PredictionLedger` (full reproducibility payload + external daily hash anchor before `09:15 IST`) and post-close `OutcomeReconciler`.
4. Implement `validate_prospective_ledger()` with block-bootstrap / HAC CIs, FDR control, `BSS`, `ECE`, and stress-cost reporting.
5. Mitigate survivorship bias in `nse_symbol_master.py` before running any new historical Phase 4.2 OOS benchmark.

---

## 7. Unresolved Questions & Decisions Needed

1. **Primary Pre-Registered Horizon:** Should prospective validation pre-register `5d` (`~7.5` months for `N=30`) or `10d` (`~15` months for `N=30`) as the primary hypothesis to avoid multi-horizon FDR dilution?
2. **External Anchor Mechanism:** Which external append-only store will hold the daily pre-open `09:15 IST` hash anchor (signed Git tag pushed to GitHub vs. cloud WORM bucket)?
3. **Current Statutory Cost Rates:** Exact current Indian delivery stamp duty, DP sell charge, and mid/small-cap spread assumptions must be verified and configured in `CostConfig` before starting prospective logging.
