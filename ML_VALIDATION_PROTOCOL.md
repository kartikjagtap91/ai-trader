# AI Trader — Locked ML Validation Protocol (`ML_VALIDATION_PROTOCOL.md`)

**Status:** Proposed Protocol — Multi-Track Architecture (Inspection & Documentation Only; Not Yet Implemented)  
**Branch:** `phase-4-1-1-3-dividend-accounting`  
**Date:** 2026-12-03

> **Notice:** Nothing in this document claims the system is validated, ready for live trading, or profitable. All numeric thresholds not derived directly from statistical theory or observed data are explicitly labeled **PROVISIONAL** pending empirical variance estimation.

---

## 1. Current Validation Status & Rejection of Single Universal Horizon

- **Historical Verdict (Phases 3–3.4):** No horizon currently demonstrates credible live ML alpha (`1d–20d` `UNDERPERFORMING`, `30d` `INCONCLUSIVE` at `+8.90%` overall / `-10.39%` excluding best 3 periods, `15` rebalances, `LOW_CONFIDENCE` calibration).
- **Architectural Decision:** One universal primary prediction horizon is **rejected**. AI Trader must maintain **three isolated validation tracks**—**Intraday**, **Swing**, and **Positional**—each with its own pre-registered primary hypothesis, `strategy_version` / `model_version`, prediction ledger, cost & execution model, benchmarks, evaluation horizon, and pass/fail criteria.
- **Data Integrity Upgrades (Phases 4.1–4.1.1.3):** Exchange-calendar target alignment, persistent `price_basis` provenance, `569`-observation corporate-action jump quarantine, and dividend entitlement rules are implemented for daily (`1d`) equities, though pre-Task-1 `data/raw_parquet/` files still require a provenance refresh and historical universe survivorship bias (`2,640` active vs `8` historical symbols) remains unresolved.
- **Prediction Logging Status:** `core/ml/predictor.py` (`MultiStockPredictor.predict_horizon`) scores stocks in memory; **no immutable, externally anchored prospective prediction ledger exists yet**.

---

## 2. Evidence of Previously Used Data (No Untouched Holdout Exists)

Direct inspection of `core/ml/oos_validator.py` and Phase 3–3.4 reports confirms that **no genuinely untouched historical holdout remains** in the current 5-year dataset:

1. **Date Range & Universe Exhausted:** `PHASE3_REPORT.md` (`55` stocks) and `PHASE3_1_REPORT.md`–`PHASE3_4_REPORT.md` (`58` stocks + `^NSEI`, `71,251` pooled rows) all span **`2021-12-02` to `2026-12-02`** (`1,236` trading days in `nse_trading_calendar.parquet`).
2. **Split Geometry Consumes History End:** In `core/ml/oos_validator.py` (`strict_three_way_splits`, lines 230–264), `test_end_idx = n_dates - (n_folds - 1 - k) * test_len`, consuming all dates up to `2026-12-02`.
3. **Repeated Evaluation & Ablation:** The 2024–2026 test folds were repeatedly evaluated across Phases 3, 3.1, 3.2 (20d A–E ablation), 3.3, and 3.4. Even the remaining `94` Phase 4.1 symbols share the same `2021-12-02..2026-12-02` macro/market regime and are not an independent future holdout.

**Conclusion:** Credible validation for every track requires a **prospective, forward-only locked evaluation** starting from a track-specific frozen `T_lock`.

---

## 3. Four-Stage Architecture & Shared vs. Separate Infrastructure

### A. Four-Stage Responsibility Separation (Per Track)

| Stage | Window / Scope | Permitted Actions | Prohibited Actions |
|---|---|---|---|
| **1. Development (Train)** | Expanding window `[T_0, T_tr_end]`, purged by `H + embargo` | Track-specific features, model fitting, imputation | Peeking at Cal, Val, or Prospective data |
| **2. Calibration & Selection (Cal)** | Purged middle window `[T_cal_start, T_cal_end]`, purged by `H + embargo` | Fit `Platt` / `Isotonic` calibrators, select model family & `rank_by` | Training base estimators; peeking at Val/Prospective |
| **3. Retrospective Audit (Val)** | Historical OOS folds for that track | Regression checks, bug fixes, sanity gating before promotion | Iterating hyperparameters to chase Val metrics |
| **4. Locked Final Evaluation (Prospective)** | Strictly future dates `T > T_lock` using frozen `strategy_version` / `model_version` | Pre-cutoff prediction logging; post-close outcome reconciliation | **Any** tuning, feature edits, threshold changes, or post-hoc filtering |

### B. Shared Infrastructure vs. Track-Isolated State

- **Shared Reusable Components:**
  - Canonical `PredictionLedger` schema, SHA-256 record chaining, and external timestamped daily hash-anchoring client.
  - `OutcomeReconciler` framework, `NSETradingCalendar` validation, `CorporateActionRegistry` / `detect_quarantined_jumps_for_df()` quarantine engine.
  - Statistical evaluation engine: stationary/circular block bootstrap (10,000 resamples), Newey-West HAC $t$-tests, Brier Skill Score (`BSS`), `ECE` binning, DeLong/bootstrap AUC CIs, and `1.0x / 1.5x / 2.0x` cost stress runner.
- **Strictly Isolated Per Track (Never Pooled):**
  - Separate ledger tables/files (`ledger_intraday`, `ledger_swing`, `ledger_positional`) and separate external anchor namespaces.
  - Separate `strategy_version` / `model_version`, `FEATURE_VERSION`, `CostConfig`, execution timing rules, benchmarks, and pass/fail scorecards.

### C. Tamper-Resistant Prospective Prediction Ledger

A local SHA-256 hash chain alone is **not sufficient** because an operator with filesystem access can rewrite or regenerate the entire chain retrospectively. Every track's ledger requires:
1. **Independent Daily Hash Anchoring:** Anchor the daily tip `record_hash` (or Merkle root) to an **independent external append-only store** (e.g., signed Git tag pushed to GitHub or WORM cloud object-lock storage) strictly **before** the track's market-entry cutoff (`< 09:15:00 IST` for Swing/Positional `T+1 Open`; pre-bar timestamp for Intraday). Late records are flagged `LATE_INVALID` and excluded.
2. **Full Reproducibility Payload:** Store `prediction_id`, `track`, `logged_at_utc`, `logged_at_ist`, `git_commit`, `strategy_version`, `model_version`, `feature_version`, `artifact_sha256`, `ranking_cfg_json`, `cost_cfg_json`, `signal_date`, `target_entry_date`, `target_exit_date`, `horizon`, `symbol`, `price_basis`, `data_max_timestamp`, exact serialized feature vector + `feature_hash`, `raw_prob_up`, `calibrated_prob_up`, `predicted_net_ret`, `rank_score`, `rank`, `decision` (`QUALIFIED` vs `NO TRADE`), `prev_record_hash`, and `record_hash`.
3. **Separate Post-Close Outcome Reconciliation:** Writes `actual_entry_px`, `actual_exit_px`, `actual_net_ret`, `actual_up`, `benchmark_aligned_ret`, `quarantined_jump_flag`, and `resolution_status` to a separate outcome table only after exit close, never modifying prediction rows.

---

## 4. Strategy-Specific Validation Tracks

### Track 1: Swing Trading (Recommended Initial Rollout Track)

- **Status:** **CANDIDATE FOR INITIAL PROSPECTIVE LOGGING** (after `data/raw_parquet/` provenance refresh and `CostConfig` / `PredictionLedger` implementation).
- **Candidate Horizons & Pre-Registration Rule:**
  - Evaluates **`5`, `10`, and `20` trading-day** candidates.
  - **Mandatory Pre-Registration:** Exactly **one** primary horizon (`5d`, `10d`, or `20d`) must be selected and locked in the ledger metadata **before** `T_lock`. The remaining two horizons are logged strictly as **secondary/exploratory**; selecting the winning horizon after observing prospective results is strictly prohibited.
- **Primary Hypothesis:** Frozen `swing_strategy_v1` outperforms matched-period `Equal-Weight Universe`, `NIFTY Rebal-Aligned`, `Momentum Top-5`, and `NO TRADE` net of realistic delivery costs on `T+1 Open -> T+H Close`.
- **Execution & Cost Model:**
  - Entry `T+1 Open`, Exit `T+H Close`, `0%` leverage, non-overlapping rebalances (plus optional staggered diagnostic).
  - Delivery `CostConfig` (must parameterize brokerage, delivery STT, exchange txn, GST, SEBI charges, **stamp duty**, **DP/CDSL sell charges**, explicit **bid/ask spread**, and **slippage** — never hardcoding unverified statutory rates; stressed at `1.0x`, `1.5x`, `2.0x`).
- **Benchmarks (Identical Dates, Capital, Costs, Matched Missing-Date Rules):**
  - `ML Top-5` (equal weight `1/k` on `rank_stocks()`-eligible symbols; `0%` cash on `NO TRADE` dates)
  - `Momentum Top-5` (trailing `ret_20d` on identical eligible universe)
  - `Equal-Weight Universe (Rebalanced)` (`1/N` on identical dates & costs)
  - `NIFTY Rebal-Aligned` (`^NSEI` `T+1 Open -> T+H Close`, plus `NIFTY Continuous Buy & Hold` reference)
  - `NO TRADE` (`0.00%` return, `0.00%` drawdown, `₹0` cost)
- **Evaluation Period & Sample Size:**
  - `N >= 30` non-overlapping periods is a **PROVISIONAL operational minimum** only (`~7.5` months at `5d`, `~15` months at `10d`, `~2.5` years at `20d`), explicitly **not** a guarantee of statistical power (at annualized excess $\text{SR}=0.50$, `5d` over `0.60` yrs yields $\text{SR}\sqrt{T}\approx 0.39$).
- **Pass/Fail Criteria:** Block-bootstrap / Newey-West HAC **one-sided 95% lower confidence bound `> 0`** on period excess returns (consistent with one-sided $p < 0.05$; a two-sided 95% CI lower bound `> 0` is stricter at one-sided $p < 0.025$); `AUC` one-sided 95% lower CI bound `> 0.50` (`AUC > 0.52` **PROVISIONAL**); `BSS > 0` (`ECE <= 0.04` **PROVISIONAL**); `platt_coef > 0` monotonicity check; positive net return under `1.5x` cost stress; Calmar / CDaR competitive vs `NIFTY Rebal-Aligned`.

---

### Track 2: Intraday Trading (`NOT READY`)

- **Status:** **`NOT READY` — NO-GO** for prospective ML validation. **Do not reuse daily (`1d`) data, calendar, or cost assumptions.**
- **Mandatory Prerequisites Before Setting `T_lock`:**
  1. **Intraday Data & Timestamp Integrity:** Verified multi-year NSE `5m`/`15m` historical OHLCV with exact IST session boundaries (`09:15–15:30 IST`), corporate-action/split consistency, and zero synthetic/daily fallback.
  2. **Intraday Execution Simulation:** Realistic bar-fill latency (e.g., signal at bar `t` close -> fill at bar `t+1` open + spread/slippage), no same-bar high/low lookahead, liquidity/volume participation caps, and mandatory MIS square-off before `15:15–15:20 IST`.
  3. **Intraday Cost Model:** Configurable intraday `CostConfig` (intraday STT on sell side only, intraday brokerage, exchange, GST, SEBI, stamp duty, explicit bid/ask spread, and market-impact slippage — all verified before activation).
  4. **Intraday Features & Purging:** Dedicated intraday feature set (`FEATURE_VERSION_INTRADAY`) and session-aware purging/embargo.
- **Track Design & Provisional Pass/Fail Framework (Once Prerequisites Pass):**
  - Pre-registered primary horizon (e.g., `N` intraday bars or `signal_bar+1 Open -> square-off / target exit`, **PROVISIONAL**), separate `ledger_intraday`, pre-bar external hash anchor, and intraday benchmarks (`VWAP / Intraday Momentum Top-K`, `NIFTY Intraday Session`, `NO TRADE`).
  - **Dependence & Sample Planning:** Aggregate intraday trade returns to **session-level daily excess returns** (so within-day autocorrelation never inflates $N$); `>= 60–100` independent trading sessions is a **PROVISIONAL** operational minimum for variance estimation, not proof of power.
  - **Statistical & Quality Criteria (All Numeric Cutoffs Provisional):** Session-level block-bootstrap / Newey-West HAC **one-sided 95% lower confidence bound `> 0`** (one-sided $p < 0.05$; two-sided 95% CI lower bound `> 0` is stricter at one-sided $p < 0.025$) vs `NIFTY Intraday Session` and `VWAP / Intraday Momentum Top-K`; positive net return under `1.0x`, `1.5x`, and `2.0x` intraday `CostConfig` stress tests and `> 0%` vs `NO TRADE`; `AUC` one-sided 95% lower CI bound `> 0.50` (`> 0.52` **PROVISIONAL**); `BSS > 0` (`ECE <= 0.04` **PROVISIONAL** across $n_b \ge 20$ bins or quantile fallback); `platt_coef > 0`; session-level Calmar / 95% CDaR competitive vs `NIFTY Intraday Session`, plus `ExBest` ($\max(1, \lceil 0.10 N_{\text{sessions}} \rceil)$) diagnostic.

---

### Track 3: Positional Trading (`DEFERRED / NOT READY FOR INITIAL ROLLOUT`)

- **Status:** **`DEFERRED`** — separate longer-horizon track (`30d+`, e.g. `30`, `60`, or `90` trading days). **Swing thresholds do not automatically apply.**
- **Why Swing Thresholds Do Not Apply:**
  - Lower rebalance frequency means `N = 30` non-overlapping periods requires **`~3.6` years** at `30d` (or **`~7.1` years** at `60d`), making pure non-overlapping prospective validation slow and sensitive to single-cycle macro regimes.
  - Over `30d–90d` holds, **dividend cashflows** (`compute_ca_aware_trade_return()` with cached `.actions` data) and **survivorship bias** (`nse_symbol_master.py`) materially affect benchmark comparisons, while turnover costs are a smaller fraction of return than in `5d–10d` Swing.
- **Prerequisites, Cost Model & Sample-Size Planning:**
  - Automated Yahoo/exchange `.actions` dividend persistence + survivorship-bias mitigation before `T_lock`.
  - **Delivery `CostConfig` & Stress Testing:** Uses the same parameterized delivery `CostConfig` as Swing (brokerage, delivery STT, exchange txn, GST, SEBI, stamp duty, DP/CDSL sell charges, explicit bid/ask spread, slippage) and must pass **`1.0x`, `1.5x`, and `2.0x` cost stress tests** on both executable price return and dividend-inclusive total return.
  - **Provisional Sample-Size & Statistical-Power Planning Method:** Rather than inventing an arbitrary fixed $N$, required prospective duration $T_{\text{req}}$ (in years) is planned from target annualized excess Sharpe $\text{SR}$, one-sided $\alpha=0.05$ ($z_{0.95}=1.645$), and target power $1-\beta=0.80$ ($z_{0.80}=0.842$) via $T_{\text{req}} \approx (z_{1-\alpha} + z_{1-\beta})^2 / \text{SR}^2$ (e.g., $\approx 6.2$ years at $\text{SR}=1.0$, $\approx 24.7$ years at $\text{SR}=0.50$). This Gaussian/independent-return formula is an **optimistic lower-bound planning estimate**: fat tails, overlapping returns, serial dependence, and reduced effective sample size can materially increase the required evaluation duration. Final statistical adequacy must be assessed using the pre-registered Newey-West HAC (lag $\ge H$) and circular block-bootstrap (block length $\ge H$) methods on staggered-cohort and non-overlapping returns, never from the planning formula alone.
  - Pre-registered primary horizon (`30d`, `60d`, or `90d`), separate `ledger_positional`, `NIFTY Rebal-Aligned (Total Return / Price Return)` benchmark, and Section 5 statistical/quality gates.

---

## 5. Statistical Safeguards, Multiple Testing & Anti-Cherry-Picking

1. **Statistical Power & Non-Substitution:** `Sharpe > 0.50` and `N >= 30` **never** substitute for significance. Period excess returns $e_t = r_{\text{ML},t} - r_{\text{bench},t}$ and log excess returns must pass a **one-sided block-bootstrap / Newey-West HAC 95% lower confidence bound `> 0`** (consistent with one-sided $p < 0.05$; a two-sided 95% CI lower bound `> 0` is stricter at one-sided $p < 0.025$).
2. **Multiple-Testing Control Across Strategies & Horizons:**
   - Testing 3 tracks × multiple horizons × multiple models inflates family-wise false-positive risk ($\alpha_{\text{FWER}} = 1 - (1 - \alpha)^M$).
   - **Rule:** Pre-register **one** primary `(track, horizon, strategy_version)` hypothesis per active track before `T_lock`. Whenever multiple secondary/exploratory horizons or multiple active tracks are evaluated, apply **Benjamini-Hochberg FDR** (or **Romano-Wolf stepdown**) across the full family of tested hypotheses.
3. **Prediction Quality vs. Profitability:** Both **predictive skill** (`AUC` one-sided 95% lower CI bound `> 0.50`, `BSS > 0`, `ECE` across `verify_calibration_bands()` bins with $n_b \ge 20$ or quantile fallback, `platt_coef > 0`) AND **net portfolio profitability** are required independently.
4. **Robustness & Quarantine Rules:**
   - `ExBest` excludes top $\max(1, \lceil 0.10 N \rceil)$ periods as a **PROVISIONAL concentration diagnostic**.
   - Drawdown uses **Calmar / Return-to-MaxDD** and **Ulcer Index / 95% CDaR** vs `NIFTY Rebal-Aligned` (any fixed cap like `20%` is **PROVISIONAL** policy).
   - Quarantined jumps (`detect_quarantined_jumps_for_df()`) and missing outcomes follow pre-registered deterministic rules—never post-hoc exclusion—reported with a worst-case sensitivity bound if `> 1%` of trades are unresolved.

---

## 6. Model Versioning & Retraining Rules

- **New `model_version`:** Any change to model family, hyperparameters, `FEATURE_VERSION`, training-universe rules, calibrator, `RankingConfig`, or `CostConfig` creates an immutable `model_version` + `artifact_sha256` and **restarts `T_lock`** for that track.
- **Scheduled Retraining:** Pre-registered, zero-tuning automated refits (frozen `pipeline_sha256`, `FEATURE_VERSION`, `RankingConfig`) evaluate under the same `strategy_version`, stamped as `strategy_version.retrain_seq`.
- **Failed Evaluations:** Marked `FAILED` permanently; the failed window is never reused to tune or validate its successor.

---

## 7. Initial Rollout Sequence (Safest Path)

1. **Phase A (Immediate Prerequisite):** Refresh `data/raw_parquet/` and `data/parquet_cache/` with `price_basis` provenance, and parameterize stamp duty, DP charges, and bid/ask spread in `CostConfig`.
2. **Phase B (First Active Track — Swing):** Build shared `PredictionLedger` + external daily `< 09:15 IST` hash anchoring + `OutcomeReconciler`, pre-register **one** Swing primary horizon (`5d`, `10d`, or `20d`) before `T_lock`, and begin prospective shadow logging on Swing only.
3. **Phase C (Deferred Tracks):** Keep **Intraday (`NOT READY`)** and **Positional (`DEFERRED`)** offline until their explicit prerequisites (historical intraday data/execution sim for Intraday; `.actions` dividend persistence + survivorship mitigation for Positional) are independently verified.

---

## 8. Unresolved Questions & Decisions Needed

All track-specific decisions below must be resolved and locked **before** the corresponding track sets `T_lock` and begins prospective evaluation:

1. **Primary Swing Horizon (Before Swing `T_lock`):** Which single Swing horizon (`5d` vs `10d` vs `20d`) will be pre-registered?
2. **External Anchor Mechanism (Before Any `T_lock`):** Which external append-only store will hold the daily pre-session hash anchor (signed Git tag pushed to GitHub vs. cloud WORM object-lock storage)?
3. **Current Statutory Cost Rates (Before Any `T_lock`):** Exact verified current Indian delivery & intraday statutory rates (stamp duty, DP sell charge, STT) and mid/small-cap bid/ask spread assumptions to configure in `CostConfig`.
4. **Future Intraday Track Decisions (Before Intraday `T_lock`):** Choice of bar interval (`5m` vs `15m`), exact entry/exit execution rules (next-bar open fill + latency), and maximum holding duration / MIS square-off cutoff (`15:15–15:20 IST`).
5. **Future Positional Track Decision (Before Positional `T_lock`):** Choice of primary Positional horizon (`30d` vs `60d` vs `90d`).
