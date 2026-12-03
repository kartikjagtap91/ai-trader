# AI Trader — Foundation Strength Audit

**Repository:** `https://github.com/kartikjagtap91/ai-trader`  
**Branch Audited:** `phase-4-1-1-3-dividend-accounting`  
**Commit Audited:** `f968f0f`  
**Audit Mode:** Independent inspection only (zero source, test, dataset, cache, or prior report modifications)  
**Date:** 2026-12-03

---

## 1. Executive Summary

AI Trader has built a **methodologically disciplined, leakage-conscious equity research and paper-trading skeleton**, but it is **not yet ready for live deployment or F&O trading**, and **only conditionally ready for supervised equity paper trading (non-ML or shadow-ML monitoring)**.

### Direct Answers to the 8 Audit Questions

1. **Is the foundation technically trustworthy?**
   - **Conditionally Yes for engineering & leakage guards; No for historical alpha claims.** Chronological feature computation, `T+1 Open -> T+H Close` calendar alignment, fold-boundary non-clipping, persistent `price_basis` provenance, and corporate-action jump quarantine are well-engineered and backed by `70` deterministic tests across 13 test files. However, historical ML results from Phase 3–3.4 were run on a survivorship-biased `55–58` stock current universe, with an inferred (non-authoritative) calendar, without dividend cashflows, and without a separate locked final holdout untouched across Phase 3.1–3.4 iterations.
2. **Which parts are genuinely complete?**
   - OHLCV schema standardization & Parquet cache TTL/span validation (`data_validator.py`, `data_cache.py`, `market_data_manager.py`).
   - Persistent `price_basis` provenance and double-adjustment prevention (`corporate_actions.py`, `yfinance_provider.py`).
   - Exchange-calendar target alignment (`dataset_builder.py`) and non-overlapping fold-boundary portfolio simulation (`oos_validator.py`).
   - Unexplained overnight jump quarantine in ML targets (`corporate_actions.py`, `dataset_builder.py`).
   - Hard deterministic `RiskManager` limits (`risk_manager.py`) and SQLite-backed `PaperBroker` (`paper_broker.py`).
3. **Which previous completion claims are overstated?**
   - **Phase 4.1 Historical Universe ("historical constituents & delisted stocks"):** `nse_symbol_master.parquet` contains `2,648` rows, of which `2,640` (`99.7%`) are `CURRENT_LISTED` (`ACTIVE`) and only `8` (`0.3%`) are `HISTORICAL_VERIFIED`; in `data_coverage_report.parquet`, only **`1`** historical symbol was `ACCEPTED` and `7` of `8` were `REJECTED`. Survivorship bias is **not** solved.
   - **Phase 4.1 NSE Trading Calendar:** `nse_trading_calendar.parquet` (`1,236` days) is price-inferred (`^NSEI` + equities) and explicitly non-authoritative (`is_authoritative=False`).
   - **F&O Engine (`core/fno_engine.py`):** Despite option-chain and Greeks UI/helpers, it uses synthetic Black-Scholes pricing from 20d realized volatility (`rv * 1.15`), hardcoded Thursday expiry (`expiry_weekday=3`), and **zero** historical option-chain, liquidity, or bid/ask data.
4. **What is the biggest remaining source of misleading predictions?**
   - **Survivorship bias + repeated reuse of the Phase 3 test window** (`strict_three_way_splits` uses all dates up to `n_dates`, with no locked untouched holdout), combined with **unverified corporate restructuring/demergers** on Yahoo Finance (8 unexplained jumps `>20%`, though now quarantined from ML targets) and **lack of point-in-time historical fundamentals** in the ML feature set.
5. **Is the system ready for paper trading?**
   - **Conditional GO for software/shadow paper trading only (rule-based or logging mode); NO-GO for trusting ML alpha in paper trading** until Phase 4.1's broader dataset is re-validated out-of-sample with a locked holdout and pre-Phase-4.1.1.1 legacy Parquet caches are refreshed.
6. **Is F&O ready?**
   - **NO-GO (NOT IMPLEMENTED for real/historical F&O).**
7. **What should be done next, in exact order?**
   1. Refresh `data/raw_parquet/` and `data/parquet_cache/` so all stored files carry Task 1 `price_basis` provenance (replacing legacy `"unknown"`).
   2. Acquire an authoritative NSE historical holiday/session master and historical index/constituent membership records to mitigate survivorship bias.
   3. Reserve a strictly **locked final holdout** (e.g., last 12–18 months) untouched during feature/model iteration, and run Phase 4.2 OOS validation on the `152+` stock dataset with jump quarantine enabled.
   4. Add live/paper monitoring, structured logging, and pre-trade `price_basis` / staleness assertions in `PaperBroker` / `app.py`.
8. **What should NOT be built yet?**
   - Do **not** connect live real-money Zerodha execution (`KiteConfig.mode="LIVE"`).
   - Do **not** build F&O live trading or historical F&O backtesting without real historical NSE option-chain data.
   - Do **not** tune hyperparameters, add new technical indicators, or optimize against Phase 3 test folds.

---

## 2. Scope & Inspected Files

- **Git & Reports:** `git branch -a`, `git status`, `git log -10 --oneline`, `PHASE3_REPORT.md`, `PHASE3_4_REPORT.md`, `PHASE4_1_1_*_REPORT.md`, `PHASE4_1_1_1_*_REPORT.md`, `PHASE4_1_1_2_*_REPORT.md`, `PHASE4_1_1_3_*_REPORT.md`.
- **Data Foundation:** `core/data/market_data_manager.py`, `core/data/yfinance_provider.py`, `core/data/data_validator.py`, `core/data/data_cache.py`, `core/data/historical_pipeline.py`, `core/data/nse_universe_master.py`, `core/data/nse_calendar.py`, `core/data/corporate_actions.py`, plus `data/universe/*.parquet`.
- **ML & Validation:** `core/ml/dataset_builder.py`, `core/ml/oos_validator.py`, `core/ml/ranker.py`.
- **Execution, Risk & F&O:** `core/backtester.py`, `core/risk_manager.py`, `core/paper_broker.py`, `core/zerodha_adapter.py`, `core/fno_engine.py`, `requirements.txt`.
- **Tests:** `python -m pytest --collect-only -q` (`70 tests collected` across 13 files).

---

## 3. Detailed Audit Findings

### A. Data Foundation & Universe Integrity
- **Universe Survivorship Bias (`core/data/nse_universe_master.py`, `data/universe/nse_symbol_master.parquet`):** Only `8` of `2,648` master symbols are `HISTORICAL_VERIFIED` (`5` `MERGED_OR_RENAMED`, `1` `DELISTED`, `1` `SUSPENDED`, `1` `INACTIVE`), and only `1` of those `8` passed download/quality checks in `data_coverage_report.parquet` (`152` `ACCEPTED` total: `151` `CURRENT_LISTED`, `1` `HISTORICAL_VERIFIED`).
- **Inferred Calendar (`core/data/nse_calendar.py`):** `nse_trading_calendar.parquet` (`1,236` days, `2021-12-02` to `2026-12-02`) is inferred from `^NSEI` and equity bars (`is_authoritative=False`).
- **Provenance & Double-Adjustment Safety (`core/data/data_validator.py`, `core/data/corporate_actions.py`):** Task 1 (`8748f47`) fixed the `df.attrs` Parquet-loss bug by persisting a `price_basis` column and `.meta.json` field, refusing adjustments on `yfinance_split_adjusted`, `yfinance_auto_adjusted`, and `unknown` data. **Gap:** Existing Phase 4.1 Parquet files on disk predate `8748f47` and therefore still resolve to `price_basis="unknown"` until refreshed.
- **Provider & Cache (`core/data/market_data_manager.py`, `core/data/data_cache.py`):** `PERIOD_MIN_SPAN_DAYS` prevents short `6mo` caches from satisfying `5y` requests, and `allow_stale_cache=False` prevents silent stale reads. Secondary cross-check (`cross_check_secondary`) warns on discrepancies without averaging prices.
- **Corporate Actions & Dividends (`core/data/corporate_actions.py`):** `8` unexplained jumps `>20%` across `7` symbols are now quarantined in `dataset_builder.py` (`569` unique excluded target windows across `1d..30d`). Dividend entitlement uses `entry_date < ex_date <= exit_date` and refuses `None`/unverified dividend feeds (`NaN`), but local `raw_parquet` does not yet store `.actions` dividend tables.

### B. ML Pipeline & Validation Integrity
- **Feature Leakage (`core/ml/dataset_builder.py`):** Technical indicators, rolling stats, NIFTY relative strength (`merge_asof(..., direction="backward")`), and same-day `sector_rel_strength_20d` (`groupby(["timestamp", "sector"])`) are strictly causal.
- **Target Alignment & Quarantine (`core/ml/dataset_builder.py`, `core/ml/oos_validator.py`):** Targets use exact `exchange_dates` lookup (`T+1 Open -> T+H Close`) with `NaN` on missing dates and `NaN` on quarantined jump windows (`entry_date < event_date <= exit_date`). `simulate_non_overlapping_portfolio()` enforces non-overlapping dates, rejects incomplete fold-tail trades, and matches NIFTY `T+1 Open -> T+H Close`.
- **Locked Holdout Gap (`core/ml/oos_validator.py:230-264`):** `strict_three_way_splits()` evaluates up to `n_dates` with no separate untouched final holdout reserved across Phase 3.1–3.4 iterations (including the 20d A–E ablation in `PHASE3_2_REPORT.md`).
- **Calibration & Ranking (`core/ml/oos_validator.py`, `core/ml/ranker.py`):** `IsotonicRegression` and `LogisticRegression` Platt scaling are fitted strictly on the Calibration window. `rank_stocks()` enforces multi-factor gates and returns `NO TRADE` when no stock qualifies.

### C. Backtesting, Risk & Execution
- **Bar-by-Bar Backtester (`core/backtester.py`):** Enforces `next_open` execution, realistic Indian delivery costs (`calculate_indian_txn_cost`), and slippage. **Minor accounting/intrabar gaps:** (1) `highest_since_entry = max(highest_since_entry, high_px)` (line 175) updates *before* checking `low_px <= effective_sl` (line 184), creating optimistic intrabar trailing-stop ambiguity on bars that hit both a high and a stop; (2) trade `PnL (INR)` (lines 154, 198) subtracts only sell `txn_cost` while buy `txn_cost` was deducted from `cash` at entry (line 138).
- **Risk Management (`core/risk_manager.py`):** Enforces `daily_max_drawdown_pct` kill-switch, `max_open_positions`, `max_risk_per_trade_pct`, `max_position_pct`, and cash buffer outside the ML layer.
- **Paper & Live Adapters (`core/paper_broker.py`, `core/zerodha_adapter.py`):** `PaperBroker` isolates sleeve reserves in SQLite; `ZerodhaKiteAdapter` defaults to `mode="PAPER"` and reads `KITE_API_KEY` / `KITE_ACCESS_TOKEN` from environment variables (never hardcoded).

### D. Software Engineering & Dependencies
- **Architecture:** Clean separation (`core/data`, `core/ml`, `core/backtester.py`, `core/risk_manager.py`, `core/paper_broker.py`), though `core/data/corporate_actions.py` dividend/total-return utilities are optional/unwired in `oos_validator.py`.
- **Dependencies (`requirements.txt`):** Uses lower-bound pins (`>=`) rather than exact lockfile pins; `xgboost`, `lightgbm`, and `catboost` are absent from `requirements.txt` and runtime.

### E. F&O Readiness (`core/fno_engine.py`)
- **NOT PRODUCTION-READY.** Uses synthetic Black-Scholes (`black_scholes_greeks`) with `iv_annual = rv * 1.15` (`estimate_index_iv`), hardcoded `expiry_weekday = 3` (Thursday, ignoring NSE holiday shifts and weekday changes), synthetic smile (`1 + 0.04 * abs(k)`), and zero historical option-chain, OI, liquidity, bid/ask spread, or expiry-settlement records.

---

## 4. Foundation Scorecard

| # | Area | Status | Evidence (Files / Tests) | Critical Gaps | Consequence if Unresolved |
|---:|---|---|---|---|---|
| 1 | **Data foundation** | **PARTIAL** | `market_data_manager.py`, `data_cache.py`, `data_validator.py`, `test_phase1_*`, `test_phase4_1_*` | Legacy Phase 4.1 Parquet files lack `price_basis`; calendar is price-inferred | Legacy cache marked `unknown`; rare exchange holidays could be misclassified |
| 2 | **Historical universe integrity** | **WEAK** | `nse_symbol_master.parquet` (`2,640` active vs `8` historical; `1` historical accepted) | Severe survivorship bias; no historical index constituent snapshots | Backtests overstate survival & mid/small-cap historical returns |
| 3 | **Corporate-action correctness** | **PARTIAL** | `corporate_actions.py`, `test_phase4_1_1_*`, `test_phase4_1_1_1_*`, `test_phase4_1_1_3_*` | Yahoo `.actions` dividends not persisted in `raw_parquet`; `8` jumps unverified | Price-return only by default; total-return unavailable until `.actions` cached |
| 4 | **ML dataset correctness** | **STRONG** | `dataset_builder.py`, `test_phase2_ml.py`, `test_phase3_4_*`, `test_phase4_1_1_2_*` | Quarantines `>20%` unexplained jumps (`569` obs); `T+1 Open -> T+H Close` exact | Extreme genuine `>20%` market gaps conservatively dropped |
| 5 | **ML validation integrity** | **PARTIAL** | `oos_validator.py`, `test_phase3_*` | No untouched locked final holdout across Phase 3.1–3.4 iterations | Risk of subtle research overfitting to the 2021–2026 test folds |
| 6 | **Backtesting realism** | **PARTIAL** | `core/backtester.py`, `oos_validator.py`, `test_phase1_*`, `test_phase3_*` | Intrabar `high_px` updates trailing SL before `low_px` check; buy cost omitted from `PnL` field | Slightly optimistic trailing-stop backtest stats; trade-level PnL display slightly high |
| 7 | **Risk management** | **STRONG** | `core/risk_manager.py`, `test_core.py` | Deterministic caps & drawdown kill-switch outside AI | Requires live feed freshness guard before automated execution |
| 8 | **F&O readiness** | **NOT IMPLEMENTED** | `core/fno_engine.py` | Synthetic BS + `rv*1.15`, hardcoded Thursday expiry, no real option chain/bid-ask | Real F&O execution would misprice premiums, expiries, and slippage |
| 9 | **Software engineering quality** | **PARTIAL** | `requirements.txt`, `core/`, `70` tests in `tests/` | Unpinned `>=` dependencies; minimal structured logging/monitoring | Environment drift across machines; harder production debugging |
| 10 | **Production readiness** | **WEAK** | `zerodha_adapter.py`, `paper_broker.py`, `app.py` | No live order reconciliation, no alerting, no locked-holdout ML sign-off | High operational risk if switched to `LIVE` |

---

## 5. Prioritized Roadmap (P0–P3)

- **P0 (Must fix before trusting any predictions):**
  1. Reserve a strictly **locked final holdout** untouched during model/feature research (`oos_validator.py`).
  2. Address **survivorship bias** with point-in-time historical NSE constituent records and delisted price series (`nse_universe_master.py`).
  3. Refresh pre-Task-1 `data/raw_parquet/` and `data/parquet_cache/` files so every file has explicit `price_basis` provenance.
- **P1 (Must fix before paper trading):**
  1. Cache Yahoo `.actions` (`Dividends`, `Stock Splits`) alongside `raw_parquet` so dividend-aware accounting and jump verification are reproducible offline.
  2. Fix `core/backtester.py` intrabar trailing-SL ordering (`high_px` after SL check) and include entry `txn_cost` in per-trade `PnL (INR)`.
  3. Add structured logging and explicit `has_executable_ohlc` / freshness assertions in `PaperBroker` / `app.py`.
- **P2 (Needed before live deployment):**
  1. Integrate an authoritative NSE holiday/session master into `nse_calendar.py`.
  2. Build live broker order reconciliation, position sync, and alerting in `zerodha_adapter.py`.
  3. Lock exact package versions (`requirements.lock`) and add end-to-end integration monitoring.
- **P3 (Future improvement):**
  1. Real historical NSE option-chain ingestion, holiday-adjusted expiry calendars, and bid/ask modeling before any F&O backtesting or trading.

---

## 6. Final Go / No-Go Decision

- **Equity Paper Trading (UI / Rule-Based / Shadow Logging):** **CONDITIONAL GO** (safe in `PaperBroker` SQLite mode, provided ML signals are treated as experimental only).
- **Equity Paper Trading (Trusting ML Alpha) & Live Equity Trading:** **NO-GO** until P0 items (locked holdout, survivorship-biased universe mitigation, provenance refresh) and P1 items are resolved.
- **F&O Paper/Live Trading:** **NO-GO** (real option-chain data and contract/expiry infrastructure are not implemented).
