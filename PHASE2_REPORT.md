# AI Trader 2.0 — Phase 2 Report (`PHASE2_REPORT.md`)

**Branch:** `phase-2-multistock-ml`  
**Date:** 2026-12-02  
**Status:** Phase 2 Complete (Stopped before Phase 3)

---

## 1. Summary of Phase 2 Implementation
Built a multi-stock, multi-horizon ML engine (`core/ml/`) on top of Phase 1's `MarketDataManager` without breaking any existing features:

- **`core/ml/dataset_builder.py`:** Pooled multi-stock dataset with 29 strictly past-only technical, volume, volatility, NIFTY 50 relative strength, and sector-relative strength features (`FEATURE_VERSION = "v2.0.0"`), plus net-return targets (`T+1 Open` entry to `T+H Close` exit minus `0.32%` round-trip Indian transaction costs & slippage) for horizons `[1, 3, 5, 10, 15, 20, 30]` trading days.
- **`core/ml/validation.py`:** Chronological expanding-window `purged_walk_forward_splits` (purging overlapping `[t, t + H]` label windows + 2-day embargo) and `evaluate_predictions` computing Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, calibration ECE, Precision@5, Precision@10, average selected net return, Sharpe ratio, max drawdown, win rate, turnover, Buy & Hold baseline, and 20d Momentum baseline.
- **`core/ml/model_comparison.py`:** Evaluates `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, and optional `XGBoost` / `LightGBM` / `CatBoost` (detected dynamically without requiring them). Fits `SimpleImputer` + `StandardScaler` strictly inside each training fold, calibrates probabilities out-of-sample using `IsotonicRegression`, and selects the best model per horizon by out-of-sample reliability.
- **`core/ml/model_store.py`:** Saves versioned `joblib` model artifacts and `metadata.json` under `data/models/horizon_{H}d/` with `latest.json` pointers.
- **`core/ml/ranker.py`:** Multi-factor stock ranking across calibrated probability, expected net return, downside risk, risk/reward, liquidity (`avg_turnover_cr_20d`), volatility, NIFTY relative strength, and model reliability — returning `NO TRADE` when no stock qualifies.
- **`core/ml/predictor.py`:** `MultiStockPredictor` loads saved artifacts without retraining on Streamlit refresh and labels predictions as `CALIBRATED`, `LOW_CONFIDENCE`, or `UNAVAILABLE`.
- **`app.py`:** Added the **🧠 ML Predictions & Ranking** tab (preserving all 5 existing tabs).

---

## 2. Files Created & Modified
- **Created:** `PHASE2_AUDIT.md`, `PHASE2_REPORT.md`, `core/ml/__init__.py`, `core/ml/dataset_builder.py`, `core/ml/validation.py`, `core/ml/model_comparison.py`, `core/ml/model_store.py`, `core/ml/ranker.py`, `core/ml/predictor.py`, `tests/test_phase2_ml.py`
- **Modified:** `app.py`, `.gitignore` (added `data/parquet_cache/`, `data/models/`)

---

## 3. Test Results
Command: `python -m pytest -v`  
Result: **21 passed in 50.02s**
- `tests/test_core.py`: 8 passed
- `tests/test_phase1_data_and_backtest.py`: 8 passed
- `tests/test_phase2_ml.py`: 5 passed (`test_multi_stock_dataset_features_and_targets`, `test_feature_leakage_prevention`, `test_purged_walk_forward_chronological_splits`, `test_model_training_calibration_save_load_and_prediction`, `test_ranker_no_trade_and_missing_data`)

Command: `python -m py_compile app.py` — exited with code `0`.

---

## 4. Known Limitations & Issues
1. **Optional Gradient Boosters Not Installed:** `xgboost`, `lightgbm`, and `catboost` are not installed in the current environment (`sklearn 1.6.1` + `joblib 1.4.2` are used; optional adapters activate automatically if those packages are installed later).
2. **Survivorship Bias:** Universe lists (`DEFAULT_UNIVERSE` / `EQUITY_L.csv`) reflect currently listed NSE equities and do not include historical delisted stocks.
3. **Synthetic Test Data:** Unit tests verify pipeline correctness, calibration, and leakage prevention on deterministic synthetic series; real predictive edge must be evaluated per horizon on live NSE historical data inside the dashboard's **Out-of-Sample Model Comparison** table.
4. **200-Day SMA NaNs on Short Windows:** When training on shorter windows (<200 bars), `close_to_sma200` may have missing values (handled by `SimpleImputer(strategy="median")` inside each training fold).

---

## 5. Instructions to Run
```powershell
cd "C:\Users\Kartik jagtap\.gemini\antigravity\scratch\ai-trader"
python -m pytest -v
streamlit run app.py
```
Open the **🧠 ML Predictions & Ranking** tab to train/compare models for any horizon (`1, 3, 5, 10, 15, 20, 30` days) and view calibrated stock rankings.
