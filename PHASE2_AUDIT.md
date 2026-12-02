# AI Trader 2.0 — Phase 2 Audit (`PHASE2_AUDIT.md`)

**Branch:** `phase-2-multistock-ml` (branched from `phase-1-data-foundation`)  
**Date:** 2026-12-02

---

## 1. Current State (Post-Phase 1)

- **Data Layer (`core/data/`):** `MarketDataManager` coordinates `YFinanceProvider`, `ZerodhaProvider` (optional), and `NSEProvider` (optional local files), returning canonical `Asia/Kolkata` OHLCV DataFrames (`timestamp, open, high, low, close, volume, symbol, source`) backed by Parquet caching (`daily/` and `intraday/`).
- **Existing ML (`core/strategy.py`):** Per-stock single-horizon `RandomForestClassifier` (5d) and `RandomForestRegressor` (20d) trained inline on every `generate_signal()` call, without:
  - Cross-stock pooled training across NSE equities.
  - Multi-horizon targets (`1, 3, 5, 10, 15, 20, 30` trading days) net of transaction costs.
  - Purged/embargoed chronological walk-forward validation.
  - Probability calibration (`CalibratedClassifierCV` / isotonic / Platt scaling).
  - Model comparison across Logistic Regression, Random Forest, and optional XGBoost/LightGBM/CatBoost.
  - Saved versioned model artifacts (`joblib`) to avoid retraining on every Streamlit refresh.
- **Installed ML Environment:** `scikit-learn 1.6.1` and `joblib 1.4.2` are installed; `xgboost`, `lightgbm`, and `catboost` are not installed (must remain optional so the app has no hard dependency on them).

---

## 2. Phase 2 Architecture Plan (`core/ml/`)

```text
core/ml/
├── __init__.py
├── dataset_builder.py    # Multi-stock feature engineering + NIFTY 50 & sector relative strength + net-return targets (1,3,5,10,15,20,30d)
├── validation.py         # Purged & embargoed chronological walk-forward splitter + full evaluation metrics (Precision, Recall, F1, ROC-AUC, PR-AUC, Brier, Calibration, Precision@5/10, Sharpe, MaxDD, Buy&Hold/Momentum baselines)
├── model_comparison.py   # Model registry (LogisticRegression, RandomForest, optional XGBoost/LightGBM/CatBoost) + out-of-sample selection & probability calibration
├── model_store.py        # Versioned joblib model + metadata JSON persistence (data/models/)
├── ranker.py             # Multi-factor NSE stock ranking (calibrated prob, expected return, downside, liquidity, volatility, relative strength, model reliability) with NO TRADE support
└── predictor.py          # Inference pipeline loading saved artifacts (no retraining on Streamlit refresh)
```

---

## 3. Leakage & Bias Safeguards

1. **Chronological Walk-Forward with Purging & Embargo:** For horizon `H` trading days, training rows whose `[t, t + H]` target window overlaps with the validation start `t_val` are strictly purged (`t + H < t_val`), plus an embargo gap.
2. **Fit-on-Train-Only Preprocessing:** `StandardScaler` / `SimpleImputer` pipelines are fitted exclusively inside each training fold.
3. **Zero Future Fundamentals:** Phase 2 features use only point-in-time historical price/volume/index/sector data.
4. **Survivorship Bias Limitation:** Documented explicitly — current NSE constituent lists (`DEFAULT_UNIVERSE` / `EQUITY_L.csv`) reflect surviving listed companies and do not include historical delisted constituents.
5. **No Intraday Pretense:** Daily models cover `1, 3, 5, 10, 15, 20, 30` trading days; intraday (`15m`) remains strictly separated.
