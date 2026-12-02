# AI Trader 2.0 — Phase 3 Audit (`PHASE3_AUDIT.md`)

**Branch:** `phase-3-out-of-sample-validation`  
**Date:** 2026-12-02

---

## 1. Pre-Phase 3 Inspection (`phase-2-multistock-ml`)

- **Phase 2 Capabilities:** `core/ml/` provides `dataset_builder.py`, `validation.py`, `model_comparison.py`, `model_store.py`, `ranker.py`, and `predictor.py`, plus the **🧠 ML Predictions & Ranking** tab in `app.py`.
- **Gaps Identified for Rigorous Phase 3 OOS Validation:**
  1. **Model Selection & Calibration Separation:** `train_and_compare_horizon` in Phase 2 used out-of-fold validation predictions both to rank models and to fit the final `IsotonicRegression` calibrator. For strict Phase 3 validation, the final test window must be **100% unseen** during both model selection and probability calibration (`Train` -> `Purge` -> `Calibrate/Select` -> `Purge` -> `Unseen Test`).
  2. **Non-Overlapping Portfolio Simulation:** `evaluate_predictions` in Phase 2 computed daily cross-sectional Precision@5/10, whereas a realistic Top-5 / Top-10 simulation for horizon `H` must step every `H` trading days (non-overlapping capital) with explicit transaction costs, slippage, turnover, and identical-date Buy & Hold / Momentum / No-Trade benchmarks.
  3. **Market Regime Attribution:** Need strictly backward-looking NIFTY 50 (`^NSEI`) regime labels (`Bullish`, `Bearish`, `Sideways`, `High-Volatility`, `Low-Volatility`) computed using only information available up to timestamp `t`.
  4. **Calibration Band Table:** Need explicit probability band verification (`<50%`, `50–55%`, `55–60%`, `60–65%`, `65–70%`, `70%+`) with sample counts and insufficient-sample flagging.
  5. **Real NSE 5-Year Empirical Run:** Need to run `MarketDataManager` (without synthetic fallback) across the liquid NSE universe for `period="5y"` and report actual out-of-sample results honestly.

---

## 2. Phase 3 Implementation Plan

1. Create `core/ml/oos_validator.py` implementing:
   - Real-data-only NSE universe loader (logging downloaded vs. rejected symbols, missing data, freshness, and actual provider).
   - 3-way purged chronological walk-forward validation (`Train` -> `Calibrate & Select` -> `Unseen Test`).
   - Model comparison (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, plus optional `XGBoost`/`LightGBM`/`CatBoost`) vs. Buy & Hold, 20d Momentum, and No-Trade baselines.
   - Non-overlapping Top-5 and Top-10 equal-weight portfolio simulation.
   - Backward-looking NIFTY 50 market regime analysis.
   - Calibration band verification & honest horizon classification (`PROMISING` / `INCONCLUSIVE` / `UNDERPERFORMING`).
2. Add Phase 3 automated tests in `tests/test_phase3_oos.py`.
3. Execute the real 5-year NSE validation and document all tables and findings in `PHASE3_REPORT.md`.
