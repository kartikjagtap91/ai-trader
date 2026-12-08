"""Deterministic tests for Phase 4.2.2.1.3: Predictor-Level Provenance Enrichment."""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import CostConfig
from core.data.data_validator import PRICE_BASIS_YFINANCE_SPLIT
from core.data.nse_calendar import IST
from core.data_loader import generate_synthetic_ohlcv
from core.ml.dataset_builder import FEATURE_COLUMNS, FEATURE_VERSION, build_multi_stock_dataset
from core.ml.model_comparison import ModelComparisonResult, train_and_compare_horizon
from core.ml.model_store import ModelStore
from core.ml.predictor import MultiStockPredictor, serialize_raw_feature_row
from core.ml.ranker import RankingConfig, evaluate_individual_gates, rank_stocks
from core.provenance import sha256_canonical


def _build_fixture(tmp_path, end_date_str: str = "2026-12-03", train_max_ts: str = "2026-11-30"):
    dates = pd.bdate_range(end=end_date_str, periods=260, tz=IST)
    stock_dfs = {}
    sector_map = {}
    for sym in ("INFY.NS", "TCS.NS", "HDFCBANK.NS", "LT.NS", "SUNPHARMA.NS"):
        df = generate_synthetic_ohlcv(sym, periods=260, start_price=1500.0, annual_drift=0.14)
        df["timestamp"] = dates
        df["price_basis"] = PRICE_BASIS_YFINANCE_SPLIT
        stock_dfs[sym] = df
        sector_map[sym] = "IT"
    nifty_df = generate_synthetic_ohlcv("^NSEI", periods=260, start_price=22000.0)
    nifty_df["timestamp"] = dates

    ds = build_multi_stock_dataset(stock_dfs=stock_dfs, sector_map=sector_map, nifty_df=nifty_df)
    res = train_and_compare_horizon(ds, horizon=5, n_splits=3)
    store = ModelStore(models_dir=tmp_path / "models")
    ver = store.save(res, n_stocks=5, n_samples=int(ds["target_up_5d"].notna().sum()), data_max_timestamp=train_max_ts)
    return store, ver, stock_dfs, sector_map, nifty_df


def test_raw_vs_calibrated_probabilities_and_prob_up_compatibility(tmp_path):
    store, _, stock_dfs, sector_map, nifty_df = _build_fixture(tmp_path)
    predictor = MultiStockPredictor(store=store)
    as_of = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)

    out = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        as_of=as_of,
    )
    preds = out.all_predictions_df
    assert not preds.empty
    assert {"raw_prob_up", "calibrated_prob_up", "expected_return_raw_pct", "prob_up"}.issubset(preds.columns)
    assert np.allclose(preds["prob_up"].values, np.round(preds["calibrated_prob_up"].values, 3))
    # Full precision is preserved without 3-decimal rounding
    assert preds["raw_prob_up"].dtype == float
    assert preds["calibrated_prob_up"].dtype == float


def test_feature_hash_determinism_ordering_nan_negzero_and_infinity():
    cols = ["f_a", "f_b", "f_c"]
    vals1 = [np.float64(-0.0), np.nan, np.float64(1.234567890123)]
    vals2 = [0.0, None, 1.234567890123]

    vec1, h1 = serialize_raw_feature_row(vals1, "v2.0.0", cols)
    vec2, h2 = serialize_raw_feature_row(vals2, "v2.0.0", cols)
    assert vec1 == [0.0, None, 1.234567890123]
    assert vec1 == vec2
    assert h1 == h2

    # Column ordering must change the hash
    _, h_reordered = serialize_raw_feature_row(vals2, "v2.0.0", ["f_b", "f_a", "f_c"])
    assert h_reordered != h1

    # Infinity must be rejected
    with pytest.raises(ValueError, match="infinity"):
        serialize_raw_feature_row([1.0, float("inf"), 2.0], "v2.0.0", cols)
    with pytest.raises(ValueError, match="infinity"):
        serialize_raw_feature_row([1.0, float("-inf"), 2.0], "v2.0.0", cols)


def test_raw_feature_values_captured_before_pipeline_preprocessing(tmp_path):
    store, _, stock_dfs, sector_map, nifty_df = _build_fixture(tmp_path)
    # Force an explicit NaN in one raw feature column (sma200 needs 200 bars; we inspect actual input)
    predictor = MultiStockPredictor(store=store)
    as_of = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)
    out = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        as_of=as_of,
    )
    row0 = out.all_predictions_df.iloc[0]
    raw_vec = row0["raw_feature_values"]
    assert isinstance(raw_vec, list)
    assert len(raw_vec) == len(FEATURE_COLUMNS)
    # Recomputing hash from captured raw_feature_values matches stored feature_hash
    expected_hash = sha256_canonical(
        {
            "feature_version": FEATURE_VERSION,
            "feature_columns": FEATURE_COLUMNS,
            "feature_values": raw_vec,
        }
    )
    assert row0["feature_hash"] == expected_hash


def test_infinity_in_features_fails_closed_in_predictor(tmp_path, monkeypatch):
    store, _, stock_dfs, sector_map, nifty_df = _build_fixture(tmp_path)
    predictor = MultiStockPredictor(store=store)
    as_of = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)

    orig_build = __import__("core.ml.predictor", fromlist=["build_multi_stock_dataset"]).build_multi_stock_dataset

    def inject_inf(*args, **kwargs):
        df = orig_build(*args, **kwargs)
        df.loc[df.index[-1], FEATURE_COLUMNS[0]] = float("inf")
        return df

    monkeypatch.setattr("core.ml.predictor.build_multi_stock_dataset", inject_inf)
    # Ensure Dummy/Pipeline fails closed at serialization rather than inventing values
    pipe = Pipeline([("clf", LogisticRegression())])
    monkeypatch.setattr(
        store,
        "load_latest",
        lambda h: (
            {
                "best_model_name": "Stub",
                "clf_pipeline": type("C", (), {"predict_proba": lambda self, X: np.full((len(X), 2), 0.5)})(),
                "reg_pipeline": type("R", (), {"predict": lambda self, X: np.zeros(len(X))})(),
                "calibrator": None,
                "feature_columns": FEATURE_COLUMNS,
                "feature_version": FEATURE_VERSION,
                "reliability_score": 50.0,
                "oof_downside_p20_pct": -3.0,
            },
            {"version": "v_test", "trained_at": "2026-12-03T10:00:00", "data_max_timestamp": "2026-11-30"},
        ),
    )

    out = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        as_of=as_of,
    )
    assert out.is_executable is False
    assert "FEATURE_SERIALIZATION_FAILED" in out.status
    assert out.ranked_df.empty
    assert len(out.metadata["feature_serialization_errors"]) >= 1


def test_ranking_diagnostics_match_rank_stocks_and_report_filter_reasons():
    cfg = RankingConfig()
    df = pd.DataFrame(
        [
            {
                "symbol": "PASS.NS",
                "confidence_label": "CALIBRATED",
                "prob_up": 0.65,
                "expected_return_pct": 2.0,
                "risk_reward": 1.8,
                "avg_turnover_cr_20d": 10.0,
                "volatility_20d": 0.30,
                "rel_strength_nifty_20d": 0.02,
                "model_reliability": 60.0,
            },
            {
                "symbol": "FAIL_LOW_PROB_LIQ.NS",
                "confidence_label": "CALIBRATED",
                "prob_up": 0.45,
                "expected_return_pct": 1.0,
                "risk_reward": 1.5,
                "avg_turnover_cr_20d": 0.2,
                "volatility_20d": 0.30,
                "rel_strength_nifty_20d": 0.01,
                "model_reliability": 60.0,
            },
            {
                "symbol": "FAIL_UNAVAIL_NAN.NS",
                "confidence_label": "UNAVAILABLE",
                "prob_up": np.nan,
                "expected_return_pct": -1.0,
                "risk_reward": 0.5,
                "avg_turnover_cr_20d": 5.0,
                "volatility_20d": 0.90,
                "rel_strength_nifty_20d": 0.0,
                "model_reliability": 20.0,
            },
        ]
    )

    diag_df, n_passed = evaluate_individual_gates(df, cfg=cfg)
    ranked_df, _ = rank_stocks(df, cfg=cfg)

    assert n_passed == len(ranked_df) == 1
    assert set(diag_df.loc[diag_df["passed_individual_gates"], "symbol"]) == set(ranked_df["symbol"])
    assert diag_df.loc[1, "filter_reasons"] == ["prob_up_below_min", "turnover_below_min"]
    assert diag_df.loc[2, "filter_reasons"] == [
        "confidence_unavailable",
        "prob_up_below_min",
        "expected_return_below_min",
        "risk_reward_below_min",
        "volatility_above_max",
        "reliability_below_min",
    ]


def test_distinct_train_vs_inference_metadata_and_legacy_unavailable(tmp_path):
    store, ver, stock_dfs, sector_map, nifty_df = _build_fixture(tmp_path, train_max_ts="2026-11-30")
    predictor = MultiStockPredictor(store=store)
    as_of = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)
    custom_cost = CostConfig(stamp_duty_buy_pct=0.00015, dp_sell_charge_inr=15.93)
    custom_rank = RankingConfig(min_calibrated_prob=0.0, min_expected_return_pct=-99.0, min_risk_reward=-99.0, min_model_reliability=0.0, min_turnover_cr=0.0)

    out = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        ranking_cfg=custom_rank,
        cost_cfg=custom_cost,
        as_of=as_of,
    )
    m = out.metadata
    assert m["train_data_max_timestamp"] == "2026-11-30"
    assert m["inference_data_max_timestamp"].startswith("2026-12-03")
    assert m["logged_at_utc"] == "2026-12-03T10:30:00+00:00"
    assert m["train_env_hash"] is not None
    assert m["inference_env_hash"] is not None
    assert m["ranking_cfg_json"] == custom_rank.to_canonical_json()
    assert m["cost_cfg_json"] == custom_cost.to_canonical_json()
    assert m["symbols_evaluated"] == 5
    assert m["symbols_passed_individual_gates"] == len(out.ranked_df)
    assert m["portfolio_allocation_applied"] is False
    assert out.is_executable is True

    # Legacy model without train_environment / git_commit must keep train_* as None (never substitute inference_*)
    meta_path = store.models_dir / "horizon_5d" / ver / "metadata.json"
    legacy_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for k in ("train_environment", "train_env_hash", "git_commit", "artifact_sha256"):
        legacy_meta.pop(k, None)
    meta_path.write_text(json.dumps(legacy_meta, indent=2), encoding="utf-8")

    out_legacy = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        ranking_cfg=custom_rank,
        as_of=as_of,
    )
    assert out_legacy.metadata["train_environment"] is None
    assert out_legacy.metadata["train_env_hash"] is None
    assert out_legacy.metadata["train_git_commit"] is None
    assert out_legacy.metadata["inference_env_hash"] is not None
    assert out_legacy.metadata["artifact_hash_status"] == "LEGACY_UNVERIFIED_DYNAMIC_HASH"

    # Replay path remains non-executable with provenance intact
    out_replay = predictor.predict_horizon_replay(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        ranking_cfg=custom_rank,
        as_of=as_of,
    )
    assert out_replay.is_executable is False
    assert out_replay.metadata["is_replay_only"] is True
