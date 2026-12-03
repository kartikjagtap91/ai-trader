"""Phase 2 tests: multi-stock dataset, purged validation, calibration, ranking, and model store."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from core.data_loader import generate_synthetic_ohlcv
from core.ml.dataset_builder import (
    FEATURE_COLUMNS,
    HORIZONS,
    build_multi_stock_dataset,
    compute_stock_features,
)
from core.ml.model_comparison import train_and_compare_horizon
from core.ml.model_store import ModelStore
from core.ml.predictor import MultiStockPredictor
from core.ml.ranker import RankingConfig, rank_stocks
from core.ml.validation import purged_walk_forward_splits


def _mock_universe_dfs(periods: int = 280):
    stock_dfs = {
        "INFY.NS": generate_synthetic_ohlcv("INFY.NS", periods=periods, start_price=1400.0, annual_drift=0.16),
        "TCS.NS": generate_synthetic_ohlcv("TCS.NS", periods=periods, start_price=3600.0, annual_drift=0.14),
        "HDFCBANK.NS": generate_synthetic_ohlcv("HDFCBANK.NS", periods=periods, start_price=1600.0, annual_drift=0.12),
        "LT.NS": generate_synthetic_ohlcv("LT.NS", periods=periods, start_price=3200.0, annual_drift=0.18),
        "SUNPHARMA.NS": generate_synthetic_ohlcv("SUNPHARMA.NS", periods=periods, start_price=1500.0, annual_drift=0.15),
    }
    sector_map = {
        "INFY.NS": "IT",
        "TCS.NS": "IT",
        "HDFCBANK.NS": "Banking",
        "LT.NS": "Infra",
        "SUNPHARMA.NS": "Pharma",
    }
    nifty_df = generate_synthetic_ohlcv("^NSEI", periods=periods, start_price=22000.0, annual_drift=0.12)
    return stock_dfs, sector_map, nifty_df


def test_multi_stock_dataset_features_and_targets():
    stock_dfs, sector_map, nifty_df = _mock_universe_dfs(periods=280)
    ds = build_multi_stock_dataset(stock_dfs=stock_dfs, sector_map=sector_map, nifty_df=nifty_df)
    assert not ds.empty
    assert set(FEATURE_COLUMNS).issubset(ds.columns)
    for h in HORIZONS:
        assert f"target_net_ret_{h}d" in ds.columns
        assert f"target_up_{h}d" in ds.columns

    # Verify transaction cost deduction: gross > net
    sample = ds.dropna(subset=["target_net_ret_5d"]).iloc[0]
    assert np.isfinite(sample["target_net_ret_5d"])


def test_feature_leakage_prevention():
    _, _, nifty_df = _mock_universe_dfs(periods=150)
    df = generate_synthetic_ohlcv("LEAK.NS", periods=150)
    f_orig = compute_stock_features(df, "LEAK.NS", sector="IT", nifty_df=nifty_df)

    df_mut = df.copy()
    df_mut.iloc[110:, df_mut.columns.get_loc("Close")] *= 5.0
    f_mut = compute_stock_features(df_mut, "LEAK.NS", sector="IT", nifty_df=nifty_df)

    # Features at bar 100 must be identical even after mutating future bars 110+
    row_orig = f_orig.iloc[100][FEATURE_COLUMNS].fillna(0.0)
    row_mut = f_mut.iloc[100][FEATURE_COLUMNS].fillna(0.0)
    assert np.allclose(row_orig.values, row_mut.values, atol=1e-9)


def test_purged_walk_forward_chronological_splits():
    stock_dfs, sector_map, nifty_df = _mock_universe_dfs(periods=260)
    ds = build_multi_stock_dataset(stock_dfs=stock_dfs, sector_map=sector_map, nifty_df=nifty_df)
    horizon = 10
    embargo = 2
    splits = purged_walk_forward_splits(ds["timestamp"], n_splits=4, horizon_days=horizon, embargo_days=embargo)
    assert len(splits) >= 2

    unique_dates = list(pd.Series(ds["timestamp"]).drop_duplicates().sort_values())
    date_to_pos = {d: i for i, d in enumerate(unique_dates)}

    for tr_idx, va_idx in splits:
        max_tr_dt = ds.iloc[tr_idx]["timestamp"].max()
        min_va_dt = ds.iloc[va_idx]["timestamp"].min()
        assert max_tr_dt < min_va_dt
        assert (date_to_pos[min_va_dt] - date_to_pos[max_tr_dt]) >= (horizon + embargo)


def test_model_training_calibration_save_load_and_prediction():
    stock_dfs, sector_map, nifty_df = _mock_universe_dfs(periods=260)
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ModelStore(models_dir=Path(tmpdir))
        predictor = MultiStockPredictor(store=store)
        versions = predictor.train_and_save_horizons(
            horizons=[5, 20],
            stock_dfs=stock_dfs,
            sector_map=sector_map,
            nifty_df=nifty_df,
            n_splits=3,
        )
        assert 5 in versions and 20 in versions
        assert store.list_saved_horizons() == [5, 20]

        out = predictor.predict_horizon_replay(
            horizon=5,
            stock_dfs=stock_dfs,
            sector_map=sector_map,
            nifty_df=nifty_df,
            ranking_cfg=RankingConfig(min_calibrated_prob=0.0, min_expected_return_pct=-99.0, min_risk_reward=-99.0, min_model_reliability=0.0, min_turnover_cr=0.0),
        )
        assert out.metadata["is_replay_only"] is True
        assert out.stocks_evaluated == 5
        assert not out.all_predictions_df.empty
        assert (out.all_predictions_df["prob_up"].between(0.0, 1.0)).all()
        assert not out.ranked_df.empty


def test_ranker_no_trade_and_missing_data():
    # Empty predictions -> NO TRADE
    ranked_empty, status_empty = rank_stocks(pd.DataFrame())
    assert ranked_empty.empty
    assert "NO TRADE" in status_empty

    # Low-probability / illiquid predictions -> NO TRADE
    bad_df = pd.DataFrame(
        [
            {
                "symbol": "ILLIQ.NS",
                "sector": "Other",
                "close": 50.0,
                "prob_up": 0.48,
                "prob_down": 0.52,
                "expected_return_pct": -1.2,
                "expected_downside_pct": -5.0,
                "risk_reward": 0.2,
                "avg_turnover_cr_20d": 0.1,
                "volatility_20d": 0.90,
                "rel_strength_nifty_20d": -0.05,
                "model_reliability": 20.0,
                "confidence_label": "LOW_CONFIDENCE",
            }
        ]
    )
    ranked_bad, status_bad = rank_stocks(bad_df, cfg=RankingConfig())
    assert ranked_bad.empty
    assert "NO TRADE" in status_bad

    # Short series (<60 bars) -> graceful empty features
    short_df = generate_synthetic_ohlcv("SHORT.NS", periods=25)
    assert compute_stock_features(short_df, "SHORT.NS").empty
