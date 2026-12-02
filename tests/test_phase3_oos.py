"""Phase 3 tests: strict 3-way OOS splits, non-overlapping portfolio sim, regimes & calibration bands."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.data_loader import generate_synthetic_ohlcv
from core.ml.dataset_builder import build_multi_stock_dataset
from core.ml.oos_validator import (
    compute_nifty_regimes,
    simulate_non_overlapping_portfolio,
    strict_three_way_splits,
    validate_horizon_oos,
    verify_calibration_bands,
)


def _mock_oos_data(periods: int = 320):
    stock_dfs = {
        "S1.NS": generate_synthetic_ohlcv("S1.NS", periods=periods, start_price=1000.0, annual_drift=0.16),
        "S2.NS": generate_synthetic_ohlcv("S2.NS", periods=periods, start_price=2000.0, annual_drift=0.12),
        "S3.NS": generate_synthetic_ohlcv("S3.NS", periods=periods, start_price=1500.0, annual_drift=0.14),
        "S4.NS": generate_synthetic_ohlcv("S4.NS", periods=periods, start_price=800.0, annual_drift=0.10),
        "S5.NS": generate_synthetic_ohlcv("S5.NS", periods=periods, start_price=1200.0, annual_drift=0.18),
    }
    sector_map = {s: "Tech" for s in stock_dfs}
    nifty_df = generate_synthetic_ohlcv("^NSEI", periods=periods, start_price=22000.0, annual_drift=0.12)
    return stock_dfs, sector_map, nifty_df


def test_strict_three_way_splits_no_overlap():
    stock_dfs, sector_map, nifty_df = _mock_oos_data(periods=320)
    ds = build_multi_stock_dataset(stock_dfs=stock_dfs, sector_map=sector_map, nifty_df=nifty_df)
    splits = strict_three_way_splits(ds["timestamp"], n_folds=2, horizon_days=10, embargo_days=2)
    assert len(splits) >= 1
    for tr_idx, cal_idx, te_idx in splits:
        assert ds.iloc[tr_idx]["timestamp"].max() < ds.iloc[cal_idx]["timestamp"].min()
        assert ds.iloc[cal_idx]["timestamp"].max() < ds.iloc[te_idx]["timestamp"].min()


def test_non_overlapping_portfolio_and_regimes():
    stock_dfs, sector_map, nifty_df = _mock_oos_data(periods=320)
    ds = build_multi_stock_dataset(stock_dfs=stock_dfs, sector_map=sector_map, nifty_df=nifty_df)
    rep = validate_horizon_oos(ds, horizon=10, nifty_df=nifty_df, n_folds=2)
    assert rep.horizon == 10
    assert rep.n_test_samples > 0
    assert rep.classification in {"PROMISING", "INCONCLUSIVE", "UNDERPERFORMING"}
    assert rep.top5_sim.rebalance_count > 0
    assert len(rep.calibration_bands) == 6
    assert len(rep.regime_breakdown) > 0

    reg_df = compute_nifty_regimes(nifty_df)
    assert not reg_df.empty
    assert set(reg_df["trend_regime"].unique()).issubset({"Bullish", "Bearish", "Sideways"})
    assert set(reg_df["vol_regime"].unique()).issubset({"High-Volatility", "Low-Volatility"})


def test_calibration_bands_flag_small_samples():
    y_true = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    probs = np.array([0.52, 0.53, 0.54, 0.62, 0.63, 0.72, 0.45, 0.58, 0.68, 0.49])
    bands = verify_calibration_bands(y_true, probs)
    assert all(b["sufficient_samples"] is False for b in bands)
