"""Phase 3.2 tests: NIFTY aligned/continuous benchmarks, missing NIFTY dates & Platt slope ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.data.data_validator import IST
from core.data_loader import generate_synthetic_ohlcv
from core.ml.dataset_builder import build_multi_stock_dataset
from core.ml.oos_validator import (
    PortfolioLedgerRow,
    compute_nifty_aligned_benchmarks,
    validate_horizon_oos,
)


def test_nifty_aligned_and_continuous_benchmarks_across_folds_and_missing_dates():
    dates = pd.date_range("2026-01-01", periods=8, freq="B", tz=IST)
    # Deliberately drop date index 3 from NIFTY to test missing-date reporting
    nifty_dates = [dates[0], dates[1], dates[2], dates[4], dates[5], dates[6], dates[7]]
    nifty_df = pd.DataFrame(
        {
            "timestamp": nifty_dates,
            "open": [100.0, 102.0, 104.0, 108.0, 110.0, 112.0, 114.0],
            "high": [101.0, 103.0, 105.0, 109.0, 111.0, 113.0, 115.0],
            "low": [99.0, 101.0, 103.0, 107.0, 109.0, 111.0, 113.0],
            "close": [100.0, 103.0, 106.0, 109.0, 112.0, 115.0, 120.0],
            "volume": [1000] * 7,
            "symbol": ["^NSEI"] * 7,
            "source": ["mock"] * 7,
        }
    )

    # Fold 0: signal_date = dates[0] (T+1 Open = dates[1] open = 102.0), exit_date = dates[2] (close = 106.0)
    # Fold 1: signal_date = dates[4] (T+1 Open = dates[5] open = 110.0), exit_date = dates[6] (close = 115.0)
    # Also include a missing signal_date = dates[3]
    ledger = [
        PortfolioLedgerRow(0, dates[0].strftime("%Y-%m-%d"), dates[1].strftime("%Y-%m-%d"), dates[2].strftime("%Y-%m-%d"), ["A"], [1.0], 2.0, 10.0, 1.9, 100.0, 101.9),
        PortfolioLedgerRow(1, dates[3].strftime("%Y-%m-%d"), dates[4].strftime("%Y-%m-%d"), dates[5].strftime("%Y-%m-%d"), ["A"], [1.0], 1.0, 10.0, 0.9, 101.9, 102.8),
        PortfolioLedgerRow(1, dates[4].strftime("%Y-%m-%d"), dates[5].strftime("%Y-%m-%d"), dates[6].strftime("%Y-%m-%d"), ["A"], [1.0], 3.0, 10.0, 2.9, 102.8, 105.7),
    ]
    test_df = pd.DataFrame({"timestamp": [dates[0], dates[7]], "fold_id": [0, 1]})

    res = compute_nifty_aligned_benchmarks(ledger, test_df, nifty_df, horizon=2)
    expected_aligned = ((106.0 / 102.0) * (115.0 / 110.0) - 1.0) * 100.0
    expected_cont = ((120.0 / 100.0) - 1.0) * 100.0

    assert res.periods_matched == 2
    assert dates[3].strftime("%Y-%m-%d") in res.missing_dates
    assert abs(res.rebal_aligned_return_pct - expected_aligned) < 0.05
    assert abs(res.continuous_buy_hold_pct - expected_cont) < 0.05


def test_platt_slope_audit_and_decoupled_ranking():
    stock_dfs = {
        f"P{i}.NS": generate_synthetic_ohlcv(f"P{i}.NS", periods=280, start_price=1000.0 + i * 50)
        for i in range(6)
    }
    sector_map = {s: "IT" for s in stock_dfs}
    nifty_df = generate_synthetic_ohlcv("^NSEI", periods=280, start_price=22000.0)
    ds = build_multi_stock_dataset(stock_dfs=stock_dfs, sector_map=sector_map, nifty_df=nifty_df)

    rep_auto = validate_horizon_oos(ds, horizon=5, nifty_df=nifty_df, n_folds=2, rank_by="auto")
    rep_raw = validate_horizon_oos(ds, horizon=5, nifty_df=nifty_df, n_folds=2, rank_by="raw")

    assert len(rep_auto.per_fold_calibration) >= 1
    for f in rep_auto.per_fold_calibration:
        assert "platt_coef" in f
        assert f["platt_slope_sign"] in {"positive", "zero", "negative"}
        assert "rank_corr_raw_vs_platt" in f
        assert "avg_top5_overlap" in f
        # If Platt slope is negative, auto mode MUST fall back to raw ranking (never reverse rankings!)
        if f["platt_coef"] <= 0:
            assert f["rank_by_used"] == "raw"

    assert rep_raw.rank_by_used == "raw"
    assert rep_raw.top5_sim.total_return_pct == rep_raw.raw_top5_sim.total_return_pct
