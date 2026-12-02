"""Phase 3.4 deterministic tests: per-symbol exchange-calendar date alignment & matched NIFTY return."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.data.data_validator import IST
from core.ml.dataset_builder import build_multi_stock_dataset
from core.ml.oos_validator import (
    PortfolioLedgerRow,
    compute_nifty_aligned_benchmarks,
    simulate_non_overlapping_portfolio,
)


def _make_ohlcv(dates, open_px, close_px):
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": open_px,
            "high": np.maximum(open_px, close_px) + 1.0,
            "low": np.minimum(open_px, close_px) - 1.0,
            "close": close_px,
            "volume": [1_000_000] * len(dates),
        }
    )


def test_missing_entry_and_missing_exit_never_use_extreme_later_prices():
    # 70 exchange trading dates
    cal = pd.date_range("2026-01-01", periods=70, freq="B", tz=IST)
    nifty_df = _make_ohlcv(cal, [100.0] * 70, [100.0] * 70)

    # Stock A: complete history, Open=100, Close=110 on exit day -> exact +10% gross
    full_open = [100.0] * 70
    full_close = [100.0] * 70
    # Signal at idx 60 -> entry at idx 61 (Open=100), 3d exit at idx 63 (Close=110)
    full_close[63] = 110.0
    df_full = _make_ohlcv(cal, full_open, full_close)

    # Stock B: missing idx 61 (T+1 entry date!), with extreme 9999.0 Open at idx 62!
    keep_b = [i for i in range(70) if i != 61]
    b_open = [9999.0 if i == 62 else 100.0 for i in keep_b]
    b_close = [100.0 for _ in keep_b]
    df_miss_entry = _make_ohlcv([cal[i] for i in keep_b], b_open, b_close)

    # Stock C: missing idx 62 (mid-hold) AND missing idx 63 (T+3 exit!), with extreme 9999.0 Close at idx 64!
    keep_c = [i for i in range(70) if i not in {62, 63}]
    c_open = [100.0 for _ in keep_c]
    c_close = [9999.0 if i == 64 else 100.0 for i in keep_c]
    df_miss_exit = _make_ohlcv([cal[i] for i in keep_c], c_open, c_close)

    # Stock D: missing idx 62 (mid-hold), BUT idx 61 (T+1 Open=100) and idx 63 (T+3 Close=105) ARE present!
    # Old .shift(-3) would have jumped to idx 64 (9999.0)! New calendar lookup MUST use idx 63 (105.0)!
    keep_d = [i for i in range(70) if i != 62]
    d_open = [100.0 for _ in keep_d]
    d_close = [105.0 if i == 63 else (9999.0 if i == 64 else 100.0) for i in keep_d]
    df_miss_mid = _make_ohlcv([cal[i] for i in keep_d], d_open, d_close)

    ds = build_multi_stock_dataset(
        stock_dfs={"FULL.NS": df_full, "MISS_ENTRY.NS": df_miss_entry, "MISS_EXIT.NS": df_miss_exit, "MISS_MID.NS": df_miss_mid},
        sector_map={"FULL.NS": "IT", "MISS_ENTRY.NS": "IT", "MISS_EXIT.NS": "IT", "MISS_MID.NS": "IT"},
        nifty_df=nifty_df,
        round_trip_cost_pct=0.0032,
    )

    sig_dt = cal[60]
    row_full = ds[(ds["symbol"] == "FULL.NS") & (ds["timestamp"] == sig_dt)].iloc[0]
    row_b = ds[(ds["symbol"] == "MISS_ENTRY.NS") & (ds["timestamp"] == sig_dt)].iloc[0]
    row_c = ds[(ds["symbol"] == "MISS_EXIT.NS") & (ds["timestamp"] == sig_dt)].iloc[0]
    row_d = ds[(ds["symbol"] == "MISS_MID.NS") & (ds["timestamp"] == sig_dt)].iloc[0]

    # 3. Complete history exact T+1 Open to T+H Close
    assert abs(row_full["target_net_ret_3d"] - (0.10 - 0.0032)) < 1e-6
    assert row_full["target_entry_date"] == cal[61].strftime("%Y-%m-%d")
    assert row_full["target_exit_date_3d"] == cal[63].strftime("%Y-%m-%d")

    # 1. Missing T+1 entry -> target MUST be NaN (never 9999.0)
    assert pd.isna(row_b["target_net_ret_3d"])
    assert pd.isna(row_b["target_up_3d"])

    # 2a. Missing T+3 exit -> target MUST be NaN (never 9999.0)
    assert pd.isna(row_c["target_net_ret_3d"])

    # 2b. Missing mid-hold session (idx 62) -> still uses exact idx 63 Close (105.0 -> +5% gross), NOT idx 64 (9999.0)!
    assert abs(row_d["target_net_ret_3d"] - (0.05 - 0.0032)) < 1e-6
    assert row_d["target_exit_date_3d"] == cal[63].strftime("%Y-%m-%d")


def test_simulator_excludes_incomplete_and_mismatched_date_targets():
    cal = pd.date_range("2026-01-01", periods=6, freq="B", tz=IST)
    # Signal at cal[0], entry cal[1], 3d exit cal[3]
    df = pd.DataFrame(
        [
            # Valid stock with exact matching entry & exit dates
            {
                "timestamp": cal[0], "symbol": "GOOD.NS", "prob_up": 0.60, "target_net_ret_3d": 0.04,
                "target_entry_date": cal[1].strftime("%Y-%m-%d"), "target_exit_date_3d": cal[3].strftime("%Y-%m-%d"), "fold_id": 0,
            },
            # Incomplete target (NaN) even with higher prob_up -> MUST NOT enter portfolio
            {
                "timestamp": cal[0], "symbol": "INCOMPLETE.NS", "prob_up": 0.99, "target_net_ret_3d": np.nan,
                "target_entry_date": cal[1].strftime("%Y-%m-%d"), "target_exit_date_3d": cal[3].strftime("%Y-%m-%d"), "fold_id": 0,
            },
            # Mismatched exit date even with higher prob_up -> MUST NOT enter portfolio
            {
                "timestamp": cal[0], "symbol": "MISMATCH.NS", "prob_up": 0.95, "target_net_ret_3d": 0.80,
                "target_entry_date": cal[1].strftime("%Y-%m-%d"), "target_exit_date_3d": cal[4].strftime("%Y-%m-%d"), "fold_id": 0,
            },
            # Trailing dates inside fold so cal[0] -> cal[3] is complete
            {"timestamp": cal[1], "symbol": "GOOD.NS", "prob_up": 0.5, "target_net_ret_3d": 0.0, "fold_id": 0},
            {"timestamp": cal[2], "symbol": "GOOD.NS", "prob_up": 0.5, "target_net_ret_3d": 0.0, "fold_id": 0},
            {"timestamp": cal[3], "symbol": "GOOD.NS", "prob_up": 0.5, "target_net_ret_3d": 0.0, "fold_id": 0},
        ]
    )
    sim = simulate_non_overlapping_portfolio(df, rank_col="prob_up", horizon=3, top_k=2, label="AlignedSim")
    assert sim.rebalance_count == 1
    assert sim.ledger[0].selected_symbols == ["GOOD.NS"]
    assert sim.ledger[0].entry_date == cal[1].strftime("%Y-%m-%d")
    assert sim.ledger[0].exit_date == cal[3].strftime("%Y-%m-%d")
    assert abs(sim.total_return_pct - 4.0) < 0.01


def test_nifty_matched_period_ml_return_vs_full_ml_return():
    dates = pd.date_range("2026-01-01", periods=6, freq="B", tz=IST)
    # NIFTY missing dates[4] -> period 1 (exit dates[5]) unmatched!
    keep = [dates[0], dates[1], dates[2], dates[3], dates[5]]
    nifty_df = _make_ohlcv(keep, [100.0, 100.0, 100.0, 100.0, 100.0], [100.0, 102.0, 105.0, 106.0, 110.0])

    # Ledger has 2 periods:
    # Period 0: +10% net (matched on NIFTY: entry dates[1] open=100, exit dates[2] close=105 -> NIFTY +5%)
    # Period 1: -20% net (unmatched on NIFTY because entry dates[4] is missing!)
    ledger = [
        PortfolioLedgerRow(0, dates[0].strftime("%Y-%m-%d"), dates[1].strftime("%Y-%m-%d"), dates[2].strftime("%Y-%m-%d"), ["A"], [1.0], 10.32, 3200.0, 10.0, 1000000.0, 1100000.0),
        PortfolioLedgerRow(0, dates[3].strftime("%Y-%m-%d"), dates[4].strftime("%Y-%m-%d"), dates[5].strftime("%Y-%m-%d"), ["A"], [1.0], -19.68, 3520.0, -20.0, 1100000.0, 880000.0),
    ]
    test_df = pd.DataFrame({"timestamp": [dates[0], dates[5]], "fold_id": [0, 0]})

    bench = compute_nifty_aligned_benchmarks(ledger, test_df, nifty_df, horizon=2)
    assert bench.total_periods == 2
    assert bench.periods_matched == 1
    assert bench.unmatched_periods == 1
    assert bench.coverage_ratio == 0.5
    assert abs(bench.rebal_aligned_return_pct - 5.0) < 0.01
    # ML return on the exact matched subset is +10.0%, distinct from the full -12.0% ML ledger!
    assert abs(bench.ml_matched_return_pct - 10.0) < 0.01
