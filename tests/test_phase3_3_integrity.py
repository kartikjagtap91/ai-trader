"""Phase 3.3 deterministic tests: fold-boundary skip, execution-date integrity & NIFTY coverage."""

from __future__ import annotations

import pandas as pd

from core.data.data_validator import IST
from core.ml.oos_validator import (
    PortfolioLedgerRow,
    compute_nifty_aligned_benchmarks,
    simulate_non_overlapping_portfolio,
)


def test_fold_25_dates_20d_horizon_skips_incomplete_tail_and_prevents_fold2_leak():
    # Fold 0 has 25 trading dates (idx 0..24); Fold 1 has 25 trading dates (idx 25..49)
    all_dates = pd.date_range("2026-01-01", periods=50, freq="B", tz=IST)
    rows = []
    for idx, dt in enumerate(all_dates):
        fold_id = 0 if idx < 25 else 1
        # Give idx 20 (tail of Fold 0, whose T+20 exit lies in Fold 1!) an extreme +99% return
        # If not skipped, it would leak Fold 1's price into Fold 0!
        ret_val = 0.99 if idx == 20 else 0.05
        rows.append(
            {
                "timestamp": dt,
                "symbol": "TEST.NS",
                "prob_up": 0.70,
                "target_net_ret_20d": ret_val,
                "fold_id": fold_id,
            }
        )
    df = pd.DataFrame(rows)

    sim = simulate_non_overlapping_portfolio(
        df, rank_col="prob_up", horizon=20, top_k=1, label="Integrity20d", initial_capital=1_000_000.0
    )

    # Fold 0: idx 0 -> entry idx 1, exit idx 20 (valid); idx 20 -> exit idx 40 >= 25 (SKIPPED!)
    # Fold 1: idx 25 -> entry idx 26, exit idx 45 (valid); idx 45 -> exit idx 65 >= 50 (SKIPPED!)
    assert sim.rebalance_count == 2
    assert sim.skipped_incomplete_signals == 2
    assert len(sim.skipped_reasons) == 2

    # Verify exact T+1 entry and T+20 exit dates for both included trades
    assert sim.ledger[0].fold_id == 0
    assert sim.ledger[0].signal_date == all_dates[0].strftime("%Y-%m-%d")
    assert sim.ledger[0].entry_date == all_dates[1].strftime("%Y-%m-%d")
    assert sim.ledger[0].exit_date == all_dates[20].strftime("%Y-%m-%d")

    assert sim.ledger[1].fold_id == 1
    assert sim.ledger[1].signal_date == all_dates[25].strftime("%Y-%m-%d")
    assert sim.ledger[1].entry_date == all_dates[26].strftime("%Y-%m-%d")
    assert sim.ledger[1].exit_date == all_dates[45].strftime("%Y-%m-%d")

    # Verify no overlapping invested periods and Fold 0 did not use idx 20's +99% Fold 1 return
    assert sim.ledger[1].entry_date > sim.ledger[0].exit_date
    expected_final = 1_000_000.0 * 1.05 * 1.05
    assert abs(sim.ledger[1].equity_after - expected_final) < 0.05


def test_no_overlapping_periods_within_single_fold():
    dates = pd.date_range("2026-01-01", periods=15, freq="B", tz=IST)
    df = pd.DataFrame(
        {
            "timestamp": dates,
            "symbol": ["A.NS"] * 15,
            "prob_up": [0.7] * 15,
            "target_net_ret_5d": [0.02] * 15,
            "fold_id": [0] * 15,
        }
    )
    sim = simulate_non_overlapping_portfolio(df, rank_col="prob_up", horizon=5, top_k=1, label="OverlapCheck")
    # idx 0 (entry 1, exit 5), idx 5 (entry 6, exit 10); idx 10 -> exit 15 >= 15 (skipped!)
    assert sim.rebalance_count == 2
    assert sim.skipped_incomplete_signals == 1
    assert sim.ledger[0].exit_date == dates[5].strftime("%Y-%m-%d")
    assert sim.ledger[1].entry_date == dates[6].strftime("%Y-%m-%d")
    assert sim.ledger[1].entry_date > sim.ledger[0].exit_date


def test_missing_nifty_signal_entry_exit_dates_and_coverage():
    dates = pd.date_range("2026-01-01", periods=12, freq="B", tz=IST)
    # Remove:
    # - dates[0] (missing signal date for ledger 0)
    # - dates[4] (missing entry date for ledger 1)
    # - dates[8] (missing exit date for ledger 2)
    # Ledger 3 (signal dates[9], entry dates[10], exit dates[11]) is complete!
    drop_set = {dates[0], dates[4], dates[8]}
    keep_dates = [d for d in dates if d not in drop_set]
    nifty_df = pd.DataFrame(
        {
            "timestamp": keep_dates,
            "open": [100.0 + i for i in range(len(keep_dates))],
            "high": [105.0 + i for i in range(len(keep_dates))],
            "low": [95.0 + i for i in range(len(keep_dates))],
            "close": [102.0 + i for i in range(len(keep_dates))],
            "volume": [1000] * len(keep_dates),
            "symbol": ["^NSEI"] * len(keep_dates),
            "source": ["mock"] * len(keep_dates),
        }
    )

    ledger = [
        PortfolioLedgerRow(0, dates[0].strftime("%Y-%m-%d"), dates[1].strftime("%Y-%m-%d"), dates[2].strftime("%Y-%m-%d"), ["A"], [1.0], 1.0, 10.0, 0.9, 100.0, 100.9),
        PortfolioLedgerRow(0, dates[3].strftime("%Y-%m-%d"), dates[4].strftime("%Y-%m-%d"), dates[5].strftime("%Y-%m-%d"), ["A"], [1.0], 1.0, 10.0, 0.9, 100.9, 101.8),
        PortfolioLedgerRow(0, dates[6].strftime("%Y-%m-%d"), dates[7].strftime("%Y-%m-%d"), dates[8].strftime("%Y-%m-%d"), ["A"], [1.0], 1.0, 10.0, 0.9, 101.8, 102.7),
        PortfolioLedgerRow(0, dates[9].strftime("%Y-%m-%d"), dates[10].strftime("%Y-%m-%d"), dates[11].strftime("%Y-%m-%d"), ["A"], [1.0], 1.0, 10.0, 0.9, 102.7, 103.6),
    ]
    test_df = pd.DataFrame({"timestamp": [dates[1], dates[11]], "fold_id": [0, 0]})

    bench = compute_nifty_aligned_benchmarks(ledger, test_df, nifty_df, horizon=2)
    assert bench.total_periods == 4
    assert bench.periods_matched == 1
    assert bench.coverage_ratio == 0.25
    assert bench.missing_signal_dates == [dates[0].strftime("%Y-%m-%d")]
    assert bench.missing_entry_dates == [dates[4].strftime("%Y-%m-%d")]
    assert bench.missing_exit_dates == [dates[8].strftime("%Y-%m-%d")]

    # Verify exact return on the 1 matched period: dates[10] open -> dates[11] close
    entry_open = float(nifty_df.loc[nifty_df["timestamp"] == dates[10], "open"].iloc[0])
    exit_close = float(nifty_df.loc[nifty_df["timestamp"] == dates[11], "close"].iloc[0])
    expected_ret = round(((exit_close / entry_open) - 1.0) * 100.0, 2)
    assert bench.rebal_aligned_return_pct == expected_ret
