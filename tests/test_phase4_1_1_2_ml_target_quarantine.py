"""Deterministic tests for Phase 4.1.1.1 Task 2: Corporate-Action Jump Quarantine in ML Targets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.data.corporate_actions import (
    CorporateActionEvent,
    CorporateActionRegistry,
    QuarantinedJumpEvent,
    detect_quarantined_jumps_for_df,
)
from core.ml.dataset_builder import HORIZONS, build_multi_stock_dataset, compute_stock_features
from core.ml.oos_validator import simulate_non_overlapping_portfolio


def _make_ohlcv_series(
    symbol: str = "SYNTH.NS",
    n_days: int = 120,
    jump_idx: int | None = 80,
    jump_factor: float = 0.50,
) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=n_days, tz="Asia/Kolkata")
    opens = []
    closes = []
    px = 100.0
    for i in range(n_days):
        if jump_idx is not None and i == jump_idx:
            px = px * jump_factor
        opens.append(px)
        closes.append(px * 1.005)
        px = px * 1.005
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": opens,
            "high": [max(o, c) * 1.01 for o, c in zip(opens, closes)],
            "low": [min(o, c) * 0.99 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [100_000.0] * n_days,
            "symbol": symbol,
            "source": "synthetic",
        }
    )


def test_affected_window_excluded_and_unaffected_remains_valid():
    df = _make_ohlcv_series(symbol="JUMP.NS", n_days=120, jump_idx=80, jump_factor=0.50)
    ex_dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()
    jump_date = ex_dates[80]

    feat = compute_stock_features(df, symbol="JUMP.NS", exchange_dates=ex_dates)
    assert len(feat.attrs["quarantine_summary"]["events"]) == 1
    assert feat.attrs["quarantine_summary"]["events"][0].event_date == jump_date

    # Signal at idx=77 -> entry=78, exit(5d)=82 -> entry < jump(80) <= exit -> excluded
    assert pd.isna(feat.loc[77, "target_net_ret_5d"])
    assert pd.isna(feat.loc[77, "target_up_5d"])

    # Signal at idx=60 -> entry=61, exit(5d)=65 -> completely before jump -> valid
    assert pd.notna(feat.loc[60, "target_net_ret_5d"])
    assert pd.notna(feat.loc[60, "target_up_5d"])


def test_different_symbols_remain_unaffected():
    jump_df = _make_ohlcv_series(symbol="JUMP.NS", n_days=120, jump_idx=80, jump_factor=0.50)
    clean_df = _make_ohlcv_series(symbol="CLEAN.NS", n_days=120, jump_idx=None)

    pooled = build_multi_stock_dataset(
        stock_dfs={"JUMP.NS": jump_df, "CLEAN.NS": clean_df},
        sector_map={"JUMP.NS": "IT", "CLEAN.NS": "IT"},
        nifty_df=clean_df,
    )
    jump_row_77 = pooled[(pooled["symbol"] == "JUMP.NS") & (pooled["timestamp"] == jump_df.loc[77, "timestamp"])]
    clean_row_77 = pooled[(pooled["symbol"] == "CLEAN.NS") & (pooled["timestamp"] == clean_df.loc[77, "timestamp"])]

    assert pd.isna(jump_row_77["target_net_ret_5d"].iloc[0])
    assert pd.notna(clean_row_77["target_net_ret_5d"].iloc[0])


def test_all_seven_horizons_handled_correctly():
    df = _make_ohlcv_series(symbol="JUMP.NS", n_days=140, jump_idx=90, jump_factor=0.50)
    ex_dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()

    feat = compute_stock_features(df, symbol="JUMP.NS", exchange_dates=ex_dates)
    excluded_counts = feat.attrs["quarantine_summary"]["excluded_by_horizon"]

    for h in HORIZONS:
        # For a single interior jump, entry_date < jump_date <= exit_date affects exactly (h - 1) windows
        assert excluded_counts[h] == h - 1


def test_entry_date_and_post_exit_boundary_rules():
    df = _make_ohlcv_series(symbol="BOUND.NS", n_days=120, jump_idx=80, jump_factor=0.50)
    ex_dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()

    feat = compute_stock_features(df, symbol="BOUND.NS", exchange_dates=ex_dates)

    # Signal at idx=79 -> entry_date = idx 80 (== jump_date). Entry is T+1 Open AFTER overnight jump -> NOT excluded
    assert pd.notna(feat.loc[79, "target_net_ret_5d"])
    assert pd.notna(feat.loc[79, "target_up_5d"])

    # Signal at idx=75 -> entry_date = idx 76, exit_date(5d) = idx 80 (== jump_date) -> EXCLUDED (entry < jump <= exit)
    assert pd.isna(feat.loc[75, "target_net_ret_5d"])
    assert pd.isna(feat.loc[75, "target_up_5d"])

    # Signal at idx=74 -> entry_date = idx 75, exit_date(5d) = idx 79 (< jump_date 80) -> jump is AFTER exit -> NOT excluded
    assert pd.notna(feat.loc[74, "target_net_ret_5d"])
    assert pd.notna(feat.loc[74, "target_up_5d"])


def test_verified_corporate_actions_not_treated_as_unexplained():
    df = _make_ohlcv_series(symbol="SPLIT.NS", n_days=120, jump_idx=80, jump_factor=0.50)
    ex_dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()
    jump_date = ex_dates[80]

    verified_ev = CorporateActionEvent(
        symbol="SPLIT.NS",
        event_type="split",
        ex_date=jump_date,
        ratio_or_amount=2.0,
        source="nse_exchange",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    reg = CorporateActionRegistry([verified_ev])
    detected = detect_quarantined_jumps_for_df(df, symbol="SPLIT.NS", registry=reg)
    assert detected == []

    feat = compute_stock_features(df, symbol="SPLIT.NS", exchange_dates=ex_dates, corporate_action_registry=reg)
    assert feat.attrs["quarantine_summary"]["total_excluded_observations"] == 0
    assert pd.notna(feat.loc[77, "target_net_ret_5d"])


def test_training_and_validation_exclude_quarantined_targets():
    df = _make_ohlcv_series(symbol="JUMP.NS", n_days=220, jump_idx=180, jump_factor=0.50)
    ex_dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()
    jump_date = ex_dates[180]

    feat = compute_stock_features(df, symbol="JUMP.NS", exchange_dates=ex_dates)
    clean_for_ml = feat.dropna(subset=["target_up_5d", "target_net_ret_5d"]).reset_index(drop=True)

    # No surviving training/validation row may span jump_date in [entry_date < jump_date <= exit_date]
    spanning = clean_for_ml[
        (clean_for_ml["target_entry_date"] < jump_date) & (jump_date <= clean_for_ml["target_exit_date_5d"])
    ]
    assert spanning.empty

    # Simulator also skips NaN quarantined targets when evaluating OOS folds
    feat["fold_id"] = 0
    feat["score"] = 0.8
    sim = simulate_non_overlapping_portfolio(feat.iloc[175:195].copy(), rank_col="score", horizon=5, top_k=1, label="test")
    for row in sim.ledger:
        assert not (row.entry_date < jump_date <= row.exit_date)
