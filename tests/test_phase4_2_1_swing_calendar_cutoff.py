"""Deterministic unit tests for Phase 4.2.1: Swing Calendar, Session Cutoffs, and Predictor Safety."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import inspect
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from core.data.data_validator import (
    PRICE_BASIS_RAW_UNADJUSTED,
    PRICE_BASIS_UNKNOWN,
    PRICE_BASIS_YFINANCE_AUTO,
    PRICE_BASIS_YFINANCE_SPLIT,
)
from core.data.nse_calendar import (
    IST,
    NSETradingCalendar,
    audit_calendar_integrity,
    compute_swing_trade_dates,
    evaluate_swing_prediction_cutoff,
    is_after_market_close,
    is_completed_daily_bar,
    require_ist_timestamp,
)
from core.data_loader import generate_synthetic_ohlcv
from core.ml.dataset_builder import build_multi_stock_dataset, compute_stock_features
from core.ml.model_comparison import train_and_compare_horizon
from core.ml.model_store import ModelStore
from core.ml.predictor import MultiStockPredictor
from core.ml.ranker import RankingConfig


def test_cutoff_091459_accepted_and_091500_rejected():
    ok_ts = datetime(2026, 12, 4, 9, 14, 59, tzinfo=IST)
    late_ts = datetime(2026, 12, 4, 9, 15, 0, tzinfo=IST)

    res_ok = evaluate_swing_prediction_cutoff(ok_ts, target_entry_date="2026-12-04")
    res_late = evaluate_swing_prediction_cutoff(late_ts, target_entry_date="2026-12-04")

    assert res_ok.is_valid is True
    assert res_ok.status == "VALID_PRE_OPEN"
    assert res_late.is_valid is False
    assert res_late.status == "LATE_INVALID"


def test_ist_timezone_conversion_and_naive_timestamp_rejection():
    # 03:44:59 UTC == 09:14:59 IST; 03:45:00 UTC == 09:15:00 IST
    utc_ok = datetime(2026, 12, 4, 3, 44, 59, tzinfo=timezone.utc)
    utc_late = datetime(2026, 12, 4, 3, 45, 0, tzinfo=timezone.utc)
    assert evaluate_swing_prediction_cutoff(utc_ok, "2026-12-04").status == "VALID_PRE_OPEN"
    assert evaluate_swing_prediction_cutoff(utc_late, "2026-12-04").status == "LATE_INVALID"

    # Naive datetime, naive Timestamp, and naive ISO string must all raise ValueError
    with pytest.raises(ValueError, match="Naive"):
        require_ist_timestamp(datetime(2026, 12, 4, 9, 14, 0))
    with pytest.raises(ValueError, match="Naive"):
        require_ist_timestamp(pd.Timestamp("2026-12-04 09:14:00"))
    with pytest.raises(ValueError, match="Naive"):
        require_ist_timestamp("2026-12-04T09:14:00")

    assert is_after_market_close(datetime(2026, 12, 3, 15, 30, 0, tzinfo=IST)) is True
    assert is_after_market_close(datetime(2026, 12, 3, 15, 29, 59, tzinfo=IST)) is False


def test_weekends_known_holidays_and_special_sessions():
    # 2025-01-31 is Friday; 2025-02-01 is Saturday (special session); 2025-02-03 is a holiday
    res = compute_swing_trade_dates(
        signal_date="2025-01-31",
        horizon=3,
        holidays=["2025-02-03"],
        special_sessions=["2025-02-01"],
    )
    assert res.entry_date == "2025-02-01"  # Special Saturday session respected
    # 2025-02-02 (Sun) skipped, 2025-02-03 (Mon holiday) skipped -> T+2=2025-02-04, T+3=2025-02-05
    assert res.exit_date == "2025-02-05"
    assert res.is_authoritative is False
    assert res.authority_status == "NON_AUTHORITATIVE_ESTIMATED"


def test_forward_offsets_for_1_5_10_20_and_non_authoritative_status():
    # 2026-12-03 is Thursday (no holidays supplied -> business days only, marked NON_AUTHORITATIVE_ESTIMATED)
    r1 = compute_swing_trade_dates("2026-12-03", horizon=1)
    r5 = compute_swing_trade_dates("2026-12-03", horizon=5)
    r10 = compute_swing_trade_dates("2026-12-03", horizon=10)
    r20 = compute_swing_trade_dates("2026-12-03", horizon=20)

    assert r1.entry_date == "2026-12-04"
    assert r1.exit_date == "2026-12-04"
    assert r5.entry_date == "2026-12-04"
    assert r5.exit_date == "2026-12-10"
    assert r10.exit_date == "2026-12-17"
    assert r20.exit_date == "2026-12-31"
    assert all(r.authority_status == "NON_AUTHORITATIVE_ESTIMATED" and not r.is_authoritative for r in (r1, r5, r10, r20))

    # When authoritative_future_sessions is provided, authority_status becomes AUTHORITATIVE
    auth_days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-12-03", periods=10)]
    r_auth = compute_swing_trade_dates("2026-12-03", horizon=5, authoritative_future_sessions=auth_days)
    assert r_auth.is_authoritative is True
    assert r_auth.authority_status == "AUTHORITATIVE"
    assert r_auth.entry_date == "2026-12-04"
    assert r_auth.exit_date == "2026-12-10"


def _build_trained_predictor(tmp_path, end_date_str: str = "2026-12-03", price_basis: str = PRICE_BASIS_YFINANCE_SPLIT):
    dates = pd.bdate_range(end=end_date_str, periods=260, tz=IST)
    stock_dfs = {}
    sector_map = {}
    for sym in ("INFY.NS", "TCS.NS", "HDFCBANK.NS", "LT.NS", "SUNPHARMA.NS"):
        df = generate_synthetic_ohlcv(sym, periods=260, start_price=1500.0, annual_drift=0.14)
        df["timestamp"] = dates
        df["price_basis"] = price_basis
        stock_dfs[sym] = df
        sector_map[sym] = "IT"
    nifty_df = generate_synthetic_ohlcv("^NSEI", periods=260, start_price=22000.0)
    nifty_df["timestamp"] = dates

    ds = build_multi_stock_dataset(stock_dfs=stock_dfs, sector_map=sector_map, nifty_df=nifty_df)
    res = train_and_compare_horizon(ds, horizon=5, n_splits=3)
    store = ModelStore(models_dir=tmp_path / "models")
    store.save(res, n_stocks=5, n_samples=int(ds["target_up_5d"].notna().sum()), data_max_timestamp=end_date_str)
    predictor = MultiStockPredictor(store=store)
    return predictor, stock_dfs, sector_map, nifty_df


def test_predictor_rejects_partial_current_day_candle_and_late_cutoff(tmp_path):
    predictor, stock_dfs, sector_map, nifty_df = _build_trained_predictor(tmp_path, end_date_str="2026-12-03")
    permissive_rank = RankingConfig(
        min_calibrated_prob=0.0,
        min_expected_return_pct=-99.0,
        min_risk_reward=-99.0,
        min_model_reliability=0.0,
        min_turnover_cr=0.0,
    )

    # 1. Partial current-day candle at 14:00 IST on 2026-12-03 (< 15:30 IST close) -> REJECTED
    midday_ist = datetime(2026, 12, 3, 14, 0, 0, tzinfo=IST)
    out_partial = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        ranking_cfg=permissive_rank,
        as_of=midday_ist,
    )
    assert out_partial.ranked_df.empty
    assert "PARTIAL_DAY_CANDLE_REJECTED" in out_partial.status

    # 2. Completed session after 15:30 IST on 2026-12-03 -> entry is 2026-12-04 -> VALID_PRE_OPEN
    evening_ist = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)
    out_ok = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        ranking_cfg=permissive_rank,
        as_of=evening_ist,
    )
    assert not out_ok.ranked_df.empty
    assert out_ok.metadata["cutoff_status"] == "VALID_PRE_OPEN"
    assert out_ok.metadata["signal_date"] == "2026-12-03"
    assert out_ok.metadata["target_entry_date"] == "2026-12-04"

    # 3. At 09:15:00 IST on 2026-12-04 (target_entry_date) -> LATE_INVALID
    late_ist = datetime(2026, 12, 4, 9, 15, 0, tzinfo=IST)
    out_late = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        ranking_cfg=permissive_rank,
        as_of=late_ist,
    )
    assert out_late.ranked_df.empty
    assert "LATE_INVALID" in out_late.status


def test_predictor_rejects_auto_adjusted_ohlc_and_naive_as_of(tmp_path):
    predictor, stock_dfs, sector_map, nifty_df = _build_trained_predictor(
        tmp_path,
        end_date_str="2026-12-03",
        price_basis=PRICE_BASIS_YFINANCE_AUTO,
    )
    evening_ist = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)
    out = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        as_of=evening_ist,
    )
    assert out.ranked_df.empty
    assert "AUTO_ADJUSTED_OHLC_REJECTED" in out.status

    with pytest.raises(ValueError, match="Naive"):
        predictor.predict_horizon(
            horizon=5,
            stock_dfs=stock_dfs,
            sector_map=sector_map,
            nifty_df=nifty_df,
            as_of=datetime(2026, 12, 3, 16, 0, 0),
        )


def test_existing_historical_calendar_behavior_intact():
    cal = NSETradingCalendar(
        trading_dates=["2026-12-01", "2026-12-02", "2026-12-03"],
        special_sessions=[],
    )
    assert cal.is_trading_day("2026-12-02") is True
    assert cal.next_trading_day("2026-12-01") == "2026-12-02"
    assert cal.offset_trading_day("2026-12-01", 2) == "2026-12-03"
    assert cal.offset_trading_day("2026-12-03", 1) is None

    audit = audit_calendar_integrity(cal)
    assert audit["total_trading_days"] == 3
    assert audit["is_authoritative"] is False


def test_stock_dfs_none_rejects_auto_adjusted_and_fetches_once(tmp_path):
    predictor, stock_dfs, sector_map, nifty_df = _build_trained_predictor(
        tmp_path,
        end_date_str="2026-12-03",
        price_basis=PRICE_BASIS_YFINANCE_AUTO,
    )
    fetch_calls = []

    class FakeManager:
        def get_ohlcv(self, symbol, period="1y", interval="1d", cache_ttl_hours=12):
            fetch_calls.append(symbol)
            df = nifty_df if symbol == "^NSEI" else stock_dfs[symbol]
            return SimpleNamespace(df=df, source="yfinance")

    predictor.manager = FakeManager()
    evening_ist = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)
    out = predictor.predict_horizon(
        horizon=5,
        stock_dfs=None,
        sector_map=sector_map,
        symbols=list(stock_dfs.keys()),
        as_of=evening_ist,
    )
    assert out.ranked_df.empty
    assert "AUTO_ADJUSTED_OHLC_REJECTED" in out.status
    # Each symbol + ^NSEI fetched at most once
    assert len(fetch_calls) == len(stock_dfs) + 1


def test_stock_dfs_none_accepts_split_adjusted_and_preserves_price_basis(tmp_path):
    predictor, stock_dfs, sector_map, nifty_df = _build_trained_predictor(
        tmp_path,
        end_date_str="2026-12-03",
        price_basis=PRICE_BASIS_YFINANCE_SPLIT,
    )
    fetch_calls = []

    class FakeManager:
        def get_ohlcv(self, symbol, period="1y", interval="1d", cache_ttl_hours=12):
            fetch_calls.append(symbol)
            df = nifty_df if symbol == "^NSEI" else stock_dfs[symbol]
            return SimpleNamespace(df=df, source="yfinance")

    predictor.manager = FakeManager()
    evening_ist = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)
    permissive_rank = RankingConfig(
        min_calibrated_prob=0.0,
        min_expected_return_pct=-99.0,
        min_risk_reward=-99.0,
        min_model_reliability=0.0,
        min_turnover_cr=0.0,
    )
    out = predictor.predict_horizon(
        horizon=5,
        stock_dfs=None,
        sector_map=sector_map,
        symbols=list(stock_dfs.keys()),
        ranking_cfg=permissive_rank,
        as_of=evening_ist,
    )
    assert not out.ranked_df.empty
    assert (out.all_predictions_df["price_basis"] == PRICE_BASIS_YFINANCE_SPLIT).all()
    assert len(fetch_calls) == len(stock_dfs) + 1


def test_unknown_and_mixed_price_basis_rejected_and_no_bypass_param(tmp_path):
    # Production predict_horizon must have no enforce_swing_safety bypass parameter
    sig = inspect.signature(MultiStockPredictor.predict_horizon)
    assert "enforce_swing_safety" not in sig.parameters
    assert "enforce_safety" not in sig.parameters

    # Unknown price_basis rejected
    predictor, stock_dfs, sector_map, nifty_df = _build_trained_predictor(
        tmp_path,
        end_date_str="2026-12-03",
        price_basis=PRICE_BASIS_UNKNOWN,
    )
    evening_ist = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)
    out_unknown = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        as_of=evening_ist,
    )
    assert out_unknown.ranked_df.empty
    assert "UNKNOWN_OR_MIXED_PRICE_BASIS_REJECTED" in out_unknown.status

    # Mixed price_basis inside a single symbol DataFrame also rejected
    mixed_dfs = {}
    for sym, df in stock_dfs.items():
        m = df.copy()
        m.loc[m.index[:10], "price_basis"] = PRICE_BASIS_YFINANCE_SPLIT
        m.loc[m.index[10:], "price_basis"] = PRICE_BASIS_UNKNOWN
        mixed_dfs[sym] = m
    out_mixed = predictor.predict_horizon(
        horizon=5,
        stock_dfs=mixed_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        as_of=evening_ist,
    )
    assert out_mixed.ranked_df.empty
    assert "UNKNOWN_OR_MIXED_PRICE_BASIS_REJECTED" in out_mixed.status

    # Isolated replay-only path remains available for historical/synthetic tests
    permissive_rank = RankingConfig(
        min_calibrated_prob=0.0,
        min_expected_return_pct=-99.0,
        min_risk_reward=-99.0,
        min_model_reliability=0.0,
        min_turnover_cr=0.0,
    )
    out_replay = predictor.predict_horizon_replay(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        ranking_cfg=permissive_rank,
        as_of=evening_ist,
    )
    assert out_replay.metadata["is_replay_only"] is True
    assert out_replay.status.startswith("REPLAY_ONLY (NON-EXECUTABLE)")
    assert not out_replay.ranked_df.empty
    assert out_replay.is_executable is False
    assert out_unknown.is_executable is False
    assert out_mixed.is_executable is False


def test_unsorted_price_basis_stays_aligned_after_feature_generation():
    dates = pd.bdate_range("2025-01-01", periods=80, tz=IST)
    df = generate_synthetic_ohlcv("ALIGN.NS", periods=80, start_price=100.0)
    df["timestamp"] = dates
    # Assign distinguishable provenance to first 40 vs last 40 chronological rows
    df.loc[df.index[:40], "price_basis"] = PRICE_BASIS_RAW_UNADJUSTED
    df.loc[df.index[40:], "price_basis"] = PRICE_BASIS_YFINANCE_SPLIT
    expected_map = {pd.Timestamp(t): pb for t, pb in zip(df["timestamp"], df["price_basis"])}

    # Deliberately reverse/shuffle rows before passing to compute_stock_features and build_multi_stock_dataset
    unsorted = df.iloc[::-1].reset_index(drop=True)
    feat = compute_stock_features(unsorted, symbol="ALIGN.NS")
    assert len(feat) == 80
    for _, row in feat.iterrows():
        assert row["price_basis"] == expected_map[pd.Timestamp(row["timestamp"])]

    pooled = build_multi_stock_dataset(stock_dfs={"ALIGN.NS": unsorted}, sector_map={"ALIGN.NS": "IT"}, nifty_df=df)
    for _, row in pooled.iterrows():
        assert row["price_basis"] == expected_map[pd.Timestamp(row["timestamp"])]


def test_stale_data_and_stock_dfs_none_partial_day_rejected(tmp_path):
    predictor, stock_dfs, sector_map, nifty_df = _build_trained_predictor(
        tmp_path,
        end_date_str="2026-12-03",
        price_basis=PRICE_BASIS_YFINANCE_SPLIT,
    )
    permissive_rank = RankingConfig(
        min_calibrated_prob=0.0,
        min_expected_return_pct=-99.0,
        min_risk_reward=-99.0,
        min_model_reliability=0.0,
        min_turnover_cr=0.0,
    )

    # 1. Stale data: latest bar 2026-12-03 evaluated on 2026-12-04 (1d old > max_data_age_days=0) while pre-open VALID_PRE_OPEN
    stale_as_of = datetime(2026, 12, 4, 8, 30, 0, tzinfo=IST)
    out_stale = predictor.predict_horizon(
        horizon=5,
        stock_dfs=stock_dfs,
        sector_map=sector_map,
        nifty_df=nifty_df,
        ranking_cfg=permissive_rank,
        as_of=stale_as_of,
        max_data_age_days=0,
    )
    assert out_stale.ranked_df.empty
    assert "STALE_DATA_REJECTED" in out_stale.status
    assert out_stale.is_executable is False

    # 2. stock_dfs=None with partial current-day candle (14:00 IST on 2026-12-03)
    class FakeManager:
        def get_ohlcv(self, symbol, period="1y", interval="1d", cache_ttl_hours=12):
            df = nifty_df if symbol == "^NSEI" else stock_dfs[symbol]
            return SimpleNamespace(df=df, source="yfinance")

    predictor.manager = FakeManager()
    midday_ist = datetime(2026, 12, 3, 14, 0, 0, tzinfo=IST)
    out_none_partial = predictor.predict_horizon(
        horizon=5,
        stock_dfs=None,
        sector_map=sector_map,
        symbols=list(stock_dfs.keys()),
        ranking_cfg=permissive_rank,
        as_of=midday_ist,
    )
    assert out_none_partial.ranked_df.empty
    assert "PARTIAL_DAY_CANDLE_REJECTED" in out_none_partial.status
    assert out_none_partial.is_executable is False

    # 3. Valid evening run sets is_executable=True when ranked_df is populated
    evening_ist = datetime(2026, 12, 3, 16, 0, 0, tzinfo=IST)
    out_exec = predictor.predict_horizon(
        horizon=5,
        stock_dfs=None,
        sector_map=sector_map,
        symbols=list(stock_dfs.keys()),
        ranking_cfg=permissive_rank,
        as_of=evening_ist,
    )
    assert not out_exec.ranked_df.empty
    assert out_exec.is_executable is True
