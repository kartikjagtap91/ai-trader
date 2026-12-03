"""Deterministic tests for Phase 4.1.1.1: Yahoo Price Adjustment Provenance & Double-Adjustment Safety."""

from __future__ import annotations

import json
import sys
import types
import warnings

import pandas as pd
import pytest

from core.data.corporate_actions import (
    CorporateActionEvent,
    apply_split_bonus_adjustments,
    inspect_price_adjustment_state,
)
from core.data.data_cache import MarketDataCache
from core.data.data_validator import (
    PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED,
    PRICE_BASIS_RAW_UNADJUSTED,
    PRICE_BASIS_UNKNOWN,
    PRICE_BASIS_YFINANCE_AUTO,
    PRICE_BASIS_YFINANCE_SPLIT,
    standardize_ohlcv_df,
)
from core.data.yfinance_provider import YFinanceProvider


def _make_raw_yahoo_history(dates: list[str], closes: list[float], adj_closes: list[float]) -> pd.DataFrame:
    idx = pd.to_datetime(dates).tz_localize("Asia/Kolkata")
    return pd.DataFrame(
        {
            "Open": closes,
            "High": [c + 1.0 for c in closes],
            "Low": [c - 1.0 for c in closes],
            "Close": closes,
            "Adj Close": adj_closes,
            "Volume": [1000.0] * len(dates),
        },
        index=idx,
    )


def _make_split_event(ex_date: str = "2025-01-08") -> CorporateActionEvent:
    return CorporateActionEvent(
        symbol="TEST.NS",
        event_type="split",
        ex_date=ex_date,
        ratio_or_amount=2.0,
        source="test_exchange",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )


def test_yahoo_auto_adjust_false_provenance(monkeypatch):
    raw_hist = _make_raw_yahoo_history(["2025-01-06", "2025-01-07"], [100.0, 102.0], [95.0, 97.0])

    class FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, period="2y", interval="1d", auto_adjust=False):
            return raw_hist if not auto_adjust else pd.DataFrame()

    fake_yf = types.SimpleNamespace(Ticker=FakeTicker)
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)

    df = YFinanceProvider().fetch_ohlcv("TEST.NS", period="1y", interval="1d")
    assert (df["price_basis"] == PRICE_BASIS_YFINANCE_SPLIT).all()
    assert "adj_close" in df.columns
    assert df["close"].iloc[0] == pytest.approx(100.0)
    assert df["adj_close"].iloc[0] == pytest.approx(95.0)
    state = inspect_price_adjustment_state(df)
    assert state["price_basis"] == PRICE_BASIS_YFINANCE_SPLIT
    assert state["is_split_adjusted_flag"] is True
    assert state["is_dividend_adjusted_flag"] is False
    assert state["has_executable_ohlc"] is True


def test_yahoo_auto_adjust_true_provenance(monkeypatch):
    auto_hist = _make_raw_yahoo_history(["2025-01-06", "2025-01-07"], [95.0, 97.0], [95.0, 97.0])

    class FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, period="2y", interval="1d", auto_adjust=False):
            return pd.DataFrame() if not auto_adjust else auto_hist

    fake_yf = types.SimpleNamespace(Ticker=FakeTicker)
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = YFinanceProvider().fetch_ohlcv("TEST.NS", period="1y", interval="1d")

    assert any("auto_adjust=True" in str(w.message) for w in caught)
    assert (df["price_basis"] == PRICE_BASIS_YFINANCE_AUTO).all()
    state = inspect_price_adjustment_state(df)
    assert state["price_basis"] == PRICE_BASIS_YFINANCE_AUTO
    assert state["is_dividend_adjusted_flag"] is True
    assert state["has_executable_ohlc"] is False


def test_provenance_survives_parquet_round_trip(tmp_path):
    raw_hist = _make_raw_yahoo_history(["2025-01-06", "2025-01-07"], [100.0, 102.0], [98.0, 100.0])
    df = standardize_ohlcv_df(raw_hist, symbol="TEST.NS", source="yfinance", price_basis=PRICE_BASIS_YFINANCE_SPLIT)

    pfile = tmp_path / "test_roundtrip.parquet"
    df.to_parquet(pfile, engine="pyarrow", index=False)

    reloaded = pd.read_parquet(pfile, engine="pyarrow")
    reloaded.attrs = {}  # Simulate Parquet stripping DataFrame attrs
    state = inspect_price_adjustment_state(reloaded)
    assert state["price_basis"] == PRICE_BASIS_YFINANCE_SPLIT
    assert state["is_split_adjusted_flag"] is True

    # Legacy Parquet without price_basis column must resolve to unknown
    legacy = reloaded.drop(columns=["price_basis"])
    legacy_std = standardize_ohlcv_df(legacy, symbol="TEST.NS", source="legacy")
    assert inspect_price_adjustment_state(legacy_std)["price_basis"] == PRICE_BASIS_UNKNOWN


def test_provenance_survives_incremental_cache_updates(tmp_path):
    cache = MarketDataCache(cache_dir=tmp_path / "cache")
    df1 = standardize_ohlcv_df(
        _make_raw_yahoo_history(["2025-01-06", "2025-01-07"], [100.0, 102.0], [98.0, 100.0]),
        symbol="TEST.NS",
        source="yfinance",
        price_basis=PRICE_BASIS_YFINANCE_SPLIT,
    )
    cache.write("TEST.NS", "1d", df1, source="yfinance", period="1y")

    df2 = standardize_ohlcv_df(
        _make_raw_yahoo_history(["2025-01-08", "2025-01-09"], [104.0, 106.0], [104.0, 106.0]),
        symbol="TEST.NS",
        source="yfinance",
        price_basis=PRICE_BASIS_YFINANCE_SPLIT,
    )
    merged = cache.merge_incremental("TEST.NS", "1d", df2, source="yfinance", period="1y")
    assert len(merged) == 4
    assert (merged["price_basis"] == PRICE_BASIS_YFINANCE_SPLIT).all()

    reloaded, meta = cache.read("TEST.NS", "1d", ttl_hours=24)
    assert reloaded is not None and meta is not None
    assert meta["price_basis"] == PRICE_BASIS_YFINANCE_SPLIT
    assert (reloaded["price_basis"] == PRICE_BASIS_YFINANCE_SPLIT).all()

    # Legacy cache without price_basis in Parquet or meta.json must return unknown
    legacy_path = cache._data_path("LEGACY.NS", "1d")
    legacy_meta = cache._meta_path("LEGACY.NS", "1d")
    df1.drop(columns=["price_basis"]).to_parquet(legacy_path, engine="pyarrow", index=False)
    legacy_meta.write_text(
        json.dumps({"symbol": "LEGACY.NS", "interval": "1d", "source": "yfinance", "cached_at": "2026-12-03T10:00:00+05:30"}),
        encoding="utf-8",
    )
    leg_df, _ = cache.read("LEGACY.NS", "1d", ttl_hours=None)
    assert leg_df is not None
    assert (leg_df["price_basis"] == PRICE_BASIS_UNKNOWN).all()


def test_split_adjustment_refused_for_already_split_adjusted_data():
    df = standardize_ohlcv_df(
        _make_raw_yahoo_history(["2025-01-06", "2025-01-07", "2025-01-08"], [50.0, 51.0, 52.0], [50.0, 51.0, 52.0]),
        symbol="TEST.NS",
        source="yfinance",
        price_basis=PRICE_BASIS_YFINANCE_SPLIT,
    )
    df.attrs = {}  # Ensure refusal works from persistent column even if attrs are cleared
    res = apply_split_bonus_adjustments(df, [_make_split_event()])
    assert res.double_adjustment_prevented is True
    assert res.adjustment_status == "refused_already_adjusted"
    assert len(res.applied_events) == 0
    assert res.adjusted_df["close"].iloc[0] == pytest.approx(50.0)


def test_unknown_provenance_refuses_adjustment():
    df = standardize_ohlcv_df(
        _make_raw_yahoo_history(["2025-01-06", "2025-01-07", "2025-01-08"], [100.0, 102.0, 52.0], [100.0, 102.0, 52.0]),
        symbol="TEST.NS",
        source="unknown_csv",
    )
    assert inspect_price_adjustment_state(df)["price_basis"] == PRICE_BASIS_UNKNOWN
    res = apply_split_bonus_adjustments(df, [_make_split_event()])
    assert res.double_adjustment_prevented is False
    assert res.adjustment_status == "refused_unknown_provenance"
    assert len(res.applied_events) == 0
    assert res.adjusted_df["close"].iloc[0] == pytest.approx(100.0)


def test_raw_unadjusted_data_adjusted_exactly_once():
    raw_df = standardize_ohlcv_df(
        _make_raw_yahoo_history(["2025-01-06", "2025-01-07", "2025-01-08"], [100.0, 102.0, 52.0], [100.0, 102.0, 52.0]),
        symbol="TEST.NS",
        source="nse_bhavcopy",
        price_basis=PRICE_BASIS_RAW_UNADJUSTED,
    )
    first = apply_split_bonus_adjustments(raw_df, [_make_split_event()])
    assert first.adjustment_status == "applied"
    assert len(first.applied_events) == 1
    assert first.adjusted_df["close"].iloc[0] == pytest.approx(50.0)
    assert first.adjusted_df["volume"].iloc[0] == pytest.approx(2000.0)
    assert (first.adjusted_df["price_basis"] == PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED).all()

    second = apply_split_bonus_adjustments(first.adjusted_df, [_make_split_event()])
    assert second.double_adjustment_prevented is True
    assert second.adjustment_status == "refused_already_adjusted"
    assert second.adjusted_df["close"].iloc[0] == pytest.approx(50.0)


def test_original_input_dataframe_remains_unchanged():
    raw_df = standardize_ohlcv_df(
        _make_raw_yahoo_history(["2025-01-06", "2025-01-07", "2025-01-08"], [100.0, 102.0, 52.0], [100.0, 102.0, 52.0]),
        symbol="TEST.NS",
        source="nse_bhavcopy",
        price_basis=PRICE_BASIS_RAW_UNADJUSTED,
    )
    snapshot = raw_df.copy(deep=True)
    res = apply_split_bonus_adjustments(raw_df, [_make_split_event()])
    assert res.adjustment_status == "applied"
    pd.testing.assert_frame_equal(raw_df, snapshot)
