"""Phase 4.1 tests: NSE symbol master, listing/delisting windows, calendar, quality & resumable pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from core.data.data_cache import MarketDataCache
from core.data.data_validator import IST, standardize_ohlcv_df
from core.data.historical_pipeline import audit_symbol_quality, run_resumable_historical_collection
from core.data.market_data_manager import MarketDataManager
from core.data.nse_calendar import NSETradingCalendar
from core.data.nse_universe_master import (
    MASTER_COLUMNS,
    build_nse_symbol_master,
    filter_by_listing_window,
)


def _make_std_df(dates, symbol="TEST.NS", adj_factor=1.0):
    n = len(dates)
    close = np.linspace(100.0, 120.0, n)
    df = pd.DataFrame(
        {
            "timestamp": dates,
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": [500_000] * n,
            "symbol": [symbol] * n,
            "source": ["mock"] * n,
            "adj_close": close * adj_factor,
        }
    )
    return df


def test_symbol_master_consistency_and_listing_delisting_boundaries():
    with tempfile.TemporaryDirectory() as tmpdir:
        master = build_nse_symbol_master(fetch_live_nse=False, output_dir=Path(tmpdir))
        assert set(MASTER_COLUMNS).issubset(master.columns)
        assert (master["membership_type"] == "CURRENT_LISTED").any()
        assert (master["membership_type"] == "HISTORICAL_VERIFIED").any()

        # Verify listing & delisting window clipping
        dates = pd.date_range("2022-01-01", periods=20, freq="B", tz=IST)
        df = _make_std_df(dates, symbol="HDFC.NS")
        clipped = filter_by_listing_window(df, listing_date="2022-01-06", delisting_date="2022-01-20")
        assert not clipped.empty
        assert clipped["timestamp"].min() >= pd.Timestamp("2022-01-06", tz=IST)
        assert clipped["timestamp"].max() <= pd.Timestamp("2022-01-20", tz=IST)


def test_nse_calendar_special_sessions_and_missing_session_audit():
    # Include a Saturday special session (2025-02-01)
    bdates = list(pd.date_range("2025-01-20", "2025-02-14", freq="B", tz=IST))
    sat_special = pd.Timestamp("2025-02-01", tz=IST)
    all_dates = sorted(bdates + [sat_special])

    nifty_df = _make_std_df(all_dates, symbol="^NSEI")
    with tempfile.TemporaryDirectory() as tmpdir:
        cal, audit = NSETradingCalendar.from_market_data(nifty_df, persist_dir=Path(tmpdir))
        assert "2025-02-01" in audit.special_weekend_sessions
        assert cal.is_trading_day("2025-02-01")
        assert (Path(tmpdir) / "nse_trading_calendar.parquet").exists()

    # Stock missing >40% of calendar days -> QUARANTINED
    sparse_df = _make_std_df(all_dates[::2], symbol="SPARSE.NS")
    rep = audit_symbol_quality(sparse_df, "SPARSE.NS", calendar=cal, min_sessions=5)
    assert rep.missing_sessions > 0
    assert rep.completeness_pct < 70.0
    assert rep.quality_status == "QUARANTINED"


def test_corporate_action_detection_and_duplicate_cache_recovery():
    dates = pd.date_range("2024-01-01", periods=300, freq="B", tz=IST)
    df = _make_std_df(dates, symbol="CORP.NS")
    # Inject a 50% split adjustment discontinuity in adj_close vs close at row 150
    df.loc[150:, "adj_close"] = df.loc[150:, "adj_close"] * 0.5

    rep = audit_symbol_quality(df, "CORP.NS", min_sessions=250)
    assert rep.adj_close_available is True
    assert rep.corporate_action_events >= 1
    assert rep.quality_status == "ACCEPTED"

    # Incremental update deduplication + corrupt cache recovery
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = MarketDataCache(cache_dir=Path(tmpdir))
        cache.write("CORP.NS", "1d", df.iloc[:200], source="mock")
        merged = cache.merge_incremental("CORP.NS", "1d", df.iloc[180:], source="mock")
        assert len(merged) == 300

        cache._data_path("CORP.NS", "1d").write_bytes(b"corrupt")
        recovered, _ = cache.read("CORP.NS", "1d", ttl_hours=24)
        assert recovered is None


def test_resumable_pipeline_raw_provenance_and_no_redundant_download():
    dates = pd.date_range("2024-01-01", periods=280, freq="B", tz=IST)
    nifty_df = _make_std_df(dates, symbol="^NSEI")
    stock_df = _make_std_df(dates, symbol="AAA.NS")

    class _CountingProv:
        name = "mock"
        def __init__(self):
            self.calls = {}
        def is_available(self):
            return True
        def fetch_ohlcv(self, symbol, period="max", interval="1d"):
            self.calls[symbol] = self.calls.get(symbol, 0) + 1
            return standardize_ohlcv_df(nifty_df if symbol == "^NSEI" else stock_df, symbol, "mock")

    master = pd.DataFrame(
        [
            {
                "symbol": "AAA",
                "yahoo_symbol": "AAA.NS",
                "listing_date": "2024-01-01",
                "delisting_date": None,
                "status": "ACTIVE",
                "membership_type": "CURRENT_LISTED",
            }
        ]
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        prov = _CountingProv()
        mgr = MarketDataManager(cache_dir=tmp / "cache", yfinance_provider=prov)

        acc1, cov1, _ = run_resumable_historical_collection(
            master, period="2y", manager=mgr, raw_dir=tmp / "raw", universe_dir=tmp / "uni", resume=True, min_sessions=250
        )
        assert "AAA.NS" in acc1
        assert (tmp / "raw" / "AAA.NS_1d_raw.parquet").exists()
        assert cov1.iloc[0]["quality_status"] == "ACCEPTED"
        assert cov1.iloc[0]["source"] == "yfinance"
        assert prov.calls["AAA.NS"] == 1

        # Second run with resume=True must NOT re-download AAA.NS from provider
        acc2, _, _ = run_resumable_historical_collection(
            master, period="2y", manager=mgr, raw_dir=tmp / "raw", universe_dir=tmp / "uni", resume=True, min_sessions=250
        )
        assert "AAA.NS" in acc2
        assert prov.calls["AAA.NS"] == 1
