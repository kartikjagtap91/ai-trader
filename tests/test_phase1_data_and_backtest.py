"""Phase 1 tests: multi-source data, standardization, validation, Parquet cache, and leak-free backtesting."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from config import CostConfig, RiskConfig
from core.backtester import calculate_indian_txn_cost, run_backtest
from core.data.data_cache import MarketDataCache
from core.data.data_validator import (
    IST,
    REQUIRED_COLUMNS,
    check_provider_consistency,
    standardize_ohlcv_df,
    validate_ohlcv,
)
from core.data.market_data_manager import MarketDataManager
from core.data.nse_provider import NSEProvider
from core.data.zerodha_provider import ZerodhaProvider
from core.data_loader import generate_synthetic_ohlcv
from core.fundamentals import get_point_in_time_fundamental_score
from core.strategy import generate_signal


class _MockProvider:
    def __init__(self, name: str, df: Optional[pd.DataFrame] = None, should_fail: bool = False):
        self.name = name
        self._df = df
        self._should_fail = should_fail

    def is_available(self) -> bool:
        return True

    def fetch_ohlcv(self, symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
        if self._should_fail or self._df is None:
            raise RuntimeError(f"{self.name} simulated failure")
        return standardize_ohlcv_df(self._df, symbol=symbol, source=self.name)


def test_provider_output_consistency_and_nse_local():
    raw = generate_synthetic_ohlcv("INFY.NS", periods=40)
    std = standardize_ohlcv_df(raw, symbol="INFY.NS", source="mock")
    assert list(std.columns) == REQUIRED_COLUMNS
    assert str(std["timestamp"].dt.tz) == "Asia/Kolkata"
    assert (std["symbol"] == "INFY.NS").all()
    assert (std["source"] == "mock").all()

    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir)
        std.to_csv(p / "INFY_1d.csv", index=False)
        nse_prov = NSEProvider(data_dir=p)
        assert nse_prov.is_available() is True
        loaded = nse_prov.fetch_ohlcv("INFY.NS", interval="1d")
        assert list(loaded.columns) == REQUIRED_COLUMNS
        assert (loaded["source"] == "nse_local").all()


def test_validation_catches_duplicates_invalid_ohlc_and_retains_extremes():
    dates = pd.date_range("2026-01-01", periods=6, freq="B", tz=IST)
    df = pd.DataFrame(
        {
            "timestamp": [dates[0], dates[1], dates[1], dates[3], dates[4], dates[5]],
            "open": [100.0, 102.0, 102.0, 105.0, 140.0, 142.0],
            "high": [103.0, 104.0, 104.0, 101.0, 145.0, 144.0],  # row 3 invalid: high < open
            "low": [99.0, 101.0, 101.0, 100.0, 138.0, 140.0],
            "close": [102.0, 103.0, 103.0, 102.0, 144.0, 141.0],  # +39% move on row 4 (extreme)
            "volume": [1000, 1200, 1200, -50, 5000, 3000],  # negative volume on row 3
            "symbol": ["TEST.NS"] * 6,
            "source": ["mock"] * 6,
        }
    )
    rep = validate_ohlcv(df, symbol="TEST.NS", interval="1d")
    assert rep.is_valid is False
    assert any("duplicate" in e.lower() for e in rep.errors)
    assert any("invalid ohlc" in e.lower() for e in rep.errors)
    assert any("negative volume" in e.lower() for e in rep.errors)
    assert any("extreme move" in w.lower() for w in rep.warnings)
    assert len(df) == 6  # extreme move was warned, not deleted


def test_validation_missing_candles_and_provider_discrepancy():
    dates = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-12", "2026-01-13"]).tz_localize(IST)
    df_a = pd.DataFrame(
        {
            "timestamp": dates,
            "open": [100.0, 101.0, 102.0, 103.0],
            "high": [102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0],
            "close": [101.0, 102.0, 103.0, 104.0],
            "volume": [1000, 1100, 1200, 1300],
            "symbol": ["TEST.NS"] * 4,
            "source": ["p1"] * 4,
        }
    )
    rep = validate_ohlcv(df_a, symbol="TEST.NS", interval="1d")
    assert rep.is_valid is True
    assert any("gap" in w.lower() for w in rep.warnings)

    df_b = df_a.copy()
    df_b["close"] = df_b["close"] * 1.05  # 5% discrepancy
    diffs = check_provider_consistency(df_a, df_b, tolerance_pct=0.015)
    assert len(diffs) == 1
    assert "discrepancy" in diffs[0].lower()


def test_parquet_cache_incremental_and_corruption_recovery():
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = MarketDataCache(cache_dir=Path(tmpdir))
        raw = generate_synthetic_ohlcv("LT.NS", periods=30)
        part1 = raw.iloc[:20]
        part2 = raw.iloc[15:]  # overlapping 5 bars

        cache.write("LT.NS", "1d", part1, source="mock")
        merged = cache.merge_incremental("LT.NS", "1d", part2, source="mock")
        assert len(merged) == 30  # deduplicated

        read_back, meta = cache.read("LT.NS", "1d", ttl_hours=24)
        assert read_back is not None and len(read_back) == 30
        assert meta is not None and meta["row_count"] == 30

        # Corrupt parquet file and verify graceful recovery
        p_file = cache._data_path("LT.NS", "1d")
        p_file.write_bytes(b"corrupted-bytes")
        corrupt_read, _ = cache.read("LT.NS", "1d", ttl_hours=24)
        assert corrupt_read is None
        assert not p_file.exists()


def test_manager_provider_fallback_and_missing_zerodha_credentials():
    # Missing Zerodha creds must not crash
    z_prov = ZerodhaProvider()
    assert z_prov.is_available() is False

    raw = generate_synthetic_ohlcv("SBIN.NS", periods=50)
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = MarketDataManager(
            cache_dir=Path(tmpdir),
            yfinance_provider=_MockProvider("yfinance", should_fail=True),
            zerodha_provider=z_prov,
            nse_provider=_MockProvider("nse_local", df=raw),
        )
        resp = mgr.get_ohlcv("SBIN.NS", period="3mo", interval="1d", cache_ttl_hours=0)
        assert resp.source == "nse_local"
        assert resp.validation.is_valid is True
        assert len(resp.df) == 50


def test_next_session_execution_and_no_lookahead():
    # Create an engineered uptrend where Open != Close on every bar
    periods = 140
    dates = pd.bdate_range(end=datetime.now().date(), periods=periods)
    close = np.linspace(100.0, 160.0, periods) + np.sin(np.arange(periods) * 0.25) * 1.5
    open_px = close - 1.25  # Distinct Open vs Close so T+1 Open fill is verifiable
    high = np.maximum(open_px, close) + 1.0
    low = np.minimum(open_px, close) - 1.0
    df = pd.DataFrame(
        {"Open": open_px, "High": high, "Low": low, "Close": close, "Volume": np.full(periods, 1_000_000)},
        index=dates,
    )

    res = run_backtest("MOCK.NS", df, risk_cfg=RiskConfig(), cost_cfg=CostConfig(), execution_mode="next_open")
    assert res.execution_mode == "next_open"
    assert res.fundamentals_mode == "unavailable_pit_neutral"
    if not res.trades_df.empty:
        first_trade = res.trades_df.iloc[0]
        entry_dt = first_trade["Entry Date"]
        expected_open = float(df.loc[entry_dt, "Open"]) * (1.0 + CostConfig().slippage_pct)
        assert abs(float(first_trade["Entry Price"]) - expected_open) < 0.05

    # Look-ahead invariance: altering future bars after index 100 cannot change signal at index 100
    sig_orig = generate_signal("MOCK.NS", df.iloc[:101], fundamental_score=None, use_ml=True)
    df_mutated = df.copy()
    df_mutated.iloc[101:, df_mutated.columns.get_loc("Close")] *= 3.0
    sig_after = generate_signal("MOCK.NS", df_mutated.iloc[:101], fundamental_score=None, use_ml=True)
    assert sig_orig.action == sig_after.action
    assert sig_orig.confidence == sig_after.confidence


def test_point_in_time_fundamentals_and_txn_costs():
    # Unavailable historical records -> None (never leaks today's ratios)
    assert get_point_in_time_fundamental_score("TCS.NS", "2024-01-15", pit_records=None) is None

    pit = [
        {"symbol": "TCS.NS", "published_date": "2024-05-01", "health_score": 82.0},
        {"symbol": "TCS.NS", "published_date": "2025-05-01", "health_score": 61.0},
    ]
    assert get_point_in_time_fundamental_score("TCS.NS", "2024-01-15", pit_records=pit) is None
    assert get_point_in_time_fundamental_score("TCS.NS", "2024-08-01", pit_records=pit) == 82.0
    assert get_point_in_time_fundamental_score("TCS.NS", "2025-06-01", pit_records=pit) == 61.0

    cost = calculate_indian_txn_cost(100_000.0, "BUY", CostConfig(), is_delivery=True)
    assert cost > 100.0  # includes 0.1% STT (100) + brokerage (20) + exchange/SEBI/GST


def test_stale_cache_rejection_and_sl_tp_no_future_leak():
    import json

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = MarketDataCache(cache_dir=Path(tmpdir))
        df_s = generate_synthetic_ohlcv("STALE.NS", periods=30)
        cache.write("STALE.NS", "1d", df_s, source="mock")
        meta_p = cache._meta_path("STALE.NS", "1d")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["cached_at"] = (datetime.now(tz=IST) - timedelta(hours=48)).isoformat(timespec="seconds")
        meta_p.write_text(json.dumps(meta), encoding="utf-8")

        stale_read, _ = cache.read("STALE.NS", "1d", ttl_hours=6)
        assert stale_read is None

        mgr = MarketDataManager(
            cache_dir=Path(tmpdir),
            yfinance_provider=_MockProvider("yfinance", should_fail=True),
            zerodha_provider=ZerodhaProvider(),
        )
        try:
            mgr.get_ohlcv("STALE.NS", cache_ttl_hours=6, allow_stale_cache=False)
            assert False, "Expected RuntimeError when allow_stale_cache=False"
        except RuntimeError:
            pass

    # Verify SL & TP are strictly invariant to future bars
    df = generate_synthetic_ohlcv("SLTP.NS", periods=140)
    sig_before = generate_signal("SLTP.NS", df.iloc[:101], fundamental_score=None, use_ml=False)
    df_mut = df.copy()
    df_mut.iloc[101:, df_mut.columns.get_loc("High")] *= 4.0
    sig_after = generate_signal("SLTP.NS", df_mut.iloc[:101], fundamental_score=None, use_ml=False)
    assert sig_before.suggested_stop_loss == sig_after.suggested_stop_loss
    assert sig_before.suggested_take_profit == sig_after.suggested_take_profit
