"""Phase 3.1 deterministic audit tests: cache period checks, hand-calculated ledger math & calibration."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from core.data.data_cache import MarketDataCache
from core.data.data_validator import IST, standardize_ohlcv_df
from core.data.market_data_manager import MarketDataManager
from core.data_loader import generate_synthetic_ohlcv
from core.ml.dataset_builder import build_multi_stock_dataset
from core.ml.oos_validator import (
    compute_nifty_passive_return,
    simulate_non_overlapping_portfolio,
    validate_horizon_oos,
)


class _CountingMockProvider:
    def __init__(self, name: str, df_5y: pd.DataFrame):
        self.name = name
        self.df_5y = df_5y
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def fetch_ohlcv(self, symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
        self.calls += 1
        return standardize_ohlcv_df(self.df_5y, symbol=symbol, source=self.name)


def test_six_month_cache_never_satisfies_five_year_request():
    df_6m = generate_synthetic_ohlcv("CACHE5Y.NS", periods=126)
    df_5y = generate_synthetic_ohlcv("CACHE5Y.NS", periods=1250)

    with tempfile.TemporaryDirectory() as tmpdir:
        prov = _CountingMockProvider("yfinance", df_5y)
        mgr = MarketDataManager(cache_dir=Path(tmpdir), yfinance_provider=prov)

        # Seed a fresh 6-month cache
        mgr.cache.write("CACHE5Y.NS", "1d", df_6m, source="yfinance", period="6mo")

        # 6mo request hits cache (0 provider calls)
        r_6m = mgr.get_ohlcv("CACHE5Y.NS", period="6mo", interval="1d", cache_ttl_hours=12)
        assert prov.calls == 0
        assert r_6m.source == "cache:yfinance"
        assert len(r_6m.df) == 126

        # 5y request MUST bypass 6mo cache and fetch 5y from provider
        r_5y = mgr.get_ohlcv("CACHE5Y.NS", period="5y", interval="1d", cache_ttl_hours=12)
        assert prov.calls == 1
        assert r_5y.source == "yfinance"
        assert len(r_5y.df) >= 1200

        # Subsequent 5y request now hits the upgraded cache
        r_5y_cached = mgr.get_ohlcv("CACHE5Y.NS", period="5y", interval="1d", cache_ttl_hours=12)
        assert prov.calls == 1
        assert r_5y_cached.source == "cache:yfinance"


def test_cache_min_rows_and_stale_rejection():
    df_small = generate_synthetic_ohlcv("ROWS.NS", periods=40)
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = MarketDataCache(cache_dir=Path(tmpdir))
        cache.write("ROWS.NS", "1d", df_small, source="mock", period="3mo")

        # min_rows=100 rejects 40-row cache
        res_insufficient, _ = cache.read("ROWS.NS", "1d", ttl_hours=12, min_rows=100)
        assert res_insufficient is None

        # Stale cache rejected when TTL exceeded
        meta_p = cache._meta_path("ROWS.NS", "1d")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["cached_at"] = (datetime.now(tz=IST) - timedelta(hours=30)).isoformat(timespec="seconds")
        meta_p.write_text(json.dumps(meta), encoding="utf-8")
        res_stale, _ = cache.read("ROWS.NS", "1d", ttl_hours=6)
        assert res_stale is None


def test_hand_calculated_portfolio_compounding_weights_and_costs():
    # Construct 5 dates (horizon=2 -> rebalances at idx 0 [exit idx 2] and idx 2 [exit idx 4], non-overlapping)
    dates = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"]).tz_localize(IST)
    cost_pct = 0.0032
    # Period 1 (idx 0): Stock A net +10% (gross +10.32%), Stock B net +10% -> equal-weight net = +10%
    # Period 2 (idx 2): Stock A net -5% (gross -4.68%), Stock B net -5% -> equal-weight net = -5%
    rows = [
        {"timestamp": dates[0], "symbol": "A.NS", "prob_up": 0.7, "target_net_ret_2d": 0.10, "fold_id": 0},
        {"timestamp": dates[0], "symbol": "B.NS", "prob_up": 0.6, "target_net_ret_2d": 0.10, "fold_id": 0},
        # idx 1 should be skipped because horizon=2 (no overlapping capital!)
        {"timestamp": dates[1], "symbol": "A.NS", "prob_up": 0.9, "target_net_ret_2d": 0.50, "fold_id": 0},
        {"timestamp": dates[2], "symbol": "A.NS", "prob_up": 0.7, "target_net_ret_2d": -0.05, "fold_id": 0},
        {"timestamp": dates[2], "symbol": "B.NS", "prob_up": 0.6, "target_net_ret_2d": -0.05, "fold_id": 0},
        # Trailing dates inside fold so Period 2's T+2 exit (dates[4]) is complete
        {"timestamp": dates[3], "symbol": "A.NS", "prob_up": 0.5, "target_net_ret_2d": 0.0, "fold_id": 0},
        {"timestamp": dates[4], "symbol": "A.NS", "prob_up": 0.5, "target_net_ret_2d": 0.0, "fold_id": 0},
    ]
    df = pd.DataFrame(rows)
    sim = simulate_non_overlapping_portfolio(
        df, rank_col="prob_up", horizon=2, top_k=2, label="HandCalc", initial_capital=1_000_000.0, round_trip_cost_pct=cost_pct
    )
    assert sim.rebalance_count == 2
    assert sim.num_trades == 4
    assert sim.profitable_periods == 1
    assert sim.losing_periods == 1

    # Hand-calculated compounding: 1,000,000 * 1.10 * 0.95 = 1,045,000 -> +4.50%
    assert abs(sim.total_return_pct - 4.50) < 0.01
    assert abs(sim.max_drawdown_pct - (-5.0)) < 0.01
    # Costs: 1,000,000 * 0.0032 + 1,100,000 * 0.0032 = 3200 + 3520 = 6720
    assert abs(sim.total_txn_costs_inr - 6720.0) < 0.05
    assert sim.ledger[0].weights == [0.5, 0.5]
    assert sim.ledger[0].equity_after == 1_100_000.0
    assert sim.ledger[1].equity_after == 1_045_000.0


def test_fold_boundary_and_nifty_passive_benchmark_alignment():
    # Verify fold boundaries do not mix and NIFTY passive matches exact price ratio
    dates = pd.date_range("2026-01-01", periods=6, freq="B", tz=IST)
    nifty_df = pd.DataFrame(
        {
            "timestamp": dates,
            "open": [100.0, 102.0, 104.0, 106.0, 108.0, 110.0],
            "high": [101.0, 103.0, 105.0, 107.0, 109.0, 111.0],
            "low": [99.0, 101.0, 103.0, 105.0, 107.0, 109.0],
            "close": [100.0, 102.0, 104.0, 106.0, 108.0, 110.0],
            "volume": [1000] * 6,
            "symbol": ["^NSEI"] * 6,
            "source": ["mock"] * 6,
        }
    )
    test_df = pd.DataFrame({"timestamp": [dates[0], dates[5]], "fold_id": [0, 0]})
    passive_ret = compute_nifty_passive_return(test_df, nifty_df)
    assert abs(passive_ret - 10.0) < 0.01


def test_reproducibility_of_oos_validation():
    stock_dfs = {
        f"R{i}.NS": generate_synthetic_ohlcv(f"R{i}.NS", periods=300, start_price=1000.0 + i * 100)
        for i in range(5)
    }
    sector_map = {s: "Tech" for s in stock_dfs}
    nifty_df = generate_synthetic_ohlcv("^NSEI", periods=300, start_price=22000.0)
    ds = build_multi_stock_dataset(stock_dfs=stock_dfs, sector_map=sector_map, nifty_df=nifty_df)

    rep1 = validate_horizon_oos(ds, horizon=10, nifty_df=nifty_df, n_folds=2)
    rep2 = validate_horizon_oos(ds, horizon=10, nifty_df=nifty_df, n_folds=2)
    assert rep1.top5_sim.total_return_pct == rep2.top5_sim.total_return_pct
    assert rep1.selected_model == rep2.selected_model
    assert rep1.selected_calibrator == rep2.selected_calibrator
