"""Deterministic tests for Phase 4.1.1.3: Dividend Accounting & Price-Return Consistency."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.backtester import run_backtest
from core.data.corporate_actions import CorporateActionEvent, compute_ca_aware_trade_return
from core.data.data_validator import PRICE_BASIS_YFINANCE_AUTO, PRICE_BASIS_YFINANCE_SPLIT
from core.ml.dataset_builder import compute_stock_features


def _make_dividend_ohlcv(
    n_days: int = 80,
    ex_idx: int = 70,
    div_amt: float = 5.0,
    price_basis: str = PRICE_BASIS_YFINANCE_SPLIT,
) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=n_days, tz="Asia/Kolkata")
    opens = [100.0] * n_days
    closes = [100.0] * n_days
    adj_closes = [95.0] * n_days
    # On ex-date (ex_idx), stock opens & closes at 95.0 (Rs 5 dividend drop); adj_close stays continuous at 95.0
    for i in range(ex_idx, n_days):
        opens[i] = 95.0
        closes[i] = 95.0
        adj_closes[i] = 95.0
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": opens,
            "high": [p + 1.0 for p in opens],
            "low": [p - 1.0 for p in closes],
            "close": closes,
            "adj_close": adj_closes,
            "volume": [100_000.0] * n_days,
            "symbol": "DIV.NS",
            "source": "yfinance",
            "price_basis": price_basis,
        }
    )


def _verified_div(ex_date: str, amount: float = 5.0) -> CorporateActionEvent:
    return CorporateActionEvent(
        symbol="DIV.NS",
        event_type="dividend",
        ex_date=ex_date,
        ratio_or_amount=amount,
        source="yfinance.actions",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )


def test_existing_price_return_remains_unchanged():
    df = _make_dividend_ohlcv()
    dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()
    res = compute_ca_aware_trade_return(
        df,
        entry_date=dates[69],
        exit_date=dates[71],
        dividend_events=[_verified_div(dates[70], 5.0)],
        cost_pct=0.002,
    )
    assert res["price_return"] == pytest.approx((95.0 / 100.0) - 1.0)
    assert res["price_return_net"] == pytest.approx(((95.0 / 100.0) - 1.0) - 0.002)


def test_dividend_cashflow_and_total_return_combined_correctly():
    df = _make_dividend_ohlcv()
    dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()
    res = compute_ca_aware_trade_return(
        df,
        entry_date=dates[69],
        exit_date=dates[71],
        dividend_events=[_verified_div(dates[70], 5.0)],
        cost_pct=0.002,
    )
    assert res["total_return_status"] == "available"
    assert res["dividend_cash"] == pytest.approx(5.0)
    assert res["dividend_return"] == pytest.approx(0.05)
    assert res["total_return_gross"] == pytest.approx(0.0)
    assert res["total_return_net"] == pytest.approx(-0.002)


def test_dividend_entitlement_trade_timing_rules():
    df = _make_dividend_ohlcv()
    dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()
    ex_date = dates[70]
    div_ev = _verified_div(ex_date, 5.0)

    # Buying AT Open on ex_date (entry_date == ex_date) is buying ex-dividend -> NOT entitled
    buy_on_ex = compute_ca_aware_trade_return(df, entry_date=ex_date, exit_date=dates[72], dividend_events=[div_ev])
    assert buy_on_ex["dividend_cash"] == pytest.approx(0.0)
    assert buy_on_ex["total_return_gross"] == pytest.approx(buy_on_ex["price_return"])

    # Buying BEFORE ex_date and selling AT Close on ex_date (entry_date < ex_date == exit_date) -> ENTITLED
    sell_on_ex = compute_ca_aware_trade_return(df, entry_date=dates[69], exit_date=ex_date, dividend_events=[div_ev])
    assert sell_on_ex["dividend_cash"] == pytest.approx(5.0)
    assert sell_on_ex["total_return_gross"] == pytest.approx(0.0)


def test_missing_and_unverified_dividend_data_not_silently_zero():
    df = _make_dividend_ohlcv()
    dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()

    # None means missing dividend feed -> must NOT silently return 0.0
    missing_res = compute_ca_aware_trade_return(df, entry_date=dates[69], exit_date=dates[71], dividend_events=None)
    assert missing_res["total_return_status"] == "unavailable_missing_dividend_data"
    assert np.isnan(missing_res["dividend_cash"])
    assert np.isnan(missing_res["total_return_gross"])
    assert np.isnan(missing_res["total_return_net"])
    assert len(missing_res["warnings"]) >= 1

    # Unverified dividend in window -> unavailable
    unverified_div = CorporateActionEvent(
        symbol="DIV.NS",
        event_type="dividend",
        ex_date=dates[70],
        ratio_or_amount=5.0,
        source="unverified_feed",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="inferred_unverified",
    )
    unver_res = compute_ca_aware_trade_return(df, entry_date=dates[69], exit_date=dates[71], dividend_events=[unverified_div])
    assert unver_res["total_return_status"] == "unavailable_unverified_dividend"
    assert np.isnan(unver_res["total_return_net"])

    # Already dividend-adjusted OHLC -> refuse to mix additive dividend cashflow
    auto_df = _make_dividend_ohlcv(price_basis=PRICE_BASIS_YFINANCE_AUTO)
    auto_res = compute_ca_aware_trade_return(
        auto_df, entry_date=dates[69], exit_date=dates[71], dividend_events=[_verified_div(dates[70], 5.0)]
    )
    assert auto_res["total_return_status"] == "unavailable_dividend_adjusted_ohlc"
    assert np.isnan(auto_res["total_return_net"])


def test_adj_close_not_substituted_for_executable_ohlc():
    df = _make_dividend_ohlcv()
    dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()
    res = compute_ca_aware_trade_return(
        df,
        entry_date=dates[69],
        exit_date=dates[71],
        dividend_events=[_verified_div(dates[70], 5.0)],
    )
    # Executable prices use open/close (100 -> 95 = -5%), while adj_close_return is reported separately (95 -> 95 = 0%)
    assert res["entry_open"] == pytest.approx(100.0)
    assert res["exit_close"] == pytest.approx(95.0)
    assert res["price_return"] == pytest.approx(-0.05)
    assert res["adj_close_return"] == pytest.approx(0.0)


def test_existing_ml_target_and_backtest_conventions_unchanged():
    df = _make_dividend_ohlcv(n_days=90, ex_idx=70)
    dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").tolist()

    # ML targets continue using executable open -> close price return (not adj_close)
    feat = compute_stock_features(df, symbol="DIV.NS", round_trip_cost_pct=0.0032, exchange_dates=dates)
    expected_ret = (95.0 / 100.0) - 1.0 - 0.0032
    assert feat.loc[68, "target_net_ret_3d"] == pytest.approx(expected_ret)

    # Backtester normalizes strictly to Open/High/Low/Close/Volume (ignoring adj_close)
    bt = run_backtest("DIV.NS", df)
    assert bt.execution_mode == "next_open"
