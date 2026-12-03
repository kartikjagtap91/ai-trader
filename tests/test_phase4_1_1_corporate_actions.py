"""Deterministic tests for Phase 4.1.1 Corporate Action & Historical Price Integrity Audit."""

from __future__ import annotations

import pandas as pd
import pytest

from core.data.corporate_actions import (
    CorporateActionEvent,
    CorporateActionRegistry,
    apply_split_bonus_adjustments,
    compute_ca_aware_trade_return,
    compute_total_return_series,
)
from core.data.nse_calendar import NSETradingCalendar, audit_calendar_integrity


def _make_synthetic_ohlcv(
    symbol: str = "SYNTH.NS",
    dates: list[str] | None = None,
    opens: list[float] | None = None,
    closes: list[float] | None = None,
    volumes: list[float] | None = None,
) -> pd.DataFrame:
    dates = dates or ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10"]
    opens = opens or [100.0, 102.0, 51.0, 52.0, 53.0]
    closes = closes or [102.0, 104.0, 52.0, 53.0, 54.0]
    volumes = volumes or [1000.0, 1200.0, 2400.0, 2500.0, 2600.0]
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(dates).tz_localize("Asia/Kolkata"),
            "open": opens,
            "high": [max(o, c) + 1.0 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 1.0 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": volumes,
            "symbol": symbol,
            "source": "synthetic",
            "price_basis": "raw_unadjusted",
        }
    )


def test_2_for_1_stock_split():
    raw = _make_synthetic_ohlcv()
    raw_copy_before = raw.copy(deep=True)
    split_ev = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="split",
        ex_date="2025-01-08",
        numerator=2.0,
        denominator=1.0,
        ratio_or_amount=2.0,
        source="test_exchange",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    res = apply_split_bonus_adjustments(raw, [split_ev])

    # Raw input DataFrame must not be mutated
    pd.testing.assert_frame_equal(raw, raw_copy_before)
    assert len(res.applied_events) == 1
    assert not res.double_adjustment_prevented

    adj = res.adjusted_df
    # Pre-ex-date rows (0, 1) halved; post-ex-date rows (2, 3, 4) unchanged
    assert adj.loc[0, "open"] == pytest.approx(50.0)
    assert adj.loc[0, "close"] == pytest.approx(51.0)
    assert adj.loc[1, "close"] == pytest.approx(52.0)
    assert adj.loc[2, "open"] == pytest.approx(51.0)
    assert adj.loc[2, "close"] == pytest.approx(52.0)


def test_1_for_1_bonus_issue():
    raw = _make_synthetic_ohlcv()
    bonus_ev = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="bonus",
        ex_date="2025-01-08",
        numerator=1.0,
        denominator=1.0,
        source="test_exchange",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    res = apply_split_bonus_adjustments(raw, [bonus_ev])
    assert len(res.applied_events) == 1
    adj = res.adjusted_df
    assert adj.loc[0, "close"] == pytest.approx(51.0)
    assert adj.loc[1, "close"] == pytest.approx(52.0)
    assert adj.loc[0, "volume"] == pytest.approx(2000.0)
    assert adj.loc[2, "close"] == pytest.approx(52.0)


def test_dividend_event_price_vs_total_return():
    raw = _make_synthetic_ohlcv(
        opens=[100.0, 100.0, 95.0, 96.0, 97.0],
        closes=[100.0, 100.0, 95.0, 96.0, 97.0],
        volumes=[1000.0] * 5,
    )
    div_ev = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="dividend",
        ex_date="2025-01-08",
        ratio_or_amount=5.0,
        source="test_exchange",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    tr_df = compute_total_return_series(raw, [div_ev])
    # On ex-date (row 2): close dropped 100 -> 95 (-5% price return), but Rs 5 dividend -> 0% total return
    assert tr_df.loc[2, "price_return"] == pytest.approx(-0.05)
    assert tr_df.loc[2, "dividend_cash"] == pytest.approx(5.0)
    assert tr_df.loc[2, "total_return"] == pytest.approx(0.0)
    assert tr_df.loc[4, "total_return_index"] > tr_df.loc[4, "price_index"]


def test_prevent_double_adjustment():
    raw = _make_synthetic_ohlcv()
    split_ev = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="split",
        ex_date="2025-01-08",
        ratio_or_amount=2.0,
        source="test_exchange",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    first = apply_split_bonus_adjustments(raw, [split_ev])
    second = apply_split_bonus_adjustments(first.adjusted_df, [split_ev])

    assert second.double_adjustment_prevented is True
    assert len(second.applied_events) == 0
    pd.testing.assert_frame_equal(first.adjusted_df, second.adjusted_df)


def test_missing_corporate_action_records():
    raw = _make_synthetic_ohlcv()
    missing_ev = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="split",
        ex_date=None,
        ratio_or_amount=None,
        source="incomplete_feed",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="missing_details",
    )
    reg = CorporateActionRegistry([missing_ev])
    assert reg.events[0].reliability_status == "quarantined"

    res = apply_split_bonus_adjustments(raw, reg.events)
    assert len(res.applied_events) == 0
    assert len(res.quarantined_events) == 1
    assert res.adjusted_df.loc[0, "close"] == pytest.approx(102.0)


def test_conflicting_event_information():
    raw = _make_synthetic_ohlcv()
    ev_a = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="split",
        ex_date="2025-01-08",
        ratio_or_amount=2.0,
        source="provider_a",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    ev_b = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="split",
        ex_date="2025-01-08",
        ratio_or_amount=5.0,
        source="provider_b",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    reg = CorporateActionRegistry([ev_a, ev_b])
    assert len(reg.conflicts) == 1
    assert all(e.reliability_status == "conflicting" for e in reg.events)

    res = apply_split_bonus_adjustments(raw, reg.events)
    assert len(res.applied_events) == 0
    assert len(res.quarantined_events) == 2
    assert res.adjusted_df.loc[0, "close"] == pytest.approx(102.0)


def test_portfolio_return_consistency_around_ex_date():
    # Entry on 2025-01-07 Open = 100 (pre-split), 2:1 split on 2025-01-08, plus Rs 2 dividend on 2025-01-09,
    # Exit on 2025-01-10 Close = 55 (post-split). Adjusted entry Open = 50 -> +10% price return, +4% div = +14% total.
    raw = _make_synthetic_ohlcv(
        dates=["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10"],
        opens=[100.0, 100.0, 50.0, 52.0, 54.0],
        closes=[100.0, 100.0, 52.0, 53.0, 55.0],
        volumes=[1000.0, 1000.0, 2000.0, 2000.0, 2000.0],
    )
    split_ev = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="split",
        ex_date="2025-01-08",
        ratio_or_amount=2.0,
        source="test_exchange",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    div_ev = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="dividend",
        ex_date="2025-01-09",
        ratio_or_amount=2.0,
        source="test_exchange",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    trade = compute_ca_aware_trade_return(
        raw,
        entry_date="2025-01-07",
        exit_date="2025-01-10",
        dividend_events=[div_ev],
        split_bonus_events=[split_ev],
        cost_pct=0.001,
    )
    assert trade["entry_open"] == pytest.approx(50.0)
    assert trade["exit_close"] == pytest.approx(55.0)
    assert trade["price_return"] == pytest.approx(0.10)
    assert trade["dividend_cash"] == pytest.approx(2.0)
    assert trade["total_return_gross"] == pytest.approx(0.14)
    assert trade["total_return_net"] == pytest.approx(0.139)


def test_volume_adjustment_consistency():
    raw = _make_synthetic_ohlcv()
    split_ev = CorporateActionEvent(
        symbol="SYNTH.NS",
        event_type="split",
        ex_date="2025-01-08",
        ratio_or_amount=2.0,
        source="test_exchange",
        retrieved_at="2026-12-03T00:00:00Z",
        reliability_status="verified",
    )
    res = apply_split_bonus_adjustments(raw, [split_ev])
    adj = res.adjusted_df
    # Turnover (close * volume) must be preserved before and after adjustment
    raw_turnover_day0 = raw.loc[0, "close"] * raw.loc[0, "volume"]
    adj_turnover_day0 = adj.loc[0, "close"] * adj.loc[0, "volume"]
    assert adj.loc[0, "volume"] == pytest.approx(2000.0)
    assert adj.loc[1, "volume"] == pytest.approx(2400.0)
    assert adj_turnover_day0 == pytest.approx(raw_turnover_day0)


def test_calendar_missing_session_detection():
    # Calendar has a duplicate, misses 2025-01-08, and includes an unexpected Saturday 2025-01-11
    cal = NSETradingCalendar(
        trading_dates=["2025-01-06", "2025-01-07", "2025-01-07", "2025-01-09", "2025-01-10", "2025-01-11"],
        special_sessions=[],
    )
    audit = audit_calendar_integrity(
        cal,
        reference_dates=["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10"],
        authoritative_sessions=None,
    )
    assert audit["duplicate_dates_count"] == 1
    assert audit["missing_sessions_vs_reference"] == ["2025-01-08"]
    assert audit["unexpected_weekend_sessions"] == ["2025-01-11"]
    assert audit["is_authoritative"] is False
    assert "NOT an authoritative" in audit["limitation_note"]
