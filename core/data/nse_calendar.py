"""Validated NSE Exchange Trading Calendar with holiday & special-session tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Union

import pandas as pd

from config import DATA_DIR
from core.data.data_validator import IST, standardize_ohlcv_df

CALENDAR_PARQUET = DATA_DIR / "universe" / "nse_trading_calendar.parquet"
CALENDAR_META = DATA_DIR / "universe" / "nse_trading_calendar.meta.json"

SWING_PREDICTION_CUTOFF_TIME = time(9, 15, 0)
MARKET_CLOSE_TIME = time(15, 30, 0)


@dataclass(frozen=True)
class SessionCutoffResult:
    is_valid: bool
    status: str  # "VALID_PRE_OPEN" | "LATE_INVALID"
    timestamp_ist: str
    cutoff_ist: str
    reason: str


@dataclass(frozen=True)
class SwingTradeDatesResult:
    signal_date: str
    entry_date: str
    exit_date: str
    horizon: int
    authority_status: str  # "AUTHORITATIVE" | "NON_AUTHORITATIVE_ESTIMATED"
    is_authoritative: bool
    notes: str = ""


def require_ist_timestamp(ts: Union[datetime, pd.Timestamp, str]) -> datetime:
    """Convert a timezone-aware timestamp to IST; reject naive timestamps explicitly."""
    if isinstance(ts, str):
        parsed = datetime.fromisoformat(ts)
    elif isinstance(ts, pd.Timestamp):
        if ts.tzinfo is None:
            raise ValueError("Naive pandas Timestamp is not allowed; timezone-aware timestamp required.")
        parsed = ts.to_pydatetime()
    elif isinstance(ts, datetime):
        parsed = ts
    else:
        raise TypeError(f"Unsupported timestamp type: {type(ts).__name__}")

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Naive datetime is not allowed; timezone-aware timestamp required.")
    return parsed.astimezone(IST)


def evaluate_swing_prediction_cutoff(
    prediction_ts: Union[datetime, pd.Timestamp, str],
    target_entry_date: Optional[str] = None,
) -> SessionCutoffResult:
    """Verify prediction timestamp is strictly before 09:15:00 IST on target_entry_date (or prediction date)."""
    pred_ist = require_ist_timestamp(prediction_ts)
    cutoff_date = date.fromisoformat(target_entry_date) if target_entry_date else pred_ist.date()
    cutoff_dt = datetime.combine(cutoff_date, SWING_PREDICTION_CUTOFF_TIME, tzinfo=IST)
    is_valid = pred_ist < cutoff_dt
    status = "VALID_PRE_OPEN" if is_valid else "LATE_INVALID"
    reason = (
        f"Prediction at {pred_ist.isoformat()} is strictly before cutoff {cutoff_dt.isoformat()}."
        if is_valid
        else f"Prediction at {pred_ist.isoformat()} is at/after cutoff {cutoff_dt.isoformat()}."
    )
    return SessionCutoffResult(
        is_valid=is_valid,
        status=status,
        timestamp_ist=pred_ist.isoformat(),
        cutoff_ist=cutoff_dt.isoformat(),
        reason=reason,
    )


def is_after_market_close(ts: Union[datetime, pd.Timestamp, str]) -> bool:
    """Return True if timezone-aware timestamp is at or after 15:30:00 IST."""
    ts_ist = require_ist_timestamp(ts)
    return ts_ist.time() >= MARKET_CLOSE_TIME


def is_completed_daily_bar(
    bar_date: Union[str, date],
    as_of_ts: Union[datetime, pd.Timestamp, str],
) -> bool:
    """Return True only if bar_date represents a completed NSE daily session as of as_of_ts."""
    as_of_ist = require_ist_timestamp(as_of_ts)
    b_date = date.fromisoformat(bar_date) if isinstance(bar_date, str) else bar_date
    if b_date < as_of_ist.date():
        return True
    if b_date == as_of_ist.date():
        return as_of_ist.time() >= MARKET_CLOSE_TIME
    return False


def compute_swing_trade_dates(
    signal_date: str,
    horizon: int,
    calendar: Optional["NSETradingCalendar"] = None,
    holidays: Optional[Iterable[str]] = None,
    special_sessions: Optional[Iterable[str]] = None,
    authoritative_future_sessions: Optional[Iterable[str]] = None,
) -> SwingTradeDatesResult:
    """Compute T+1 entry_date and T+H exit_date for Swing trades, flagging non-authoritative estimates."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    sig_dt = date.fromisoformat(signal_date)

    if authoritative_future_sessions is not None:
        auth_sorted = sorted(set(authoritative_future_sessions))
        future_after = [d for d in auth_sorted if d > signal_date]
        if len(future_after) >= horizon:
            return SwingTradeDatesResult(
                signal_date=signal_date,
                entry_date=future_after[0],
                exit_date=future_after[horizon - 1],
                horizon=horizon,
                authority_status="AUTHORITATIVE",
                is_authoritative=True,
                notes="Resolved from provided authoritative exchange session schedule.",
            )

    holiday_set: Set[str] = set(holidays or [])
    special_set: Set[str] = set(special_sessions or [])
    if calendar is not None:
        special_set |= set(calendar.special_sessions)

    collected: List[str] = []
    last_known_dt = sig_dt
    if calendar is not None and calendar.trading_dates:
        known_after = [d for d in calendar.trading_dates if d > signal_date and d not in holiday_set]
        collected.extend(known_after[:horizon])
        last_known_dt = max(sig_dt, date.fromisoformat(calendar.trading_dates[-1]))

    cur = last_known_dt
    while len(collected) < horizon:
        cur = cur + timedelta(days=1)
        cur_str = cur.isoformat()
        if cur_str <= signal_date:
            continue
        if cur_str in holiday_set:
            continue
        if cur.weekday() >= 5 and cur_str not in special_set:
            continue
        collected.append(cur_str)

    return SwingTradeDatesResult(
        signal_date=signal_date,
        entry_date=collected[0],
        exit_date=collected[horizon - 1],
        horizon=horizon,
        authority_status="NON_AUTHORITATIVE_ESTIMATED",
        is_authoritative=False,
        notes=(
            "Estimated forward NSE sessions (weekends & provided holidays skipped); "
            "authoritative future exchange holiday schedule not available."
        ),
    )


@dataclass
class CalendarAuditReport:
    start_date: str
    end_date: str
    total_trading_days: int
    nifty_trading_days: int
    special_weekend_sessions: List[str] = field(default_factory=list)
    inferred_weekday_holidays_count: int = 0
    equity_only_dates_count: int = 0


class NSETradingCalendar:
    """Historical NSE trading calendar validated against NIFTY 50 & equity sessions."""

    def __init__(self, trading_dates: List[str], special_sessions: Optional[List[str]] = None):
        self.input_duplicate_count: int = len(trading_dates) - len(set(trading_dates))
        self.trading_dates: List[str] = sorted(set(trading_dates))
        self._pos: Dict[str, int] = {d: i for i, d in enumerate(self.trading_dates)}
        self.special_sessions: List[str] = sorted(set(special_sessions or []))

    @classmethod
    def from_market_data(
        cls,
        nifty_df: Optional[pd.DataFrame],
        stock_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        persist_dir: Optional[Path] = None,
    ) -> tuple["NSETradingCalendar", CalendarAuditReport]:
        """Construct & validate calendar from NIFTY 50 + equity histories."""
        nifty_dates: set = set()
        if nifty_df is not None and not nifty_df.empty:
            n_std = (
                standardize_ohlcv_df(nifty_df, "^NSEI", "nifty")
                if "timestamp" not in nifty_df.columns
                else nifty_df
            )
            nifty_dates = set(pd.to_datetime(n_std["timestamp"]).dt.strftime("%Y-%m-%d").tolist())

        equity_dates: set = set()
        if stock_dfs:
            for sym, df in stock_dfs.items():
                if sym.startswith("^") or df is None or df.empty:
                    continue
                s_std = (
                    standardize_ohlcv_df(df, sym, "equity")
                    if "timestamp" not in df.columns
                    else df
                )
                equity_dates.update(pd.to_datetime(s_std["timestamp"]).dt.strftime("%Y-%m-%d").tolist())

        all_dates = sorted(nifty_dates | equity_dates)
        if not all_dates:
            raise ValueError("Cannot build NSETradingCalendar from empty NIFTY and stock datasets.")

        # Detect special weekend trading sessions (e.g., Muhurat trading)
        dt_index = pd.to_datetime(all_dates)
        special_weekend = [d for d, ts in zip(all_dates, dt_index) if ts.weekday() >= 5]

        # Count inferred weekday exchange holidays between start and end
        all_bdays = set(pd.bdate_range(start=all_dates[0], end=all_dates[-1]).strftime("%Y-%m-%d").tolist())
        inferred_holidays = len(all_bdays - set(all_dates))
        eq_only = len(equity_dates - nifty_dates) if nifty_dates else 0

        cal = cls(trading_dates=all_dates, special_sessions=special_weekend)
        audit = CalendarAuditReport(
            start_date=all_dates[0],
            end_date=all_dates[-1],
            total_trading_days=len(all_dates),
            nifty_trading_days=len(nifty_dates),
            special_weekend_sessions=special_weekend,
            inferred_weekday_holidays_count=inferred_holidays,
            equity_only_dates_count=eq_only,
        )

        if persist_dir is not None:
            persist_dir.mkdir(parents=True, exist_ok=True)
            cal_df = pd.DataFrame(
                {
                    "date_str": all_dates,
                    "in_nifty": [d in nifty_dates for d in all_dates],
                    "is_special_weekend": [d in set(special_weekend) for d in all_dates],
                }
            )
            cal_df.to_parquet(persist_dir / "nse_trading_calendar.parquet", engine="pyarrow", index=False)
            meta = {
                "start_date": audit.start_date,
                "end_date": audit.end_date,
                "total_trading_days": audit.total_trading_days,
                "nifty_trading_days": audit.nifty_trading_days,
                "special_weekend_sessions": audit.special_weekend_sessions,
                "inferred_weekday_holidays_count": audit.inferred_weekday_holidays_count,
                "equity_only_dates_count": audit.equity_only_dates_count,
                "generated_at": datetime.now(tz=IST).isoformat(timespec="seconds"),
            }
            (persist_dir / "nse_trading_calendar.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return cal, audit

    def to_date_strings(self) -> List[str]:
        return list(self.trading_dates)

    def is_trading_day(self, date_str: str) -> bool:
        return date_str in self._pos

    def offset_trading_day(self, date_str: str, offset: int) -> Optional[str]:
        idx = self._pos.get(date_str)
        if idx is None:
            return None
        target = idx + offset
        if 0 <= target < len(self.trading_dates):
            return self.trading_dates[target]
        return None

    def next_trading_day(self, date_str: str) -> Optional[str]:
        return self.offset_trading_day(date_str, 1)


def audit_calendar_integrity(
    calendar: NSETradingCalendar,
    reference_dates: Optional[Iterable[str]] = None,
    authoritative_sessions: Optional[Iterable[str]] = None,
    known_special_sessions: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Audit an NSETradingCalendar for duplicates, missing sessions, holidays, and weekend sessions."""
    raw_dates = list(calendar.trading_dates)
    unique_dates = set(raw_dates)
    duplicate_count = max(len(raw_dates) - len(unique_dates), int(getattr(calendar, "input_duplicate_count", 0)))
    is_sorted = raw_dates == sorted(raw_dates)

    special_set = set(known_special_sessions or calendar.special_sessions or [])
    weekend_sessions: List[str] = []
    unexpected_weekend_sessions: List[str] = []
    for d in sorted(unique_dates):
        wd = pd.Timestamp(d).weekday()
        if wd >= 5:
            weekend_sessions.append(d)
            if d not in special_set:
                unexpected_weekend_sessions.append(d)

    start_dt = pd.Timestamp(min(unique_dates)) if unique_dates else None
    end_dt = pd.Timestamp(max(unique_dates)) if unique_dates else None
    weekday_holidays: List[str] = []
    if start_dt is not None and end_dt is not None:
        all_bdays = {d.strftime("%Y-%m-%d") for d in pd.bdate_range(start_dt, end_dt)}
        weekday_holidays = sorted(all_bdays - unique_dates)

    ref_set = set(reference_dates) if reference_dates is not None else set()
    missing_from_calendar = sorted(ref_set - unique_dates) if ref_set else []

    auth_set = set(authoritative_sessions) if authoritative_sessions is not None else None
    missing_vs_authoritative = sorted(auth_set - unique_dates) if auth_set is not None else []
    extra_vs_authoritative = sorted(unique_dates - auth_set) if auth_set is not None else []

    is_authoritative = auth_set is not None
    limitation_note = (
        "Compared against provided authoritative NSE session records."
        if is_authoritative
        else "Inferred from historical price series (^NSEI and liquid equities); NOT an authoritative NSE exchange holiday master."
    )

    return {
        "start_date": min(unique_dates) if unique_dates else None,
        "end_date": max(unique_dates) if unique_dates else None,
        "total_trading_days": len(unique_dates),
        "duplicate_dates_count": duplicate_count,
        "is_chronologically_sorted": is_sorted,
        "weekend_sessions": weekend_sessions,
        "known_special_sessions": sorted(special_set & unique_dates),
        "unexpected_weekend_sessions": unexpected_weekend_sessions,
        "weekday_holidays_count": len(weekday_holidays),
        "weekday_holidays_sample": weekday_holidays[:20],
        "missing_sessions_vs_reference": missing_from_calendar,
        "missing_sessions_vs_authoritative": missing_vs_authoritative,
        "extra_sessions_vs_authoritative": extra_vs_authoritative,
        "is_authoritative": is_authoritative,
        "limitation_note": limitation_note,
    }

