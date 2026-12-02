"""Validated NSE Exchange Trading Calendar with holiday & special-session tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from config import DATA_DIR
from core.data.data_validator import IST, standardize_ohlcv_df

CALENDAR_PARQUET = DATA_DIR / "universe" / "nse_trading_calendar.parquet"
CALENDAR_META = DATA_DIR / "universe" / "nse_trading_calendar.meta.json"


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
