"""Standardization and validation for OHLCV market data."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "symbol", "source"]

PRICE_BASIS_YFINANCE_SPLIT = "yfinance_split_adjusted"
PRICE_BASIS_YFINANCE_AUTO = "yfinance_auto_adjusted"
PRICE_BASIS_RAW_UNADJUSTED = "raw_unadjusted"
PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED = "pipeline_split_adjusted"
PRICE_BASIS_UNKNOWN = "unknown"
VALID_PRICE_BASES = {
    PRICE_BASIS_YFINANCE_SPLIT,
    PRICE_BASIS_YFINANCE_AUTO,
    PRICE_BASIS_RAW_UNADJUSTED,
    PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED,
    PRICE_BASIS_UNKNOWN,
}


@dataclass
class ValidationReport:
    symbol: str
    is_valid: bool
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


def _normalize_timestamp_series(ts: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(ts, errors="coerce")
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(IST, ambiguous="NaT", nonexistent="shift_forward")
    return parsed.dt.tz_convert(IST)


def standardize_ohlcv_df(
    df: pd.DataFrame,
    symbol: str,
    source: str,
    deduplicate: bool = True,
    sort_chronologically: bool = True,
    price_basis: Optional[str] = None,
) -> pd.DataFrame:
    """Convert any provider DataFrame into the canonical IST OHLCV schema with persistent price_basis."""
    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS + ["price_basis"])

    work = df.copy()
    attrs = dict(getattr(df, "attrs", {}) or {})
    if "timestamp" not in work.columns:
        # Handle Date/Datetime index or lowercase/uppercase column names
        lower_map = {str(c).lower().strip(): c for c in work.columns}
        if "timestamp" in lower_map:
            work["timestamp"] = work[lower_map["timestamp"]]
        elif "date" in lower_map:
            work["timestamp"] = work[lower_map["date"]]
        elif "datetime" in lower_map:
            work["timestamp"] = work[lower_map["datetime"]]
        else:
            work["timestamp"] = work.index

    col_rename = {}
    for col in work.columns:
        lc = str(col).lower().strip()
        if lc in {"open", "high", "low", "close", "volume"}:
            col_rename[col] = lc
        elif lc in {"adj close", "adj_close", "adjusted_close"}:
            col_rename[col] = "adj_close"
    work = work.rename(columns=col_rename)

    for req in ["open", "high", "low", "close"]:
        if req not in work.columns:
            raise ValueError(f"Missing required OHLC column '{req}' for {symbol} ({source}).")
        work[req] = pd.to_numeric(work[req], errors="coerce")

    if "volume" not in work.columns:
        work["volume"] = np.nan
    else:
        work["volume"] = pd.to_numeric(work["volume"], errors="coerce")

    work["timestamp"] = _normalize_timestamp_series(work["timestamp"])
    work = work.dropna(subset=["timestamp"]).copy()

    work["symbol"] = symbol
    work["source"] = source

    has_explicit_basis = (
        price_basis is not None
        or "price_basis" in work.columns
        or attrs.get("price_basis") in VALID_PRICE_BASES
    )
    if price_basis is not None:
        resolved_basis = price_basis if price_basis in VALID_PRICE_BASES else PRICE_BASIS_UNKNOWN
        work["price_basis"] = resolved_basis
    elif "price_basis" in work.columns:
        work["price_basis"] = (
            work["price_basis"]
            .astype(str)
            .where(work["price_basis"].isin(VALID_PRICE_BASES), PRICE_BASIS_UNKNOWN)
        )
    else:
        attr_basis = attrs.get("price_basis")
        resolved_basis = attr_basis if attr_basis in VALID_PRICE_BASES else PRICE_BASIS_UNKNOWN
        work["price_basis"] = resolved_basis

    keep_cols = REQUIRED_COLUMNS + (["adj_close"] if "adj_close" in work.columns else []) + (["price_basis"] if has_explicit_basis else [])
    work = work[keep_cols]

    if sort_chronologically:
        work = work.sort_values("timestamp", kind="mergesort")
    if deduplicate:
        work = work.drop_duplicates(subset=["timestamp"], keep="last")

    work = work.reset_index(drop=True)
    if "price_basis" in work.columns:
        unique_bases = set(work["price_basis"].dropna().unique().tolist())
    else:
        unique_bases = {PRICE_BASIS_UNKNOWN}
    uniform_basis = next(iter(unique_bases)) if len(unique_bases) == 1 else PRICE_BASIS_UNKNOWN
    work.attrs = {
        **attrs,
        "price_basis": uniform_basis,
        "is_split_adjusted": uniform_basis in {
            PRICE_BASIS_YFINANCE_SPLIT,
            PRICE_BASIS_YFINANCE_AUTO,
            PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED,
        },
        "is_dividend_adjusted": uniform_basis == PRICE_BASIS_YFINANCE_AUTO,
        "has_executable_ohlc": (
            False
            if PRICE_BASIS_YFINANCE_AUTO in unique_bases
            else (True if uniform_basis in {PRICE_BASIS_RAW_UNADJUSTED, PRICE_BASIS_YFINANCE_SPLIT, PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED} else None)
        ),
    }
    return work


def validate_ohlcv(
    df: pd.DataFrame,
    symbol: str,
    interval: str = "1d",
    max_stale_hours: Optional[float] = None,
) -> ValidationReport:
    """Validate standardized or raw OHLCV DataFrame across 10 quality checks."""
    warnings: List[str] = []
    errors: List[str] = []

    if df is None or df.empty:
        return ValidationReport(symbol=symbol, is_valid=False, errors=["DataFrame is empty."])

    # Check required columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return ValidationReport(symbol=symbol, is_valid=False, errors=errors)

    ts = df["timestamp"]
    # 10. Timezone handling
    if not pd.api.types.is_datetime64_any_dtype(ts):
        errors.append("`timestamp` column is not datetime dtype.")
    elif getattr(ts.dt, "tz", None) is None:
        errors.append("`timestamp` column is timezone-naive (expected Asia/Kolkata).")

    # 6. Chronological order
    if not ts.is_monotonic_increasing:
        errors.append("Timestamps are not sorted in chronological order.")

    # 2. Duplicate timestamps
    dup_count = int(ts.duplicated().sum())
    if dup_count > 0:
        errors.append(f"Found {dup_count} duplicate timestamp(s).")

    # Missing OHLC values
    ohlc_na = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())
    if ohlc_na > 0:
        errors.append(f"Found {ohlc_na} candle(s) with missing OHLC values.")

    # 4. Negative or zero prices
    neg_px = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    if neg_px > 0:
        errors.append(f"Found {neg_px} candle(s) with non-positive (<= 0) prices.")

    # 3. Invalid OHLC relationships
    invalid_ohlc = int(
        (
            (df["high"] < df["low"])
            | (df["high"] < df["open"])
            | (df["high"] < df["close"])
            | (df["low"] > df["open"])
            | (df["low"] > df["close"])
        ).sum()
    )
    if invalid_ohlc > 0:
        errors.append(f"Found {invalid_ohlc} candle(s) with invalid OHLC relationships.")

    # 5. Negative or missing volume
    if df["volume"].isna().any():
        na_vol = int(df["volume"].isna().sum())
        warnings.append(f"Missing volume in {na_vol} candle(s).")
    neg_vol = int((df["volume"].dropna() < 0).sum())
    if neg_vol > 0:
        errors.append(f"Found {neg_vol} candle(s) with negative volume.")

    # 7. Extreme price movements (warn only — never auto-delete valid market moves)
    pct_moves = df["close"].pct_change().abs()
    extreme_thresh = 0.25 if interval == "1d" else 0.10
    extreme_cnt = int((pct_moves > extreme_thresh).sum())
    if extreme_cnt > 0:
        warnings.append(
            f"Detected {extreme_cnt} extreme move(s) > {extreme_thresh*100:.0f}% (retained without deletion)."
        )

    # 1. Missing candles (gap check)
    if len(df) >= 3 and pd.api.types.is_datetime64_any_dtype(ts):
        diffs = ts.diff().dropna()
        if interval == "1d":
            # > 5 calendar days suggests a missing trading session beyond a standard weekend/holiday
            gap_cnt = int((diffs > pd.Timedelta(days=5)).sum())
            if gap_cnt > 0:
                warnings.append(f"Detected {gap_cnt} multi-day gap(s) (> 5 days) in daily series.")
        elif interval.endswith("m"):
            step_mins = int(interval[:-1]) if interval[:-1].isdigit() else 15
            # Warn on intraday gaps within same session (> 3x expected bar size and < 12 hours)
            intraday_gaps = int(
                ((diffs > pd.Timedelta(minutes=step_mins * 3)) & (diffs < pd.Timedelta(hours=12))).sum()
            )
            if intraday_gaps > 0:
                warnings.append(f"Detected {intraday_gaps} intraday candle gap(s) for interval {interval}.")

    # 9. Stale data check
    if max_stale_hours is not None and pd.api.types.is_datetime64_any_dtype(ts) and len(ts) > 0:
        latest_ts = ts.iloc[-1]
        now_ist = datetime.now(tz=IST)
        if latest_ts.tzinfo is None:
            latest_ts = latest_ts.replace(tzinfo=IST)
        age_hours = (now_ist - latest_ts.to_pydatetime()).total_seconds() / 3600.0
        if age_hours > max_stale_hours:
            warnings.append(f"Data may be stale: latest candle is {age_hours:.1f}h old (limit {max_stale_hours:.1f}h).")

    return ValidationReport(
        symbol=symbol,
        is_valid=len(errors) == 0,
        warnings=warnings,
        errors=errors,
        stats={
            "rows": len(df),
            "duplicate_timestamps": dup_count,
            "invalid_ohlc": invalid_ohlc,
            "extreme_moves": extreme_cnt,
        },
    )


def check_provider_consistency(
    df_primary: pd.DataFrame,
    df_secondary: pd.DataFrame,
    tolerance_pct: float = 0.015,
) -> List[str]:
    """Compare overlapping timestamps between two providers and report discrepancies (never averages)."""
    if df_primary.empty or df_secondary.empty:
        return []
    merged = pd.merge(
        df_primary[["timestamp", "close"]],
        df_secondary[["timestamp", "close"]],
        on="timestamp",
        suffixes=("_p", "_s"),
    )
    if merged.empty:
        return ["No overlapping timestamps between providers to cross-check."]
    rel_diff = (merged["close_p"] - merged["close_s"]).abs() / merged["close_p"].replace(0, np.nan)
    bad = merged[rel_diff > tolerance_pct]
    if bad.empty:
        return []
    max_diff = float(rel_diff.max() * 100.0)
    return [
        f"Provider discrepancy detected on {len(bad)} candle(s) (max close diff {max_diff:.2f}% > {tolerance_pct*100:.1f}%). Using primary without averaging."
    ]
