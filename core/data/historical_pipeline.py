"""Resumable NSE Historical Data Collection, Raw Preservation & Quality Audit Pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import DATA_DIR
from core.data.data_validator import IST, validate_ohlcv
from core.data.market_data_manager import MarketDataManager
from core.data.nse_calendar import NSETradingCalendar
from core.data.nse_universe_master import filter_by_listing_window

RAW_PARQUET_DIR = DATA_DIR / "raw_parquet"
UNIVERSE_DIR = DATA_DIR / "universe"


@dataclass
class SymbolQualityReport:
    symbol: str
    membership_type: str
    master_status: str
    earliest_date: str
    latest_date: str
    trading_sessions: int
    expected_sessions: int
    missing_sessions: int
    completeness_pct: float
    duplicate_records: int
    invalid_ohlc: int
    zero_volume_days: int
    negative_volume_days: int
    adj_close_available: bool
    extreme_moves_gt_25pct: int
    corporate_action_events: int
    source: str
    retrieved_at: str
    quality_status: str  # ACCEPTED | QUARANTINED | REJECTED
    reason: str = ""


def audit_symbol_quality(
    df: pd.DataFrame,
    symbol: str,
    membership_type: str = "CURRENT_LISTED",
    master_status: str = "ACTIVE",
    calendar: Optional[NSETradingCalendar] = None,
    source: str = "unknown",
    retrieved_at: Optional[str] = None,
    min_sessions: int = 250,
) -> SymbolQualityReport:
    """Compute comprehensive data quality metrics and classify as ACCEPTED / QUARANTINED / REJECTED."""
    ts_now = retrieved_at or datetime.now(tz=IST).isoformat(timespec="seconds")
    if df is None or df.empty:
        return SymbolQualityReport(
            symbol, membership_type, master_status, "N/A", "N/A", 0, 0, 0, 0.0,
            0, 0, 0, 0, False, 0, 0, source, ts_now, "REJECTED", "Empty dataset"
        )

    val = validate_ohlcv(df, symbol=symbol, interval="1d")
    ts_dates = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d")
    earliest = str(ts_dates.iloc[0])
    latest = str(ts_dates.iloc[-1])
    sessions = len(df)

    if calendar is not None:
        cal_window = [d for d in calendar.trading_dates if earliest <= d <= latest]
        expected = len(cal_window)
        missing = len(set(cal_window) - set(ts_dates.tolist()))
    else:
        expected = sessions
        missing = 0

    completeness = round((sessions / expected) * 100.0, 2) if expected > 0 else 0.0
    zero_vol = int((df["volume"].fillna(0) == 0).sum())
    neg_vol = int((df["volume"].dropna() < 0).sum())
    adj_avail = "adj_close" in df.columns and bool(df["adj_close"].notna().any())

    corp_events = 0
    if adj_avail and len(df) >= 2:
        c_ret = df["close"].pct_change()
        a_ret = df["adj_close"].pct_change()
        diff = (a_ret - c_ret).abs()
        corp_events = int((diff > 0.02).sum())

    dup_cnt = int(val.stats.get("duplicate_timestamps", 0))
    inv_ohlc = int(val.stats.get("invalid_ohlc", 0))
    ext_moves = int(val.stats.get("extreme_moves", 0))

    if not val.is_valid or inv_ohlc > 0 or neg_vol > 0:
        q_status = "REJECTED"
        reason = f"Validation errors: {'; '.join(val.errors)}"
    elif sessions < min_sessions:
        q_status = "QUARANTINED"
        reason = f"Insufficient history ({sessions} sessions < {min_sessions})"
    elif completeness < 70.0:
        q_status = "QUARANTINED"
        reason = f"Low calendar completeness ({completeness:.1f}% < 70.0%)"
    elif zero_vol > sessions * 0.25:
        q_status = "QUARANTINED"
        reason = f"Excessive zero-volume days ({zero_vol}/{sessions})"
    else:
        q_status = "ACCEPTED"
        reason = "Passed all quality & calendar completeness checks"

    return SymbolQualityReport(
        symbol=symbol,
        membership_type=membership_type,
        master_status=master_status,
        earliest_date=earliest,
        latest_date=latest,
        trading_sessions=sessions,
        expected_sessions=expected,
        missing_sessions=missing,
        completeness_pct=completeness,
        duplicate_records=dup_cnt,
        invalid_ohlc=inv_ohlc,
        zero_volume_days=zero_vol,
        negative_volume_days=neg_vol,
        adj_close_available=adj_avail,
        extreme_moves_gt_25pct=ext_moves,
        corporate_action_events=corp_events,
        source=source,
        retrieved_at=ts_now,
        quality_status=q_status,
        reason=reason,
    )


def run_resumable_historical_collection(
    master_df: pd.DataFrame,
    period: str = "max",
    max_symbols: Optional[int] = None,
    manager: Optional[MarketDataManager] = None,
    raw_dir: Optional[Path] = None,
    universe_dir: Optional[Path] = None,
    resume: bool = True,
    cache_ttl_hours: float = 24.0,
    min_sessions: int = 250,
) -> tuple[Dict[str, pd.DataFrame], pd.DataFrame, NSETradingCalendar]:
    """Download/resume historical daily data, preserve raw Parquet, validate & emit coverage report."""
    mgr = manager or MarketDataManager()
    r_dir = Path(raw_dir) if raw_dir is not None else RAW_PARQUET_DIR
    u_dir = Path(universe_dir) if universe_dir is not None else UNIVERSE_DIR
    r_dir.mkdir(parents=True, exist_ok=True)
    u_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = u_dir / "download_manifest.json"
    manifest: Dict[str, dict] = {}
    if resume and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    # 1. Fetch NIFTY 50 benchmark first
    nifty_df: Optional[pd.DataFrame] = None
    try:
        n_resp = mgr.get_ohlcv("^NSEI", period=period, interval="1d", cache_ttl_hours=cache_ttl_hours)
        nifty_df = n_resp.df
        nifty_df.to_parquet(r_dir / "_NSEI_1d_raw.parquet", engine="pyarrow", index=False)
    except Exception:
        pass

    target_df = master_df.head(max_symbols) if max_symbols is not None else master_df
    collected: Dict[str, pd.DataFrame] = {}
    meta_map: Dict[str, dict] = {}

    for idx, row in target_df.iterrows():
        ys = str(row["yahoo_symbol"])
        meta_map[ys] = row.to_dict()
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in ys)
        raw_file = r_dir / f"{safe}_1d_raw.parquet"

        # Resumable skip if manifest shows recent ACCEPTED status & raw/cache exists
        m_entry = manifest.get(ys)
        if resume and m_entry and m_entry.get("quality_status") == "ACCEPTED" and raw_file.exists():
            cached_df, _ = mgr.cache.read(ys, interval="1d", ttl_hours=cache_ttl_hours)
            if cached_df is not None and not cached_df.empty:
                collected[ys] = filter_by_listing_window(
                    cached_df,
                    listing_date=row.get("listing_date"),
                    delisting_date=row.get("delisting_date"),
                )
                continue

        try:
            resp = mgr.get_ohlcv(ys, period=period, interval="1d", cache_ttl_hours=cache_ttl_hours, allow_stale_cache=False)
            # Preserve raw un-clipped copy separately
            resp.df.to_parquet(raw_file, engine="pyarrow", index=False)
            # Enforce listing/delisting boundaries in cleaned dataset
            cleaned = filter_by_listing_window(
                resp.df,
                listing_date=row.get("listing_date"),
                delisting_date=row.get("delisting_date"),
            )
            collected[ys] = cleaned
            basis_vals = (
                sorted(set(cleaned["price_basis"].dropna().astype(str).tolist()))
                if "price_basis" in cleaned.columns
                else []
            )
            manifest[ys] = {
                "source": resp.source,
                "price_basis": basis_vals[0] if len(basis_vals) == 1 else ("mixed" if len(basis_vals) > 1 else "unknown"),
                "retrieved_at": datetime.now(tz=IST).isoformat(timespec="seconds"),
                "rows": len(cleaned),
                "quality_status": "PENDING_AUDIT",
            }
        except Exception as exc:
            manifest[ys] = {
                "source": "failed",
                "retrieved_at": datetime.now(tz=IST).isoformat(timespec="seconds"),
                "rows": 0,
                "quality_status": "REJECTED",
                "error": str(exc),
            }

        if len(manifest) % 25 == 0:
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 2. Build validated NSE trading calendar
    calendar, _ = NSETradingCalendar.from_market_data(nifty_df=nifty_df, stock_dfs=collected, persist_dir=u_dir)

    # 3. Audit every symbol against the validated calendar
    reports: List[dict] = []
    accepted_dfs: Dict[str, pd.DataFrame] = {}
    for _, row in target_df.iterrows():
        ys = str(row["yahoo_symbol"])
        m_info = manifest.get(ys, {})
        df_sym = collected.get(ys)
        if df_sym is None:
            rep = SymbolQualityReport(
                symbol=ys,
                membership_type=str(row.get("membership_type", "CURRENT_LISTED")),
                master_status=str(row.get("status", "ACTIVE")),
                earliest_date="N/A",
                latest_date="N/A",
                trading_sessions=0,
                expected_sessions=0,
                missing_sessions=0,
                completeness_pct=0.0,
                duplicate_records=0,
                invalid_ohlc=0,
                zero_volume_days=0,
                negative_volume_days=0,
                adj_close_available=False,
                extreme_moves_gt_25pct=0,
                corporate_action_events=0,
                source=m_info.get("source", "none"),
                retrieved_at=m_info.get("retrieved_at", ""),
                quality_status="REJECTED",
                reason=m_info.get("error", "Download failed"),
            )
        else:
            rep = audit_symbol_quality(
                df=df_sym,
                symbol=ys,
                membership_type=str(row.get("membership_type", "CURRENT_LISTED")),
                master_status=str(row.get("status", "ACTIVE")),
                calendar=calendar,
                source=m_info.get("source", "unknown"),
                retrieved_at=m_info.get("retrieved_at"),
                min_sessions=min_sessions,
            )
            if rep.quality_status == "ACCEPTED":
                accepted_dfs[ys] = df_sym

        manifest[ys] = {**m_info, "quality_status": rep.quality_status}
        reports.append(asdict(rep))

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    coverage_df = pd.DataFrame(reports)
    coverage_df.to_parquet(u_dir / "data_coverage_report.parquet", engine="pyarrow", index=False)
    return accepted_dfs, coverage_df, calendar
