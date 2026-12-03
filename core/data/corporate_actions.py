"""Corporate action registry, price adjustment audit, and total-return accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.data.data_validator import (
    PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED,
    PRICE_BASIS_RAW_UNADJUSTED,
    PRICE_BASIS_UNKNOWN,
    PRICE_BASIS_YFINANCE_AUTO,
    PRICE_BASIS_YFINANCE_SPLIT,
)
from core.data.nse_universe_master import KNOWN_NSE_CORPORATE_EVENTS

VALID_EVENT_TYPES = {
    "split",
    "bonus",
    "rights",
    "dividend",
    "merger",
    "demerger",
    "symbol_change",
    "other",
}

VALID_RELIABILITY_STATUSES = {
    "verified",
    "inferred_unverified",
    "conflicting",
    "quarantined",
    "missing_details",
}


@dataclass
class CorporateActionEvent:
    symbol: str
    event_type: str
    ex_date: Optional[str]
    source: str
    retrieved_at: str
    reliability_status: str
    company_name: Optional[str] = None
    isin: Optional[str] = None
    announcement_date: Optional[str] = None
    record_date: Optional[str] = None
    ratio_or_amount: Optional[float] = None
    numerator: Optional[float] = None
    denominator: Optional[float] = None
    notes: str = ""

    def __post_init__(self) -> None:
        self.event_type = str(self.event_type).lower().strip()
        if self.event_type not in VALID_EVENT_TYPES:
            self.event_type = "other"
        if self.reliability_status not in VALID_RELIABILITY_STATUSES:
            self.reliability_status = "quarantined"

    def share_multiplier(self) -> Optional[float]:
        """Return the share count multiplier (new_shares / old_shares) for split/bonus."""
        if self.event_type == "split":
            if self.numerator is not None and self.denominator is not None and self.denominator > 0:
                return float(self.numerator) / float(self.denominator)
            if self.ratio_or_amount is not None and self.ratio_or_amount > 0:
                return float(self.ratio_or_amount)
            return None
        if self.event_type == "bonus":
            if self.numerator is not None and self.denominator is not None and self.denominator > 0:
                # 1:1 bonus means 1 new share per 1 existing share -> 2.0x total shares
                return (float(self.numerator) + float(self.denominator)) / float(self.denominator)
            if self.ratio_or_amount is not None and self.ratio_or_amount > 0:
                return float(self.ratio_or_amount)
            return None
        return None


@dataclass
class AdjustmentResult:
    adjusted_df: pd.DataFrame
    applied_events: List[CorporateActionEvent] = field(default_factory=list)
    quarantined_events: List[CorporateActionEvent] = field(default_factory=list)
    double_adjustment_prevented: bool = False
    warnings: List[str] = field(default_factory=list)
    adjustment_status: str = "no_events"


@dataclass(frozen=True)
class QuarantinedJumpEvent:
    """Auditable record of a price discontinuity quarantined from ML target windows."""

    symbol: str
    event_date: str
    reason: str
    verification_status: str
    source: str = ""
    overnight_return: Optional[float] = None
    evidence: str = ""


class CorporateActionRegistry:
    """In-memory and cacheable registry of corporate actions with conflict detection."""

    def __init__(self, events: Optional[Iterable[CorporateActionEvent]] = None) -> None:
        self.events: List[CorporateActionEvent] = []
        self.conflicts: List[Dict[str, Any]] = []
        if events:
            self.register_events(events)

    def register_events(self, events: Iterable[CorporateActionEvent]) -> None:
        self.events.extend(events)
        self.detect_conflicts()

    @classmethod
    def from_known_nse_events(cls) -> "CorporateActionRegistry":
        now_iso = datetime.now(timezone.utc).isoformat()
        loaded: List[CorporateActionEvent] = []
        for row in KNOWN_NSE_CORPORATE_EVENTS:
            raw_type = str(row.get("event", "other")).lower()
            if "merger" in raw_type:
                ev_type = "merger"
            elif "symbol" in raw_type:
                ev_type = "symbol_change"
            else:
                ev_type = "other"
            loaded.append(
                CorporateActionEvent(
                    symbol=str(row["symbol"]),
                    company_name=None,
                    isin=None,
                    event_type=ev_type,
                    announcement_date=None,
                    ex_date=str(row["effective_date"]) if row.get("effective_date") else None,
                    record_date=None,
                    ratio_or_amount=None,
                    source="nse_universe_master.KNOWN_NSE_CORPORATE_EVENTS",
                    retrieved_at=now_iso,
                    reliability_status="missing_details",
                    notes=str(row.get("details", "")),
                )
            )
        return cls(loaded)

    def fetch_yfinance_actions(self, symbol: str) -> List[CorporateActionEvent]:
        """Fetch Dividends and Stock Splits from Yahoo Finance .actions without inventing fields."""
        import yfinance as yf

        now_iso = datetime.now(timezone.utc).isoformat()
        ticker = yf.Ticker(symbol)
        actions = ticker.actions
        if actions is None or actions.empty:
            return []

        fetched: List[CorporateActionEvent] = []
        for idx, row in actions.iterrows():
            ex_date = pd.Timestamp(idx).tz_localize(None).strftime("%Y-%m-%d")
            div_val = float(row.get("Dividends", 0.0) or 0.0)
            split_val = float(row.get("Stock Splits", 0.0) or 0.0)
            if div_val > 0.0:
                fetched.append(
                    CorporateActionEvent(
                        symbol=symbol,
                        event_type="dividend",
                        ex_date=ex_date,
                        ratio_or_amount=div_val,
                        source="yfinance.actions",
                        retrieved_at=now_iso,
                        reliability_status="verified",
                        notes="Cash dividend per share from Yahoo Finance .actions",
                    )
                )
            if split_val > 0.0:
                fetched.append(
                    CorporateActionEvent(
                        symbol=symbol,
                        event_type="split",
                        ex_date=ex_date,
                        ratio_or_amount=split_val,
                        source="yfinance.actions",
                        retrieved_at=now_iso,
                        reliability_status="verified",
                        notes="Split/bonus share multiplier from Yahoo Finance .actions",
                    )
                )
        if fetched:
            self.register_events(fetched)
        return fetched

    def detect_conflicts(self) -> List[Dict[str, Any]]:
        """Flag conflicting or incomplete events rather than auto-modifying prices."""
        self.conflicts = []
        grouped: Dict[Tuple[str, Optional[str], str], List[CorporateActionEvent]] = {}
        for ev in self.events:
            if ev.ex_date is None or str(ev.ex_date).strip() == "":
                ev.reliability_status = "quarantined"
                if "missing ex_date" not in ev.notes:
                    ev.notes = (ev.notes + "; quarantined: missing ex_date").strip("; ")
                continue
            if ev.event_type in {"split", "bonus", "dividend"} and (
                ev.share_multiplier() is None if ev.event_type in {"split", "bonus"} else (ev.ratio_or_amount is None or ev.ratio_or_amount <= 0)
            ):
                ev.reliability_status = "missing_details"
            key_type = "split_or_bonus" if ev.event_type in {"split", "bonus"} else ev.event_type
            grouped.setdefault((ev.symbol, ev.ex_date, key_type), []).append(ev)

        for (sym, ex_date, key_type), group in grouped.items():
            if len(group) <= 1:
                continue
            vals = []
            for ev in group:
                val = ev.share_multiplier() if ev.event_type in {"split", "bonus"} else ev.ratio_or_amount
                if val is not None:
                    vals.append(round(float(val), 6))
            if len(set(vals)) > 1:
                for ev in group:
                    ev.reliability_status = "conflicting"
                    if "conflicting ratio/amount" not in ev.notes:
                        ev.notes = (ev.notes + "; conflicting ratio/amount across sources").strip("; ")
                self.conflicts.append(
                    {
                        "symbol": sym,
                        "ex_date": ex_date,
                        "event_type": key_type,
                        "values": sorted(set(vals)),
                        "sources": [ev.source for ev in group],
                    }
                )
        return self.conflicts

    def get_events(self, symbol: Optional[str] = None) -> List[CorporateActionEvent]:
        if symbol is None:
            return list(self.events)
        return [e for e in self.events if e.symbol == symbol]

    def to_dataframe(self) -> pd.DataFrame:
        if not self.events:
            return pd.DataFrame(columns=list(CorporateActionEvent.__dataclass_fields__.keys()))
        return pd.DataFrame([asdict(e) for e in self.events])


def inspect_price_adjustment_state(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspect whether an OHLCV DataFrame is raw, split-adjusted, or dividend-adjusted."""
    attrs = getattr(df, "attrs", {}) or {}
    if "price_basis" in df.columns and not df.empty:
        unique_bases = sorted(set(df["price_basis"].dropna().astype(str).tolist()))
        price_basis = unique_bases[0] if len(unique_bases) == 1 else ("mixed" if len(unique_bases) > 1 else PRICE_BASIS_UNKNOWN)
    else:
        price_basis = str(attrs.get("price_basis", PRICE_BASIS_UNKNOWN))

    already_split = bool(attrs.get("is_split_adjusted", False)) or price_basis in {
        PRICE_BASIS_YFINANCE_SPLIT,
        PRICE_BASIS_YFINANCE_AUTO,
        PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED,
    }
    already_div = bool(attrs.get("is_dividend_adjusted", False)) or price_basis == PRICE_BASIS_YFINANCE_AUTO

    has_adj_close = "adj_close" in df.columns and df["adj_close"].notna().any()
    adj_diff_days = 0
    max_adj_gap = 0.0
    if has_adj_close and "close" in df.columns:
        valid = df[["close", "adj_close"]].dropna()
        valid = valid[valid["close"] > 0]
        if not valid.empty:
            ratio_diff = (valid["adj_close"] / valid["close"] - 1.0).abs()
            adj_diff_days = int((ratio_diff > 0.005).sum())
            max_adj_gap = float(ratio_diff.max())

    return {
        "price_basis": price_basis,
        "is_split_adjusted_flag": already_split,
        "is_bonus_adjusted_flag": bool(attrs.get("is_bonus_adjusted", False)) or price_basis == PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED,
        "is_dividend_adjusted_flag": already_div,
        "has_executable_ohlc": False if price_basis == PRICE_BASIS_YFINANCE_AUTO else (True if price_basis != PRICE_BASIS_UNKNOWN and price_basis != "mixed" else None),
        "has_adj_close": bool(has_adj_close),
        "adj_close_diff_days": adj_diff_days,
        "max_adj_close_gap_pct": round(max_adj_gap * 100.0, 4),
    }


def apply_split_bonus_adjustments(
    raw_df: pd.DataFrame,
    events: Sequence[CorporateActionEvent],
    allow_already_adjusted: bool = False,
) -> AdjustmentResult:
    """Reproducibly apply verified split/bonus adjustments to OHLC and volume without mutating raw_df."""
    if raw_df is None or raw_df.empty:
        return AdjustmentResult(adjusted_df=raw_df.copy() if raw_df is not None else pd.DataFrame(), adjustment_status="empty")

    work = raw_df.copy()
    attrs = dict(getattr(raw_df, "attrs", {}) or {})

    if "price_basis" in work.columns:
        unique_bases = set(work["price_basis"].dropna().astype(str).tolist())
    elif attrs.get("price_basis"):
        unique_bases = {str(attrs["price_basis"])}
    else:
        unique_bases = {PRICE_BASIS_UNKNOWN}

    already_split_bases = {
        PRICE_BASIS_YFINANCE_SPLIT,
        PRICE_BASIS_YFINANCE_AUTO,
        PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED,
    }
    if not allow_already_adjusted:
        if (attrs.get("is_split_adjusted") or attrs.get("is_bonus_adjusted")) or any(
            b in already_split_bases for b in unique_bases
        ):
            work.attrs = attrs
            return AdjustmentResult(
                adjusted_df=work,
                double_adjustment_prevented=True,
                warnings=[
                    f"Input series is already split/bonus-adjusted (price_basis={sorted(unique_bases)}); "
                    "refused to prevent double adjustment."
                ],
                adjustment_status="refused_already_adjusted",
            )
        if unique_bases != {PRICE_BASIS_RAW_UNADJUSTED}:
            work.attrs = attrs
            return AdjustmentResult(
                adjusted_df=work,
                double_adjustment_prevented=False,
                warnings=[
                    f"Input series has non-raw/unknown provenance (price_basis={sorted(unique_bases)}); "
                    "refused split/bonus adjustment."
                ],
                adjustment_status="refused_unknown_provenance",
            )

    ts_dates = pd.to_datetime(work["timestamp"]).dt.tz_localize(None).dt.normalize()
    applied: List[CorporateActionEvent] = []
    quarantined: List[CorporateActionEvent] = []
    warnings: List[str] = []

    relevant = [e for e in events if e.event_type in {"split", "bonus"}]
    relevant.sort(key=lambda e: str(e.ex_date or ""))

    for ev in relevant:
        if ev.reliability_status != "verified":
            quarantined.append(ev)
            warnings.append(f"Skipped {ev.symbol} {ev.event_type} on {ev.ex_date}: status={ev.reliability_status}")
            continue
        mult = ev.share_multiplier()
        if mult is None or mult <= 0 or not ev.ex_date:
            quarantined.append(ev)
            warnings.append(f"Skipped {ev.symbol} {ev.event_type} on {ev.ex_date}: invalid multiplier or ex_date")
            continue

        ex_dt = pd.Timestamp(ev.ex_date).tz_localize(None).normalize()
        pre_mask = ts_dates < ex_dt
        if pre_mask.any():
            for col in ("open", "high", "low", "close"):
                if col in work.columns:
                    work.loc[pre_mask, col] = work.loc[pre_mask, col].astype(float) / mult
            if "volume" in work.columns:
                work.loc[pre_mask, "volume"] = work.loc[pre_mask, "volume"].astype(float) * mult
        applied.append(ev)

    new_basis = PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED if applied else (
        next(iter(unique_bases)) if len(unique_bases) == 1 else PRICE_BASIS_UNKNOWN
    )
    if applied:
        work["price_basis"] = PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED

    work.attrs = {
        **attrs,
        "raw_preserved": True,
        "price_basis": new_basis,
        "is_split_adjusted": True if applied or attrs.get("is_split_adjusted") else False,
        "is_bonus_adjusted": True if any(e.event_type == "bonus" for e in applied) or attrs.get("is_bonus_adjusted") else False,
        "is_dividend_adjusted": bool(attrs.get("is_dividend_adjusted", False)),
    }
    status = "applied" if applied else ("quarantined_all" if quarantined else "no_applicable_events")
    return AdjustmentResult(
        adjusted_df=work,
        applied_events=applied,
        quarantined_events=quarantined,
        double_adjustment_prevented=False,
        warnings=warnings,
        adjustment_status=status,
    )


def compute_total_return_series(
    price_df: pd.DataFrame,
    dividend_events: Sequence[CorporateActionEvent],
) -> pd.DataFrame:
    """Compute separate price-return and dividend-inclusive total-return series from split-adjusted prices."""
    work = price_df.copy().sort_values("timestamp").reset_index(drop=True)
    work["trade_date"] = pd.to_datetime(work["timestamp"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")

    div_map: Dict[str, float] = {}
    for ev in dividend_events:
        if ev.event_type == "dividend" and ev.reliability_status == "verified" and ev.ex_date and ev.ratio_or_amount:
            div_map[ev.ex_date] = div_map.get(ev.ex_date, 0.0) + float(ev.ratio_or_amount)

    work["dividend_cash"] = work["trade_date"].map(lambda d: div_map.get(d, 0.0)).astype(float)
    prev_close = work["close"].shift(1)
    work["price_return"] = (work["close"] / prev_close) - 1.0
    work["total_return"] = ((work["close"] + work["dividend_cash"]) / prev_close) - 1.0
    work.loc[0, ["price_return", "total_return"]] = 0.0
    work["price_index"] = (1.0 + work["price_return"]).cumprod()
    work["total_return_index"] = (1.0 + work["total_return"]).cumprod()
    return work


def compute_ca_aware_trade_return(
    price_df: pd.DataFrame,
    entry_date: str,
    exit_date: str,
    dividend_events: Optional[Sequence[CorporateActionEvent]] = None,
    split_bonus_events: Optional[Sequence[CorporateActionEvent]] = None,
    cost_pct: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate T+1 Open -> T+H Close price return separately from dividend-entitled total return.

    Entitlement rule: buying at entry_date Open and exiting at exit_date Close entitles
    the holder to dividends whose ex_date falls strictly after entry_date and on/before
    exit_date (entry_date < ex_date <= exit_date), i.e., held overnight into ex_date.
    """
    adj_df = price_df
    if split_bonus_events:
        adj_df = apply_split_bonus_adjustments(price_df, split_bonus_events).adjusted_df

    work = adj_df.copy()
    work["trade_date"] = pd.to_datetime(work["timestamp"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
    entry_rows = work[work["trade_date"] == entry_date]
    exit_rows = work[work["trade_date"] == exit_date]
    if entry_rows.empty or exit_rows.empty:
        raise ValueError(f"Missing entry_date={entry_date} or exit_date={exit_date} in price_df")

    entry_open = float(entry_rows.iloc[0]["open"])
    exit_close = float(exit_rows.iloc[0]["close"])
    price_ret = (exit_close / entry_open) - 1.0

    adj_close_ret = np.nan
    if (
        "adj_close" in work.columns
        and pd.notna(entry_rows.iloc[0]["adj_close"])
        and pd.notna(exit_rows.iloc[0]["adj_close"])
        and float(entry_rows.iloc[0]["adj_close"]) > 0
    ):
        adj_close_ret = (float(exit_rows.iloc[0]["adj_close"]) / float(entry_rows.iloc[0]["adj_close"])) - 1.0

    price_state = inspect_price_adjustment_state(adj_df)
    warnings_list: List[str] = []

    if price_state["is_dividend_adjusted_flag"]:
        warnings_list.append(
            "OHLC series is already dividend-adjusted (yfinance_auto_adjusted); "
            "executable price return and additive dividend total return are unavailable."
        )
        return {
            "entry_open": entry_open,
            "exit_close": exit_close,
            "dividend_cash": np.nan,
            "price_return": price_ret,
            "dividend_return": np.nan,
            "total_return_gross": np.nan,
            "price_return_net": price_ret - cost_pct,
            "total_return_net": np.nan,
            "adj_close_return": adj_close_ret,
            "price_basis": price_state["price_basis"],
            "total_return_status": "unavailable_dividend_adjusted_ohlc",
            "warnings": warnings_list,
        }

    if dividend_events is None:
        warnings_list.append(
            "Dividend event data is missing (None); total return marked unavailable rather than assuming zero."
        )
        return {
            "entry_open": entry_open,
            "exit_close": exit_close,
            "dividend_cash": np.nan,
            "price_return": price_ret,
            "dividend_return": np.nan,
            "total_return_gross": np.nan,
            "price_return_net": price_ret - cost_pct,
            "total_return_net": np.nan,
            "adj_close_return": adj_close_ret,
            "price_basis": price_state["price_basis"],
            "total_return_status": "unavailable_missing_dividend_data",
            "warnings": warnings_list,
        }

    div_cash = 0.0
    for ev in dividend_events:
        if ev.event_type != "dividend":
            continue
        if not ev.ex_date:
            warnings_list.append("Dividend event missing ex_date; cannot verify entitlement.")
            return {
                "entry_open": entry_open,
                "exit_close": exit_close,
                "dividend_cash": np.nan,
                "price_return": price_ret,
                "dividend_return": np.nan,
                "total_return_gross": np.nan,
                "price_return_net": price_ret - cost_pct,
                "total_return_net": np.nan,
                "adj_close_return": adj_close_ret,
                "price_basis": price_state["price_basis"],
                "total_return_status": "unavailable_unverified_dividend",
                "warnings": warnings_list,
            }
        # Entitled only if held overnight into ex_date: entry_date < ex_date <= exit_date
        if entry_date < ev.ex_date <= exit_date:
            if ev.reliability_status != "verified" or ev.ratio_or_amount is None or float(ev.ratio_or_amount) < 0:
                warnings_list.append(
                    f"Unverified/incomplete dividend on {ev.ex_date} (status={ev.reliability_status}); "
                    "total return marked unavailable."
                )
                return {
                    "entry_open": entry_open,
                    "exit_close": exit_close,
                    "dividend_cash": np.nan,
                    "price_return": price_ret,
                    "dividend_return": np.nan,
                    "total_return_gross": np.nan,
                    "price_return_net": price_ret - cost_pct,
                    "total_return_net": np.nan,
                    "adj_close_return": adj_close_ret,
                    "price_basis": price_state["price_basis"],
                    "total_return_status": "unavailable_unverified_dividend",
                    "warnings": warnings_list,
                }
            div_cash += float(ev.ratio_or_amount)

    div_ret = div_cash / entry_open
    total_ret_gross = ((exit_close + div_cash) / entry_open) - 1.0
    return {
        "entry_open": entry_open,
        "exit_close": exit_close,
        "dividend_cash": div_cash,
        "price_return": price_ret,
        "dividend_return": div_ret,
        "total_return_gross": total_ret_gross,
        "price_return_net": price_ret - cost_pct,
        "total_return_net": total_ret_gross - cost_pct,
        "adj_close_return": adj_close_ret,
        "price_basis": price_state["price_basis"],
        "total_return_status": "available",
        "warnings": warnings_list,
    }


def detect_quarantined_jumps_for_df(
    df: pd.DataFrame,
    symbol: str,
    registry: Optional[CorporateActionRegistry] = None,
    overnight_jump_threshold: float = 0.20,
) -> List[QuarantinedJumpEvent]:
    """Detect unexplained or unverified overnight discontinuities in a single symbol's OHLCV."""
    if df is None or df.empty or "open" not in df.columns or "close" not in df.columns:
        return []

    reg = registry or CorporateActionRegistry.from_known_nse_events()
    work = df.sort_values("timestamp").reset_index(drop=True)
    work["trade_date"] = pd.to_datetime(work["timestamp"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")

    prev_close = work["close"].astype(float).shift(1)
    overnight_ret = (work["open"].astype(float) / prev_close) - 1.0
    jump_mask = overnight_ret.abs() > overnight_jump_threshold

    sym_events: Dict[str, List[CorporateActionEvent]] = {}
    for ev in reg.get_events(symbol):
        if ev.ex_date:
            sym_events.setdefault(ev.ex_date, []).append(ev)

    quarantined: List[QuarantinedJumpEvent] = []
    for idx in work.index[jump_mask.fillna(False)]:
        td = str(work.loc[idx, "trade_date"])
        ret_val = float(overnight_ret.loc[idx])
        vol_ratio = (
            float(work.loc[idx, "volume"] / work.loc[idx - 1, "volume"])
            if idx > 0 and "volume" in work.columns and pd.notna(work.loc[idx - 1, "volume"]) and float(work.loc[idx - 1, "volume"]) > 0
            else None
        )
        matched = sym_events.get(td, [])
        if any(ev.reliability_status == "verified" for ev in matched):
            # Verified corporate actions are not unexplained discontinuities
            continue

        if matched:
            ev = matched[0]
            quarantined.append(
                QuarantinedJumpEvent(
                    symbol=symbol,
                    event_date=td,
                    reason=f"Overnight jump ({ret_val:+.2%}) with unverified/conflicting {ev.event_type}",
                    verification_status=ev.reliability_status,
                    source=ev.source,
                    overnight_return=round(ret_val, 4),
                    evidence=f"volume_ratio={round(vol_ratio, 3) if vol_ratio is not None else 'N/A'}; {ev.notes}".strip("; "),
                )
            )
        else:
            src = str(work["source"].iloc[0]) if "source" in work.columns and not work.empty else "ohlcv"
            quarantined.append(
                QuarantinedJumpEvent(
                    symbol=symbol,
                    event_date=td,
                    reason=f"Unexplained overnight discontinuity ({ret_val:+.2%}) exceeding {overnight_jump_threshold:.0%}",
                    verification_status="unexplained_discontinuity",
                    source=src,
                    overnight_return=round(ret_val, 4),
                    evidence=f"volume_ratio={round(vol_ratio, 3) if vol_ratio is not None else 'N/A'}",
                )
            )
    return quarantined


def audit_historical_corporate_actions(
    raw_dir: Path,
    registry: Optional[CorporateActionRegistry] = None,
    overnight_jump_threshold: float = 0.20,
    adj_close_gap_threshold: float = 0.005,
) -> Dict[str, Any]:
    """Audit raw Parquet files for corporate action signals, discontinuities, and uncertain events."""
    reg = registry or CorporateActionRegistry.from_known_nse_events()
    parquet_files = sorted(Path(raw_dir).glob("*.parquet")) if Path(raw_dir).exists() else []

    symbols_scanned = 0
    symbols_with_adj_diff: List[str] = []
    adj_diff_events = 0
    overnight_jumps: List[Dict[str, Any]] = []
    unexplained_jumps: List[Dict[str, Any]] = []
    verified_matched = 0

    for pfile in parquet_files:
        df = pd.read_parquet(pfile)
        if df.empty or "close" not in df.columns:
            continue
        symbols_scanned += 1
        sym = str(df["symbol"].iloc[0]) if "symbol" in df.columns else pfile.stem.replace("_", ".")
        work = df.sort_values("timestamp").reset_index(drop=True)
        work["trade_date"] = pd.to_datetime(work["timestamp"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")

        if "adj_close" in work.columns and work["adj_close"].notna().any():
            valid = work[work["close"] > 0]
            ratio_series = (valid["adj_close"] / valid["close"]).dropna()
            if len(ratio_series) > 1:
                step_changes = ratio_series.pct_change().abs()
                sig_steps = step_changes[step_changes > adj_close_gap_threshold]
                if not sig_steps.empty:
                    symbols_with_adj_diff.append(sym)
                    adj_diff_events += int(len(sig_steps))

        q_jumps = detect_quarantined_jumps_for_df(
            work,
            symbol=sym,
            registry=reg,
            overnight_jump_threshold=overnight_jump_threshold,
        )
        q_dates = {q.event_date: q for q in q_jumps}

        prev_close = work["close"].shift(1)
        overnight_ret = (work["open"] / prev_close) - 1.0
        jump_mask = overnight_ret.abs() > overnight_jump_threshold
        sym_events = {e.ex_date: e for e in reg.get_events(sym) if e.ex_date}
        for idx in work.index[jump_mask.fillna(False)]:
            td = str(work.loc[idx, "trade_date"])
            ret_val = float(overnight_ret.loc[idx])
            vol_ratio = (
                float(work.loc[idx, "volume"] / work.loc[idx - 1, "volume"])
                if idx > 0 and work.loc[idx - 1, "volume"] > 0
                else np.nan
            )
            ev = sym_events.get(td)
            rec = {
                "symbol": sym,
                "trade_date": td,
                "overnight_return": round(ret_val, 4),
                "volume_ratio": round(vol_ratio, 3) if np.isfinite(vol_ratio) else None,
                "matched_event": ev.event_type if ev else None,
                "matched_status": ev.reliability_status if ev else "unmatched",
            }
            overnight_jumps.append(rec)
            if td not in q_dates:
                verified_matched += 1
            else:
                unexplained_jumps.append(rec)

    return {
        "symbols_scanned": symbols_scanned,
        "symbols_with_adj_close_divergence": len(symbols_with_adj_diff),
        "adj_close_step_events": adj_diff_events,
        "overnight_jumps_gt_20pct": len(overnight_jumps),
        "verified_matched_jumps": verified_matched,
        "unexplained_or_uncertain_jumps": len(unexplained_jumps),
        "unexplained_jump_details": unexplained_jumps,
        "registry_events_total": len(reg.events),
        "registry_conflicts": len(reg.conflicts),
    }
