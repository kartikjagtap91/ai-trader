"""Multi-stock feature engineering & net-return target builder (zero look-ahead)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from config import DEFAULT_UNIVERSE
from core.data.corporate_actions import (
    CorporateActionRegistry,
    QuarantinedJumpEvent,
    detect_quarantined_jumps_for_df,
)
from core.data.data_validator import PRICE_BASIS_UNKNOWN, VALID_PRICE_BASES, standardize_ohlcv_df
from core.data.market_data_manager import MarketDataManager
from core.data.nse_calendar import NSETradingCalendar

HORIZONS: List[int] = [1, 3, 5, 10, 15, 20, 30]
FEATURE_VERSION: str = "v2.0.0"

# Realistic round-trip Indian delivery cost + slippage (~0.32%)
DEFAULT_ROUND_TRIP_COST_PCT: float = 0.0032

FEATURE_COLUMNS: List[str] = [
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_30d",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "close_to_sma10",
    "close_to_sma20",
    "close_to_sma50",
    "close_to_sma200",
    "sma20_to_sma50",
    "atr_pct",
    "volatility_20d",
    "vol_change_1d",
    "vol_ratio_20",
    "rel_strength_nifty_5d",
    "rel_strength_nifty_20d",
    "dist_high_20d",
    "dist_low_20d",
    "dist_high_60d",
    "dist_low_60d",
    "ema20_slope_5d",
    "trend_up_flag",
    "sector_rel_strength_20d",
    "avg_turnover_cr_20d",
]


def _normalize_input_df(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if {"timestamp", "open", "high", "low", "close", "volume"}.issubset(df.columns):
        return df.sort_values("timestamp").reset_index(drop=True)
    return standardize_ohlcv_df(df, symbol=symbol, source="input")


def compute_stock_features(
    df: pd.DataFrame,
    symbol: str,
    sector: str = "Unknown",
    nifty_df: Optional[pd.DataFrame] = None,
    round_trip_cost_pct: float = DEFAULT_ROUND_TRIP_COST_PCT,
    exchange_dates: Optional[List[str]] = None,
    quarantined_events: Optional[Sequence[QuarantinedJumpEvent]] = None,
    corporate_action_registry: Optional[CorporateActionRegistry] = None,
    quarantine_unexplained_jumps: bool = True,
) -> pd.DataFrame:
    """Compute strictly past-only features and multi-horizon net-return targets for one stock."""
    work = _normalize_input_df(df, symbol)
    if len(work) < 60:
        return pd.DataFrame()

    c = work["close"].astype(float)
    h = work["high"].astype(float)
    l = work["low"].astype(float)
    o = work["open"].astype(float)
    v = work["volume"].fillna(0.0).astype(float)

    # Returns & momentum
    work["ret_1d"] = c.pct_change(1)
    work["ret_3d"] = c.pct_change(3)
    work["ret_5d"] = c.pct_change(5)
    work["ret_10d"] = c.pct_change(10)
    work["ret_20d"] = c.pct_change(20)
    work["ret_30d"] = c.pct_change(30)

    # RSI(14)
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    work["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    work["macd"] = (ema12 - ema26) / c.replace(0, np.nan)
    work["macd_signal"] = work["macd"].ewm(span=9, adjust=False).mean()
    work["macd_hist"] = work["macd"] - work["macd_signal"]

    # Moving averages: 10, 20, 50, 200
    sma10 = c.rolling(10).mean()
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    sma200 = c.rolling(200, min_periods=60).mean()
    work["close_to_sma10"] = (c / sma10) - 1.0
    work["close_to_sma20"] = (c / sma20) - 1.0
    work["close_to_sma50"] = (c / sma50) - 1.0
    work["close_to_sma200"] = (c / sma200) - 1.0
    work["sma20_to_sma50"] = (sma20 / sma50) - 1.0

    # ATR & Volatility
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    work["atr_pct"] = atr14 / c.replace(0, np.nan)
    work["volatility_20d"] = c.pct_change().rolling(20).std() * np.sqrt(252)

    # Volume features
    work["vol_change_1d"] = v.pct_change(1).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-5.0, 5.0)
    vol_ma20 = v.rolling(20).mean().replace(0, np.nan)
    work["vol_ratio_20"] = (v / vol_ma20).fillna(1.0).clip(0.0, 10.0)
    work["avg_turnover_cr_20d"] = ((c * v).rolling(20).mean() / 1e7).fillna(0.0)

    # Distance from recent highs/lows
    work["dist_high_20d"] = (c / h.rolling(20).max()) - 1.0
    work["dist_low_20d"] = (c / l.rolling(20).min()) - 1.0
    work["dist_high_60d"] = (c / h.rolling(60, min_periods=20).max()) - 1.0
    work["dist_low_60d"] = (c / l.rolling(60, min_periods=20).min()) - 1.0

    # Trend indicators
    ema20 = c.ewm(span=20, adjust=False).mean()
    work["ema20_slope_5d"] = ema20.pct_change(5)
    work["trend_up_flag"] = ((c > sma50) & (sma20 > sma50)).astype(float)

    # Relative strength vs NIFTY 50 (aligned strictly by timestamp <= t)
    if nifty_df is not None and not nifty_df.empty:
        n_work = _normalize_input_df(nifty_df, "^NSEI")
        n_work["n_ret_5d"] = n_work["close"].pct_change(5)
        n_work["n_ret_20d"] = n_work["close"].pct_change(20)
        work = pd.merge_asof(
            work.sort_values("timestamp"),
            n_work[["timestamp", "n_ret_5d", "n_ret_20d"]].sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        )
        work["rel_strength_nifty_5d"] = work["ret_5d"] - work["n_ret_5d"].fillna(0.0)
        work["rel_strength_nifty_20d"] = work["ret_20d"] - work["n_ret_20d"].fillna(0.0)
        work = work.drop(columns=["n_ret_5d", "n_ret_20d"])
    else:
        work["rel_strength_nifty_5d"] = 0.0
        work["rel_strength_nifty_20d"] = 0.0

    work["sector_rel_strength_20d"] = 0.0  # populated across peers in build_multi_stock_dataset
    work["symbol"] = symbol
    work["sector"] = sector
    if "price_basis" in work.columns:
        work["price_basis"] = (
            work["price_basis"]
            .astype(str)
            .where(work["price_basis"].isin(VALID_PRICE_BASES), PRICE_BASIS_UNKNOWN)
        )
    else:
        attr_pb = getattr(work, "attrs", {}).get("price_basis") or getattr(df, "attrs", {}).get("price_basis")
        work["price_basis"] = attr_pb if attr_pb in VALID_PRICE_BASES else PRICE_BASIS_UNKNOWN

    # Multi-horizon net-return targets aligned to the common exchange calendar:
    # Entry = exact next exchange session (T+1) Open; Exit = exact T+H exchange session Close.
    # If the stock has a missing session at T+1 or T+H, target is marked NaN (never shifted to a later date).
    work["_date_str"] = pd.to_datetime(work["timestamp"]).dt.strftime("%Y-%m-%d")
    if exchange_dates is not None and len(exchange_dates) > 0:
        cal_dates = list(exchange_dates)
    elif nifty_df is not None and not nifty_df.empty:
        n_norm = _normalize_input_df(nifty_df, "^NSEI")
        n_dates = pd.to_datetime(n_norm["timestamp"]).dt.strftime("%Y-%m-%d").tolist()
        cal_dates = sorted(set(n_dates) | set(work["_date_str"].tolist()))
    else:
        cal_dates = sorted(set(work["_date_str"].tolist()))

    cal_pos = {d: i for i, d in enumerate(cal_dates)}
    obs_open = {d: float(val) for d, val in zip(work["_date_str"], o) if pd.notna(val) and float(val) > 0}
    obs_close = {d: float(val) for d, val in zip(work["_date_str"], c) if pd.notna(val) and float(val) > 0}

    sig_dates = work["_date_str"].tolist()
    entry_date_col: List[Optional[str]] = []
    entry_open_vals: List[float] = []
    for sd in sig_dates:
        p = cal_pos.get(sd)
        if p is not None and (p + 1) < len(cal_dates):
            ed = cal_dates[p + 1]
            eo = obs_open.get(ed, np.nan)
            entry_date_col.append(ed)
            entry_open_vals.append(eo)
        else:
            entry_date_col.append(None)
            entry_open_vals.append(np.nan)

    work["target_entry_date"] = entry_date_col
    entry_open_arr = np.array(entry_open_vals, dtype=float)

    if quarantined_events is not None:
        sym_quarantined = [q for q in quarantined_events if q.symbol == symbol]
    elif quarantine_unexplained_jumps:
        sym_quarantined = detect_quarantined_jumps_for_df(
            work,
            symbol=symbol,
            registry=corporate_action_registry,
        )
    else:
        sym_quarantined = []
    q_dates = [q.event_date for q in sym_quarantined]
    excluded_by_horizon: Dict[int, int] = {}

    for h_days in HORIZONS:
        exit_date_col: List[Optional[str]] = []
        exit_close_vals: List[float] = []
        quarantine_mask = np.zeros(len(sig_dates), dtype=bool)
        for i, sd in enumerate(sig_dates):
            p = cal_pos.get(sd)
            if p is not None and (p + h_days) < len(cal_dates):
                xd = cal_dates[p + h_days]
                xc = obs_close.get(xd, np.nan)
                exit_date_col.append(xd)
                exit_close_vals.append(xc)
                ed = entry_date_col[i]
                if ed is not None and q_dates and any(ed < qd <= xd for qd in q_dates):
                    quarantine_mask[i] = True
            else:
                exit_date_col.append(None)
                exit_close_vals.append(np.nan)

        exit_close_arr = np.array(exit_close_vals, dtype=float)
        valid_mask = (
            np.isfinite(entry_open_arr)
            & (entry_open_arr > 0)
            & np.isfinite(exit_close_arr)
            & (exit_close_arr > 0)
            & (~quarantine_mask)
        )
        net_ret_arr = np.where(valid_mask, (exit_close_arr / entry_open_arr) - 1.0 - round_trip_cost_pct, np.nan)

        work[f"target_exit_date_{h_days}d"] = exit_date_col
        work[f"target_net_ret_{h_days}d"] = net_ret_arr
        work[f"target_up_{h_days}d"] = np.where(valid_mask, (net_ret_arr > 0.0).astype(float), np.nan)
        excluded_by_horizon[h_days] = int(quarantine_mask.sum())

    work = work.drop(columns=["_date_str"])
    work.attrs["quarantine_summary"] = {
        "events": sym_quarantined,
        "excluded_by_horizon": excluded_by_horizon,
        "total_excluded_observations": int(sum(excluded_by_horizon.values())),
    }
    return work


def build_multi_stock_dataset(
    stock_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    sector_map: Optional[Dict[str, str]] = None,
    nifty_df: Optional[pd.DataFrame] = None,
    symbols: Optional[List[str]] = None,
    period: str = "3y",
    manager: Optional[MarketDataManager] = None,
    round_trip_cost_pct: float = DEFAULT_ROUND_TRIP_COST_PCT,
    quarantined_events: Optional[Sequence[QuarantinedJumpEvent]] = None,
    corporate_action_registry: Optional[CorporateActionRegistry] = None,
    quarantine_unexplained_jumps: bool = True,
) -> pd.DataFrame:
    """Build a pooled multi-stock chronological dataset using Phase 1 MarketDataManager."""
    if sector_map is None:
        sector_map = {
            sym: sec
            for sec, syms in DEFAULT_UNIVERSE.items()
            if sec != "Indices (F&O)"
            for sym in syms
        }

    if stock_dfs is None:
        mgr = manager or MarketDataManager()
        target_syms = symbols or list(sector_map.keys())
        stock_dfs = {}
        for sym in target_syms:
            try:
                resp = mgr.get_ohlcv(sym, period=period, interval="1d", cache_ttl_hours=12)
                if not resp.df.empty:
                    stock_dfs[sym] = resp.df
            except Exception:
                continue
        if nifty_df is None:
            try:
                nifty_df = mgr.get_ohlcv("^NSEI", period=period, interval="1d", cache_ttl_hours=12).df
            except Exception:
                nifty_df = None

    # Build validated NSE trading calendar across benchmark + all stock histories
    if (nifty_df is not None and not nifty_df.empty) or any(
        (not k.startswith("^") and v is not None and not v.empty) for k, v in stock_dfs.items()
    ):
        cal, _ = NSETradingCalendar.from_market_data(nifty_df=nifty_df, stock_dfs=stock_dfs)
        exchange_dates = cal.to_date_strings()
    else:
        exchange_dates = []

    frames: List[pd.DataFrame] = []
    agg_events: List[QuarantinedJumpEvent] = []
    agg_excluded: Dict[int, int] = {h: 0 for h in HORIZONS}
    for sym, df in stock_dfs.items():
        if sym.startswith("^"):
            continue
        sec = sector_map.get(sym, "Other")
        feat_df = compute_stock_features(
            df=df,
            symbol=sym,
            sector=sec,
            nifty_df=nifty_df,
            round_trip_cost_pct=round_trip_cost_pct,
            exchange_dates=exchange_dates,
            quarantined_events=quarantined_events,
            corporate_action_registry=corporate_action_registry,
            quarantine_unexplained_jumps=quarantine_unexplained_jumps,
        )
        if not feat_df.empty:
            q_sum = feat_df.attrs.get("quarantine_summary", {})
            agg_events.extend(q_sum.get("events", []))
            for h, cnt in q_sum.get("excluded_by_horizon", {}).items():
                agg_excluded[h] = agg_excluded.get(h, 0) + int(cnt)
            frames.append(feat_df)

    if not frames:
        return pd.DataFrame()

    pooled = pd.concat(frames, ignore_index=True)

    # Sector-relative strength (stock 20d return minus same-day sector mean 20d return)
    sec_mean = pooled.groupby(["timestamp", "sector"])["ret_20d"].transform("mean")
    pooled["sector_rel_strength_20d"] = (pooled["ret_20d"] - sec_mean).fillna(0.0)

    pooled = pooled.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    if "price_basis" in pooled.columns:
        bases = sorted(set(pooled["price_basis"].dropna().astype(str).tolist()))
        pooled.attrs["price_basis"] = bases[0] if len(bases) == 1 else ("mixed" if len(bases) > 1 else PRICE_BASIS_UNKNOWN)
    pooled.attrs["quarantine_summary"] = {
        "events": agg_events,
        "excluded_by_horizon": agg_excluded,
        "total_excluded_observations": int(sum(agg_excluded.values())),
    }
    return pooled
