"""Multi-stock feature engineering & net-return target builder (zero look-ahead)."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import DEFAULT_UNIVERSE
from core.data.data_validator import standardize_ohlcv_df
from core.data.market_data_manager import MarketDataManager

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

    # Multi-horizon net-return targets: enter at T+1 Open, exit at T+H Close, net of costs
    next_open = o.shift(-1)
    for h_days in HORIZONS:
        exit_close = c.shift(-h_days)
        gross_ret = (exit_close / next_open) - 1.0
        net_ret = gross_ret - round_trip_cost_pct
        work[f"target_net_ret_{h_days}d"] = net_ret
        work[f"target_up_{h_days}d"] = np.where(net_ret.notna(), (net_ret > 0.0).astype(float), np.nan)

    return work


def build_multi_stock_dataset(
    stock_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    sector_map: Optional[Dict[str, str]] = None,
    nifty_df: Optional[pd.DataFrame] = None,
    symbols: Optional[List[str]] = None,
    period: str = "3y",
    manager: Optional[MarketDataManager] = None,
    round_trip_cost_pct: float = DEFAULT_ROUND_TRIP_COST_PCT,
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

    frames: List[pd.DataFrame] = []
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
        )
        if not feat_df.empty:
            frames.append(feat_df)

    if not frames:
        return pd.DataFrame()

    pooled = pd.concat(frames, ignore_index=True)

    # Sector-relative strength (stock 20d return minus same-day sector mean 20d return)
    sec_mean = pooled.groupby(["timestamp", "sector"])["ret_20d"].transform("mean")
    pooled["sector_rel_strength_20d"] = (pooled["ret_20d"] - sec_mean).fillna(0.0)

    pooled = pooled.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    return pooled
