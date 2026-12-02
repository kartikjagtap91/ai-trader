"""Backward-compatible market data loader backed by MarketDataManager."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from core.data.market_data_manager import MarketDataManager


@dataclass
class MarketDataResult:
    symbol: str
    df: pd.DataFrame
    source: str  # e.g. "yfinance" | "cache:yfinance" | "zerodha" | "nse_local" | "synthetic"


_DEFAULT_MANAGER: Optional[MarketDataManager] = None


def _get_manager() -> MarketDataManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = MarketDataManager()
    return _DEFAULT_MANAGER


def generate_synthetic_ohlcv(
    symbol: str,
    periods: int = 500,
    start_price: float = 1500.0,
    annual_drift: float = 0.12,
    annual_vol: float = 0.24,
) -> pd.DataFrame:
    """Generate deterministic synthetic daily OHLCV data for offline testing."""
    seed = int(hashlib.md5(symbol.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    dt = 1.0 / 252.0
    mu = annual_drift
    sigma = annual_vol

    returns = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), size=periods)
    close = start_price * np.exp(np.cumsum(returns))

    spread = rng.uniform(0.004, 0.022, size=periods)
    high = close * (1.0 + spread * rng.uniform(0.3, 1.0, size=periods))
    low = close * (1.0 - spread * rng.uniform(0.3, 1.0, size=periods))
    open_px = low + (high - low) * rng.uniform(0.2, 0.8, size=periods)
    volume = rng.integers(300_000, 4_500_000, size=periods)

    dates = pd.bdate_range(end=datetime.now().date(), periods=periods)
    df = pd.DataFrame(
        {
            "Open": np.round(open_px, 2),
            "High": np.round(high, 2),
            "Low": np.round(low, 2),
            "Close": np.round(close, 2),
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


def _to_legacy_ohlcv(std_df: pd.DataFrame) -> pd.DataFrame:
    """Convert canonical lowercase OHLCV schema to legacy TitleCase Date-indexed DataFrame."""
    work = std_df.copy()
    ts = pd.to_datetime(work["timestamp"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)
    work.index = ts
    work.index.name = "Date"
    out = pd.DataFrame(
        {
            "Open": work["open"].astype(float),
            "High": work["high"].astype(float),
            "Low": work["low"].astype(float),
            "Close": work["close"].astype(float),
            "Volume": work["volume"].fillna(0).astype(float),
        },
        index=work.index,
    )
    return out


def load_ohlcv(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
    cache_ttl_hours: int = 6,
    allow_synthetic_fallback: bool = True,
) -> MarketDataResult:
    """Load OHLCV DataFrame via MarketDataManager, returning legacy TitleCase format."""
    mgr = _get_manager()
    try:
        resp = mgr.get_ohlcv(
            symbol=symbol,
            period=period,
            interval=interval,
            cache_ttl_hours=float(cache_ttl_hours) if cache_ttl_hours > 0 else None,
            allow_stale_cache=True,
        )
        return MarketDataResult(symbol=symbol, df=_to_legacy_ohlcv(resp.df), source=resp.source)
    except Exception:
        if allow_synthetic_fallback:
            df = generate_synthetic_ohlcv(symbol=symbol)
            return MarketDataResult(symbol=symbol, df=df, source="synthetic")
        raise


def get_latest_price(symbol: str, allow_synthetic_fallback: bool = True) -> tuple[float, str]:
    """Return latest closing/traded price and data source."""
    res = load_ohlcv(symbol, period="1mo", interval="1d", allow_synthetic_fallback=allow_synthetic_fallback)
    return float(res.df["Close"].iloc[-1]), res.source
