"""Market data loader with local caching and offline synthetic fallback."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config import DATA_DIR

CACHE_DIR = DATA_DIR / "cache"


@dataclass
class MarketDataResult:
    symbol: str
    df: pd.DataFrame
    source: str  # "yfinance" | "cache" | "synthetic"


def _cache_path(symbol: str, period: str, interval: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in symbol)
    return CACHE_DIR / f"{safe}_{period}_{interval}.csv"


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

    # Realistic intraday range around close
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


def load_ohlcv(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
    cache_ttl_hours: int = 6,
    allow_synthetic_fallback: bool = True,
) -> MarketDataResult:
    """Load OHLCV DataFrame for an NSE symbol or index, using cache -> yfinance -> synthetic."""
    cache_file = _cache_path(symbol, period, interval)

    if cache_file.exists():
        mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
        if datetime.now() - mtime < timedelta(hours=cache_ttl_hours):
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            if not df.empty and {"Open", "High", "Low", "Close", "Volume"}.issubset(df.columns):
                return MarketDataResult(symbol=symbol, df=df, source="cache")

    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval, auto_adjust=True)
        if df is not None and not df.empty:
            cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
            df = df[cols].dropna()
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df.to_csv(cache_file)
            return MarketDataResult(symbol=symbol, df=df, source="yfinance")
    except Exception:
        pass

    if cache_file.exists():
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if not df.empty:
            return MarketDataResult(symbol=symbol, df=df, source="cache")

    if allow_synthetic_fallback:
        df = generate_synthetic_ohlcv(symbol=symbol)
        return MarketDataResult(symbol=symbol, df=df, source="synthetic")

    raise RuntimeError(f"Unable to fetch market data for {symbol}")


def get_latest_price(symbol: str, allow_synthetic_fallback: bool = True) -> tuple[float, str]:
    """Return latest closing/traded price and data source."""
    res = load_ohlcv(symbol, period="1mo", interval="1d", allow_synthetic_fallback=allow_synthetic_fallback)
    return float(res.df["Close"].iloc[-1]), res.source
