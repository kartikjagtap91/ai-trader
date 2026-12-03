"""Parquet-backed market data cache with separate daily/intraday stores and incremental updates."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from config import DATA_DIR
from core.data.data_validator import IST, PRICE_BASIS_UNKNOWN, VALID_PRICE_BASES, standardize_ohlcv_df

PERIOD_MIN_SPAN_DAYS = {
    "5d": 2,
    "1mo": 18,
    "3mo": 60,
    "6mo": 130,
    "1y": 280,
    "2y": 580,
    "3y": 900,
    "5y": 1450,
    "10y": 2900,
    "max": 2900,
}


class MarketDataCache:
    """Configurable Parquet cache storing daily and intraday data separately with metadata."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (DATA_DIR / "parquet_cache")
        self.daily_dir = self.cache_dir / "daily"
        self.intraday_dir = self.cache_dir / "intraday"
        self.daily_dir.mkdir(parents=True, exist_ok=True)
        self.intraday_dir.mkdir(parents=True, exist_ok=True)

    def _bucket_dir(self, interval: str) -> Path:
        return self.daily_dir if interval in {"1d", "1wk", "1mo"} else self.intraday_dir

    @staticmethod
    def _safe_name(symbol: str, interval: str) -> str:
        safe_sym = "".join(c if c.isalnum() or c in "._-" else "_" for c in symbol)
        return f"{safe_sym}_{interval}"

    def _data_path(self, symbol: str, interval: str) -> Path:
        return self._bucket_dir(interval) / f"{self._safe_name(symbol, interval)}.parquet"

    def _meta_path(self, symbol: str, interval: str) -> Path:
        return self._bucket_dir(interval) / f"{self._safe_name(symbol, interval)}.meta.json"

    def read(
        self,
        symbol: str,
        interval: str = "1d",
        ttl_hours: Optional[float] = None,
        min_span_days: Optional[int] = None,
        min_rows: Optional[int] = None,
    ) -> tuple[Optional[pd.DataFrame], Optional[dict]]:
        """Read cached Parquet DataFrame & metadata if present, uncorrupted, within TTL, and sufficient history."""
        data_path = self._data_path(symbol, interval)
        meta_path = self._meta_path(symbol, interval)
        if not data_path.exists() or not meta_path.exists():
            return None, None

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(meta["cached_at"])
            if ttl_hours is not None:
                if ttl_hours <= 0 or (datetime.now(tz=IST) - cached_at) > timedelta(hours=ttl_hours):
                    return None, meta
            df = pd.read_parquet(data_path, engine="pyarrow")
            if df.empty:
                return None, meta
            if "price_basis" in df.columns:
                df = standardize_ohlcv_df(df, symbol=symbol, source=meta.get("source", "cache"))
            else:
                meta_basis = meta.get("price_basis")
                legacy_basis = meta_basis if meta_basis in VALID_PRICE_BASES else PRICE_BASIS_UNKNOWN
                df = standardize_ohlcv_df(df, symbol=symbol, source=meta.get("source", "cache"), price_basis=legacy_basis)
            if min_rows is not None and len(df) < min_rows:
                return None, meta
            if min_span_days is not None and len(df) >= 2:
                span_days = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).days
                if span_days < min_span_days:
                    return None, meta
            return df, meta
        except Exception:
            # Handle corrupted cache or metadata gracefully
            data_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return None, None

    def write(
        self,
        symbol: str,
        interval: str,
        df: pd.DataFrame,
        source: str,
        period: Optional[str] = None,
    ) -> pd.DataFrame:
        """Write standardized DataFrame to Parquet alongside metadata JSON."""
        clean = standardize_ohlcv_df(df, symbol=symbol, source=source)
        if clean.empty:
            return clean

        data_path = self._data_path(symbol, interval)
        meta_path = self._meta_path(symbol, interval)
        clean.to_parquet(data_path, engine="pyarrow", index=False)

        span_days = int((clean["timestamp"].iloc[-1] - clean["timestamp"].iloc[0]).days) if len(clean) >= 2 else 0
        unique_bases = sorted(set(clean["price_basis"].dropna().astype(str).tolist())) if "price_basis" in clean.columns else []
        if len(unique_bases) == 1:
            meta_basis = unique_bases[0]
        elif len(unique_bases) > 1:
            meta_basis = "mixed"
        else:
            meta_basis = PRICE_BASIS_UNKNOWN
        meta = {
            "symbol": symbol,
            "interval": interval,
            "period": period or "unknown",
            "source": source,
            "price_basis": meta_basis,
            "cached_at": datetime.now(tz=IST).isoformat(timespec="seconds"),
            "min_timestamp": clean["timestamp"].iloc[0].isoformat(),
            "max_timestamp": clean["timestamp"].iloc[-1].isoformat(),
            "span_days": span_days,
            "row_count": len(clean),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return clean

    def merge_incremental(
        self,
        symbol: str,
        interval: str,
        new_df: pd.DataFrame,
        source: str,
        period: Optional[str] = None,
    ) -> pd.DataFrame:
        """Incrementally merge newly fetched candles into existing cache without duplicates."""
        existing_df, _ = self.read(symbol, interval, ttl_hours=None)
        new_clean = standardize_ohlcv_df(new_df, symbol=symbol, source=source)
        if existing_df is None or existing_df.empty:
            return self.write(symbol, interval, new_clean, source=source, period=period)
        if new_clean.empty:
            return existing_df

        combined = pd.concat([existing_df, new_clean], ignore_index=True)
        return self.write(symbol, interval, combined, source=source, period=period)
