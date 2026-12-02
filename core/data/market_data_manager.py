"""Central MarketDataManager coordinating multiple providers, Parquet cache, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from core.data.data_cache import MarketDataCache, PERIOD_MIN_SPAN_DAYS
from core.data.data_validator import (
    ValidationReport,
    check_provider_consistency,
    standardize_ohlcv_df,
    validate_ohlcv,
)
from core.data.nse_provider import NSEProvider
from core.data.yfinance_provider import YFinanceProvider
from core.data.zerodha_provider import ZerodhaProvider


@dataclass
class MarketDataResponse:
    symbol: str
    df: pd.DataFrame
    source: str
    validation: ValidationReport
    warnings: List[str] = field(default_factory=list)


class MarketDataManager:
    """Unified multi-provider market data interface with caching, validation, and discrepancy checks."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        yfinance_provider: Optional[YFinanceProvider] = None,
        zerodha_provider: Optional[ZerodhaProvider] = None,
        nse_provider: Optional[NSEProvider] = None,
    ):
        self.cache = MarketDataCache(cache_dir=cache_dir)
        self.providers: Dict[str, object] = {
            "yfinance": yfinance_provider or YFinanceProvider(),
            "zerodha": zerodha_provider or ZerodhaProvider(),
            "nse_local": nse_provider or NSEProvider(),
        }

    def select_provider_order(self, interval: str = "1d", preferred: Optional[str] = None) -> List[str]:
        """Determine provider priority based on availability and timeframe."""
        if interval == "1d":
            order = ["yfinance", "nse_local", "zerodha"]
        else:
            order = ["zerodha", "yfinance", "nse_local"]

        if preferred and preferred in self.providers:
            order = [preferred] + [p for p in order if p != preferred]

        return [p for p in order if self.providers[p].is_available()]

    def get_ohlcv(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        cache_ttl_hours: Optional[float] = 6.0,
        preferred_provider: Optional[str] = None,
        cross_check_secondary: bool = False,
        allow_stale_cache: bool = False,
    ) -> MarketDataResponse:
        """Fetch, cache, and validate standardized OHLCV data across configured providers."""
        warnings: List[str] = []

        # 1. Check fresh cache first (daily vs intraday kept separate, verifying requested period span)
        min_span = PERIOD_MIN_SPAN_DAYS.get(period) if interval == "1d" else None
        if cache_ttl_hours is not None and cache_ttl_hours > 0:
            cached_df, meta = self.cache.read(
                symbol, interval=interval, ttl_hours=cache_ttl_hours, min_span_days=min_span
            )
            if cached_df is not None and not cached_df.empty:
                val = validate_ohlcv(cached_df, symbol=symbol, interval=interval)
                return MarketDataResponse(
                    symbol=symbol,
                    df=cached_df,
                    source=f"cache:{meta.get('source', 'unknown')}" if meta else "cache",
                    validation=val,
                    warnings=val.warnings,
                )

        # 2. Fetch from available providers in priority order
        provider_order = self.select_provider_order(interval=interval, preferred=preferred_provider)
        primary_df: Optional[pd.DataFrame] = None
        primary_source: Optional[str] = None
        provider_errors: List[str] = []

        for pname in provider_order:
            prov = self.providers[pname]
            try:
                raw_df = prov.fetch_ohlcv(symbol=symbol, period=period, interval=interval)
                std_df = standardize_ohlcv_df(raw_df, symbol=symbol, source=pname)
                val = validate_ohlcv(std_df, symbol=symbol, interval=interval)
                if not std_df.empty and val.is_valid:
                    primary_df = std_df
                    primary_source = pname
                    warnings.extend(val.warnings)
                    break
                provider_errors.append(f"{pname}: validation failed ({val.errors})")
            except Exception as exc:
                provider_errors.append(f"{pname}: {exc}")

        # 3. Optional secondary provider consistency check (never averages prices)
        if primary_df is not None and cross_check_secondary:
            for pname in provider_order:
                if pname == primary_source:
                    continue
                try:
                    sec_df = self.providers[pname].fetch_ohlcv(symbol=symbol, period=period, interval=interval)
                    sec_std = standardize_ohlcv_df(sec_df, symbol=symbol, source=pname)
                    warnings.extend(check_provider_consistency(primary_df, sec_std))
                    break
                except Exception:
                    continue

        # 4. Persist to Parquet cache (incremental for daily; fresh write for intraday)
        if primary_df is not None and primary_source is not None:
            if interval in {"1d", "1wk", "1mo"}:
                saved = self.cache.merge_incremental(symbol, interval, primary_df, source=primary_source, period=period)
            else:
                saved = self.cache.write(symbol, interval, primary_df, source=primary_source, period=period)
            final_val = validate_ohlcv(saved, symbol=symbol, interval=interval)
            return MarketDataResponse(
                symbol=symbol,
                df=saved,
                source=primary_source,
                validation=final_val,
                warnings=warnings,
            )

        # 5. Explicitly handle stale cache ONLY if caller opted in
        if allow_stale_cache:
            stale_df, meta = self.cache.read(symbol, interval=interval, ttl_hours=None)
            if stale_df is not None and not stale_df.empty:
                val = validate_ohlcv(stale_df, symbol=symbol, interval=interval)
                warnings.append("Returning stale cached data because all live providers failed.")
                return MarketDataResponse(
                    symbol=symbol,
                    df=stale_df,
                    source=f"stale-cache:{meta.get('source', 'unknown')}" if meta else "stale-cache",
                    validation=val,
                    warnings=warnings + val.warnings,
                )

        raise RuntimeError(f"All market data providers failed for {symbol} ({interval}): {'; '.join(provider_errors)}")
