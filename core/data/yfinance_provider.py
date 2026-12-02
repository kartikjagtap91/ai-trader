"""Yahoo Finance market data provider adapter."""

from __future__ import annotations

import pandas as pd

from core.data.data_validator import standardize_ohlcv_df


class YFinanceProvider:
    """Default daily & fallback intraday provider backed by yfinance."""

    name: str = "yfinance"

    def is_available(self) -> bool:
        try:
            import yfinance  # noqa: F401
            return True
        except ImportError:
            return False

    def fetch_ohlcv(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
    ) -> pd.DataFrame:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        # Keep auto_adjust=False when fetching daily so Adj Close corporate-action info is preserved if present
        raw = ticker.history(period=period, interval=interval, auto_adjust=False)
        if raw is None or raw.empty:
            raw = ticker.history(period=period, interval=interval, auto_adjust=True)
        if raw is None or raw.empty:
            raise RuntimeError(f"YFinance returned empty data for {symbol} ({period}, {interval}).")

        return standardize_ohlcv_df(raw, symbol=symbol, source=self.name)
