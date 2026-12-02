"""Optional Zerodha Kite Connect market data provider adapter."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Optional

import pandas as pd

from core.data.data_validator import IST, standardize_ohlcv_df
from core.zerodha_adapter import KiteConfig, ZerodhaKiteAdapter

INTERVAL_MAP = {
    "1d": "day",
    "1m": "minute",
    "5m": "5minute",
    "15m": "15minute",
    "30m": "30minute",
    "60m": "60minute",
}


class ZerodhaProvider:
    """Optional historical/intraday provider using Zerodha Kite Connect when credentials exist."""

    name: str = "zerodha"

    def __init__(
        self,
        config: Optional[KiteConfig] = None,
        instrument_tokens: Optional[Dict[str, int]] = None,
    ):
        self.adapter = ZerodhaKiteAdapter(config=config)
        self.instrument_tokens = instrument_tokens or {}

    def is_available(self) -> bool:
        return self.adapter.is_configured()

    def fetch_ohlcv(
        self,
        symbol: str,
        period: str = "1y",
        interval: str = "1d",
    ) -> pd.DataFrame:
        if not self.is_available():
            raise RuntimeError("Zerodha Kite credentials are not configured.")

        ok, msg = self.adapter.connect()
        if not ok or self.adapter._kite is None:
            raise RuntimeError(msg)

        token = self.instrument_tokens.get(symbol)
        if token is None:
            raise RuntimeError(f"Instrument token not mapped for {symbol} in ZerodhaProvider.")

        kite_interval = INTERVAL_MAP.get(interval, "day")
        days_map = {"5d": 5, "1mo": 30, "3mo": 90, "6mo": 180, "1y": 365, "2y": 730, "5y": 1825}
        days = days_map.get(period, 365)
        to_dt = datetime.now(tz=IST)
        from_dt = to_dt - timedelta(days=days)

        candles = self.adapter._kite.historical_data(
            instrument_token=token,
            from_date=from_dt.replace(tzinfo=None),
            to_date=to_dt.replace(tzinfo=None),
            interval=kite_interval,
        )
        if not candles:
            raise RuntimeError(f"Zerodha returned empty historical data for {symbol}.")

        raw = pd.DataFrame(candles).rename(columns={"date": "timestamp"})
        return standardize_ohlcv_df(raw, symbol=symbol, source=self.name)
