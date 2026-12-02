"""Permitted NSE file/bhavcopy data provider adapter (no undocumented scraping or bypasses)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pandas as pd

from core.data.data_validator import standardize_ohlcv_df


class NSEProvider:
    """Reads standardized or NSE-formatted OHLCV CSV/Parquet files from a configured local directory."""

    name: str = "nse_local"

    def __init__(self, data_dir: Optional[Path] = None):
        env_dir = os.getenv("NSE_DATA_DIR")
        self.data_dir = Path(data_dir) if data_dir is not None else (Path(env_dir) if env_dir else None)

    def is_available(self) -> bool:
        return self.data_dir is not None and self.data_dir.exists() and self.data_dir.is_dir()

    def _resolve_file(self, symbol: str, interval: str) -> Optional[Path]:
        if not self.is_available():
            return None
        clean = symbol.replace(".NS", "").replace(".BO", "").replace("^", "")
        candidates = [
            self.data_dir / f"{symbol}_{interval}.parquet",
            self.data_dir / f"{symbol}_{interval}.csv",
            self.data_dir / f"{clean}_{interval}.parquet",
            self.data_dir / f"{clean}_{interval}.csv",
            self.data_dir / f"{clean}.csv",
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    def fetch_ohlcv(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
    ) -> pd.DataFrame:
        file_path = self._resolve_file(symbol, interval)
        if file_path is None:
            raise FileNotFoundError(f"No permitted NSE local data file found for {symbol} ({interval}).")

        if file_path.suffix.lower() == ".parquet":
            raw = pd.read_parquet(file_path, engine="pyarrow")
        else:
            raw = pd.read_csv(file_path)

        if raw.empty:
            raise RuntimeError(f"NSE local file is empty for {symbol}: {file_path}")

        return standardize_ohlcv_df(raw, symbol=symbol, source=self.name)
