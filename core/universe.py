"""All-Market NSE/BSE Universe Loader & Fast Two-Stage Screener across all sectors."""

from __future__ import annotations

from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from config import DATA_DIR, DEFAULT_UNIVERSE

NSE_MASTER_CACHE = DATA_DIR / "nse_equity_master.csv"
NSE_EQUITY_CSV_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"


def get_baseline_universe_df() -> pd.DataFrame:
    """Return the built-in 11-sector equity universe as a DataFrame."""
    rows = []
    for sector, syms in DEFAULT_UNIVERSE.items():
        if sector == "Indices (F&O)":
            continue
        for s in syms:
            rows.append({"symbol": s, "sector": sector, "name": s.replace(".NS", "")})
    return pd.DataFrame(rows)


def load_full_market_universe(
    fetch_nse_official: bool = True,
    custom_csv_bytes: Optional[bytes] = None,
) -> Tuple[pd.DataFrame, str]:
    """Load full NSE (~2000+ stocks) or user-provided NSE+BSE (~7800 stocks) master list."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if custom_csv_bytes is not None:
        df = pd.read_csv(StringIO(custom_csv_bytes.decode("utf-8", errors="ignore")))
        cols_lower = {c.lower().strip(): c for c in df.columns}
        sym_col = cols_lower.get("symbol") or cols_lower.get("ticker") or list(df.columns)[0]
        sec_col = cols_lower.get("sector")
        out = pd.DataFrame()
        raw_syms = df[sym_col].astype(str).str.strip()
        out["symbol"] = raw_syms.map(lambda s: s if ("." in s or s.startswith("^")) else f"{s}.NS")
        out["sector"] = df[sec_col].astype(str) if sec_col else "All-Market"
        out["name"] = raw_syms
        out = out.drop_duplicates(subset=["symbol"]).reset_index(drop=True)
        out.to_csv(NSE_MASTER_CACHE, index=False)
        return out, f"custom-csv ({len(out)} stocks)"

    if NSE_MASTER_CACHE.exists():
        mtime = datetime.fromtimestamp(NSE_MASTER_CACHE.stat().st_mtime)
        if datetime.now() - mtime < timedelta(days=7):
            cached = pd.read_csv(NSE_MASTER_CACHE)
            if not cached.empty and "symbol" in cached.columns:
                return cached, f"cached-master ({len(cached)} stocks)"

    if fetch_nse_official:
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            resp = requests.get(NSE_EQUITY_CSV_URL, headers=headers, timeout=10)
            if resp.status_code == 200 and "SYMBOL" in resp.text:
                raw = pd.read_csv(StringIO(resp.text))
                raw = raw[raw.get(" SERIES", raw.get("SERIES", "EQ")).astype(str).str.strip() == "EQ"]
                out = pd.DataFrame(
                    {
                        "symbol": raw["SYMBOL"].astype(str).str.strip() + ".NS",
                        "sector": "NSE All-Market",
                        "name": raw.get("NAME OF COMPANY", raw["SYMBOL"]).astype(str).str.strip(),
                    }
                ).drop_duplicates(subset=["symbol"]).reset_index(drop=True)
                if len(out) > 100:
                    out.to_csv(NSE_MASTER_CACHE, index=False)
                    return out, f"nse-official ({len(out)} stocks)"
        except Exception:
            pass

    baseline = get_baseline_universe_df()
    return baseline, f"multi-sector-baseline ({len(baseline)} stocks)"


def _score_ohlcv_candidate(symbol: str, sector: str, df: pd.DataFrame) -> Optional[dict]:
    """Fast Stage-1 quantitative momentum + liquidity + trend filter."""
    if df is None or len(df) < 55:
        return None
    df = df.dropna(subset=["Close", "Volume"])
    if len(df) < 55:
        return None

    close = df["Close"]
    vol = df["Volume"]
    last_px = float(close.iloc[-1])
    if last_px <= 10.0:
        return None  # skip ultra-illiquid penny stocks

    avg_turnover_cr = float((close * vol).tail(20).mean()) / 1e7
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])

    ret_20d = float((last_px / close.iloc[-21] - 1.0) * 100.0)
    ret_5d = float((last_px / close.iloc[-6] - 1.0) * 100.0)
    vol_ratio = float(vol.iloc[-1] / max(vol.tail(20).mean(), 1.0))
    daily_std = float(close.pct_change().tail(20).std() * np.sqrt(252) * 100.0)

    # Fast RSI(14) so Stage-1 avoids overextended RSI > 72 spikes and prefers healthy uptrends
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean().iloc[-1]
    loss = (-delta.clip(upper=0)).rolling(14).mean().iloc[-1]
    rsi_14 = float(100.0 - (100.0 / (1.0 + (gain / loss)))) if loss > 0 else 55.0

    # Composite Stage-1 Rank Score aligned with Stage-2
    trend_bonus = 18.0 if (last_px > ema20 > ema50) else (6.0 if last_px > ema50 else -15.0)
    rsi_bonus = 10.0 if (46.0 <= rsi_14 <= 66.0) else (-12.0 if rsi_14 > 72.0 else 0.0)
    liq_bonus = min(10.0, avg_turnover_cr / 5.0)
    rank_score = (
        ret_20d * 0.55
        + ret_5d * 0.35
        + trend_bonus
        + rsi_bonus
        + liq_bonus
        + min(5.0, vol_ratio)
        - (daily_std * 0.08)
    )

    return {
        "symbol": symbol,
        "sector": sector,
        "price": round(last_px, 2),
        "rsi_14": round(rsi_14, 1),
        "ret_20d_pct": round(ret_20d, 2),
        "ret_5d_pct": round(ret_5d, 2),
        "vol_ratio": round(vol_ratio, 2),
        "turnover_cr": round(avg_turnover_cr, 2),
        "stage1_score": round(rank_score, 2),
    }


def screen_all_sectors(
    universe_df: pd.DataFrame,
    max_symbols_to_scan: int = 200,
    top_n: int = 15,
    chunk_size: int = 50,
) -> pd.DataFrame:
    """Stage-1 batch screener across all sectors using yfinance multi-threaded download."""
    if universe_df.empty:
        return pd.DataFrame()

    subset = universe_df.head(max_symbols_to_scan).copy()
    sector_map: Dict[str, str] = dict(zip(subset["symbol"], subset["sector"]))
    syms = subset["symbol"].tolist()
    results: List[dict] = []

    try:
        import yfinance as yf

        for start in range(0, len(syms), chunk_size):
            batch = syms[start : start + chunk_size]
            data = yf.download(
                tickers=batch,
                period="6mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue

            if len(batch) == 1:
                s = batch[0]
                row = _score_ohlcv_candidate(s, sector_map.get(s, "All-Market"), data)
                if row:
                    results.append(row)
            else:
                for s in batch:
                    if s in data.columns.get_level_values(0):
                        sub_df = data[s]
                        row = _score_ohlcv_candidate(s, sector_map.get(s, "All-Market"), sub_df)
                        if row:
                            results.append(row)
    except Exception:
        pass

    if not results:
        return pd.DataFrame()

    ranked = pd.DataFrame(results).sort_values("stage1_score", ascending=False).head(top_n).reset_index(drop=True)
    return ranked
