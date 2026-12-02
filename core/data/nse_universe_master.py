"""Comprehensive NSE Equity Symbol Master with listing/delisting dates & corporate event tracking."""

from __future__ import annotations

import json
import os
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

from config import DATA_DIR, DEFAULT_UNIVERSE
from core.data.data_validator import IST

UNIVERSE_DIR = DATA_DIR / "universe"
MASTER_PARQUET = UNIVERSE_DIR / "nse_symbol_master.parquet"
MASTER_META = UNIVERSE_DIR / "nse_symbol_master.meta.json"
NSE_EQUITY_CSV_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"

MASTER_COLUMNS = [
    "symbol",
    "yahoo_symbol",
    "isin",
    "company_name",
    "series",
    "listing_date",
    "delisting_date",
    "status",  # ACTIVE | DELISTED | SUSPENDED | INACTIVE | MERGED_OR_RENAMED
    "membership_type",  # CURRENT_LISTED | HISTORICAL_VERIFIED
    "previous_symbol",
    "corporate_event_note",
    "source",
    "retrieved_at",
]

# Documented NSE corporate events, mergers, renames & delistings (never fabricated as current)
KNOWN_NSE_CORPORATE_EVENTS: List[Dict] = [
    {
        "symbol": "HDFC",
        "yahoo_symbol": "HDFC.NS",
        "isin": "INE001A01036",
        "company_name": "Housing Development Finance Corporation Limited",
        "series": "EQ",
        "listing_date": "1996-10-23",
        "delisting_date": "2023-07-13",
        "status": "MERGED_OR_RENAMED",
        "membership_type": "HISTORICAL_VERIFIED",
        "previous_symbol": "HDFC",
        "corporate_event_note": "Merged into HDFCBANK (effective 2023-07-13)",
        "source": "nse_corporate_registry",
    },
    {
        "symbol": "MINDTREE",
        "yahoo_symbol": "MINDTREE.NS",
        "isin": "INE018I01017",
        "company_name": "Mindtree Limited",
        "series": "EQ",
        "listing_date": "2007-03-07",
        "delisting_date": "2022-11-24",
        "status": "MERGED_OR_RENAMED",
        "membership_type": "HISTORICAL_VERIFIED",
        "previous_symbol": "MINDTREE",
        "corporate_event_note": "Merged into LTIMindtree (LTIM) effective 2022-11-24",
        "source": "nse_corporate_registry",
    },
    {
        "symbol": "IDFC",
        "yahoo_symbol": "IDFC.NS",
        "isin": "INE043D01016",
        "company_name": "IDFC Limited",
        "series": "EQ",
        "listing_date": "2005-08-12",
        "delisting_date": "2024-10-10",
        "status": "MERGED_OR_RENAMED",
        "membership_type": "HISTORICAL_VERIFIED",
        "previous_symbol": "IDFC",
        "corporate_event_note": "Merged into IDFCFIRSTB effective 2024-10-10",
        "source": "nse_corporate_registry",
    },
    {
        "symbol": "CADILAHC",
        "yahoo_symbol": "CADILAHC.NS",
        "isin": "INE010B01027",
        "company_name": "Cadila Healthcare Limited",
        "series": "EQ",
        "listing_date": "2000-04-18",
        "delisting_date": "2022-02-24",
        "status": "MERGED_OR_RENAMED",
        "membership_type": "HISTORICAL_VERIFIED",
        "previous_symbol": "CADILAHC",
        "corporate_event_note": "Renamed to ZYDUSLIFE",
        "source": "nse_corporate_registry",
    },
    {
        "symbol": "ZOMATO",
        "yahoo_symbol": "ZOMATO.NS",
        "isin": "INE758T01015",
        "company_name": "Zomato Limited (renamed Eternal Limited)",
        "series": "EQ",
        "listing_date": "2021-07-23",
        "delisting_date": "2025-04-09",
        "status": "MERGED_OR_RENAMED",
        "membership_type": "HISTORICAL_VERIFIED",
        "previous_symbol": "ZOMATO",
        "corporate_event_note": "Symbol renamed to ETERNAL",
        "source": "nse_corporate_registry",
    },
    {
        "symbol": "DHFL",
        "yahoo_symbol": "DHFL.NS",
        "isin": "INE202B01012",
        "company_name": "Dewan Housing Finance Corporation Limited",
        "series": "EQ",
        "listing_date": "2002-09-17",
        "delisting_date": "2021-06-14",
        "status": "DELISTED",
        "membership_type": "HISTORICAL_VERIFIED",
        "previous_symbol": "DHFL",
        "corporate_event_note": "Delisted under IBC resolution (2021-06-14)",
        "source": "nse_corporate_registry",
    },
    {
        "symbol": "SREINFRA",
        "yahoo_symbol": "SREINFRA.NS",
        "isin": "INE872A01014",
        "company_name": "Srei Infrastructure Finance Limited",
        "series": "EQ",
        "listing_date": "2000-03-01",
        "delisting_date": "2023-08-29",
        "status": "SUSPENDED",
        "membership_type": "HISTORICAL_VERIFIED",
        "previous_symbol": "SREINFRA",
        "corporate_event_note": "Suspended / delisted under IBC resolution",
        "source": "nse_corporate_registry",
    },
    {
        "symbol": "JETAIRWAYS",
        "yahoo_symbol": "JETAIRWAYS.NS",
        "isin": "INE802G01018",
        "company_name": "Jet Airways (India) Limited",
        "series": "EQ",
        "listing_date": "2005-03-14",
        "delisting_date": "2024-11-07",
        "status": "INACTIVE",
        "membership_type": "HISTORICAL_VERIFIED",
        "previous_symbol": "JETAIRWAYS",
        "corporate_event_note": "Trading suspended / liquidation ordered",
        "source": "nse_corporate_registry",
    },
]


def _parse_nse_equity_csv(raw_df: pd.DataFrame, source: str, retrieved_at: str) -> pd.DataFrame:
    """Parse NSE official EQUITY_L.csv format into canonical symbol master rows."""
    cols = {c.strip().upper(): c for c in raw_df.columns}
    sym_col = cols.get("SYMBOL")
    name_col = cols.get("NAME OF COMPANY")
    series_col = cols.get("SERIES")
    list_col = cols.get("DATE OF LISTING")
    isin_col = cols.get("ISIN NUMBER")

    if not sym_col:
        return pd.DataFrame(columns=MASTER_COLUMNS)

    rows = []
    for _, r in raw_df.iterrows():
        sym = str(r[sym_col]).strip()
        if not sym or sym.lower() == "nan":
            continue
        series = str(r[series_col]).strip() if series_col else "EQ"
        list_dt = pd.to_datetime(r[list_col], errors="coerce") if list_col else pd.NaT
        rows.append(
            {
                "symbol": sym,
                "yahoo_symbol": f"{sym}.NS",
                "isin": str(r[isin_col]).strip() if isin_col else "",
                "company_name": str(r[name_col]).strip() if name_col else sym,
                "series": series,
                "listing_date": list_dt.strftime("%Y-%m-%d") if pd.notna(list_dt) else None,
                "delisting_date": None,
                "status": "ACTIVE",
                "membership_type": "CURRENT_LISTED",
                "previous_symbol": None,
                "corporate_event_note": None,
                "source": source,
                "retrieved_at": retrieved_at,
            }
        )
    return pd.DataFrame(rows, columns=MASTER_COLUMNS)


def build_nse_symbol_master(
    fetch_live_nse: bool = True,
    delisted_csv_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Build and persist the NSE Symbol Master (active + historical/delisted/corporate events)."""
    out_dir = Path(output_dir) if output_dir is not None else UNIVERSE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(tz=IST).isoformat(timespec="seconds")

    active_df = pd.DataFrame(columns=MASTER_COLUMNS)

    # 1. Try live NSE official EQUITY_L.csv
    if fetch_live_nse:
        try:
            resp = requests.get(NSE_EQUITY_CSV_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if resp.status_code == 200 and "SYMBOL" in resp.text:
                raw = pd.read_csv(StringIO(resp.text))
                active_df = _parse_nse_equity_csv(raw, source="nse_official_equity_l", retrieved_at=now_str)
        except Exception:
            pass

    # 2. Fallback to cached nse_equity_master.csv if present
    local_csv = DATA_DIR / "nse_equity_master.csv"
    if active_df.empty and local_csv.exists():
        try:
            cached = pd.read_csv(local_csv)
            if "SYMBOL" in [c.strip().upper() for c in cached.columns]:
                active_df = _parse_nse_equity_csv(cached, source="nse_cached_equity_l", retrieved_at=now_str)
            elif "symbol" in cached.columns:
                rows = []
                for _, r in cached.iterrows():
                    ys = str(r["symbol"]).strip()
                    sym = ys.replace(".NS", "")
                    rows.append(
                        {
                            "symbol": sym,
                            "yahoo_symbol": ys if "." in ys else f"{sym}.NS",
                            "isin": "",
                            "company_name": str(r.get("name", sym)),
                            "series": "EQ",
                            "listing_date": None,
                            "delisting_date": None,
                            "status": "ACTIVE",
                            "membership_type": "CURRENT_LISTED",
                            "previous_symbol": None,
                            "corporate_event_note": None,
                            "source": "cached_universe_csv",
                            "retrieved_at": now_str,
                        }
                    )
                active_df = pd.DataFrame(rows, columns=MASTER_COLUMNS)
        except Exception:
            pass

    # 3. Minimum fallback from DEFAULT_UNIVERSE if offline and no local CSV
    if active_df.empty:
        rows = []
        for sec, syms in DEFAULT_UNIVERSE.items():
            if sec == "Indices (F&O)":
                continue
            for ys in syms:
                sym = ys.replace(".NS", "")
                rows.append(
                    {
                        "symbol": sym,
                        "yahoo_symbol": ys,
                        "isin": "",
                        "company_name": sym,
                        "series": "EQ",
                        "listing_date": None,
                        "delisting_date": None,
                        "status": "ACTIVE",
                        "membership_type": "CURRENT_LISTED",
                        "previous_symbol": None,
                        "corporate_event_note": None,
                        "source": "default_universe_baseline",
                        "retrieved_at": now_str,
                    }
                )
        active_df = pd.DataFrame(rows, columns=MASTER_COLUMNS)

    # 4. Add verified historical/delisted/corporate-event records
    hist_rows = [{**ev, "retrieved_at": now_str} for ev in KNOWN_NSE_CORPORATE_EVENTS]
    env_delisted = os.getenv("NSE_DELISTED_CSV")
    delisted_path = delisted_csv_path or (Path(env_delisted) if env_delisted else None)
    if delisted_path is not None and delisted_path.exists():
        ext = pd.read_csv(delisted_path)
        for _, r in ext.iterrows():
            sym = str(r.get("symbol", "")).strip()
            if not sym:
                continue
            hist_rows.append(
                {
                    "symbol": sym,
                    "yahoo_symbol": f"{sym}.NS",
                    "isin": str(r.get("isin", "")),
                    "company_name": str(r.get("company_name", sym)),
                    "series": str(r.get("series", "EQ")),
                    "listing_date": str(r["listing_date"]) if pd.notna(r.get("listing_date")) else None,
                    "delisting_date": str(r["delisting_date"]) if pd.notna(r.get("delisting_date")) else None,
                    "status": str(r.get("status", "DELISTED")),
                    "membership_type": "HISTORICAL_VERIFIED",
                    "previous_symbol": str(r["previous_symbol"]) if pd.notna(r.get("previous_symbol")) else None,
                    "corporate_event_note": str(r.get("corporate_event_note", "External delisted CSV")),
                    "source": "external_delisted_csv",
                    "retrieved_at": now_str,
                }
            )
    hist_df = pd.DataFrame(hist_rows, columns=MASTER_COLUMNS)

    master = pd.concat([active_df, hist_df], ignore_index=True)
    # Deduplicate keeping ACTIVE first or HISTORICAL_VERIFIED if delisted
    master = master.drop_duplicates(subset=["yahoo_symbol", "status"], keep="first").reset_index(drop=True)

    master.to_parquet(out_dir / "nse_symbol_master.parquet", engine="pyarrow", index=False)
    meta = {
        "total_records": len(master),
        "active_count": int((master["status"] == "ACTIVE").sum()),
        "historical_or_delisted_count": int((master["membership_type"] == "HISTORICAL_VERIFIED").sum()),
        "with_listing_date": int(master["listing_date"].notna().sum()),
        "retrieved_at": now_str,
    }
    (out_dir / "nse_symbol_master.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return master


def filter_by_listing_window(
    df: pd.DataFrame,
    listing_date: Optional[str] = None,
    delisting_date: Optional[str] = None,
) -> pd.DataFrame:
    """Enforce listing and delisting date boundaries so pre-IPO or post-delisting rows are excluded."""
    if df is None or df.empty or "timestamp" not in df.columns:
        return df

    work = df.copy()
    ts = pd.to_datetime(work["timestamp"])
    mask = pd.Series(True, index=work.index)
    if listing_date:
        list_ts = pd.Timestamp(listing_date, tz=ts.dt.tz) if ts.dt.tz is not None else pd.Timestamp(listing_date)
        mask &= ts >= list_ts
    if delisting_date:
        delist_ts = pd.Timestamp(delisting_date, tz=ts.dt.tz) if ts.dt.tz is not None else pd.Timestamp(delisting_date)
        mask &= ts <= delist_ts
    return work.loc[mask].reset_index(drop=True)
