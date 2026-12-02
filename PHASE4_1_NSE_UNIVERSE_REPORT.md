# AI Trader 2.0 — Phase 4.1 NSE Universe Report (`PHASE4_1_NSE_UNIVERSE_REPORT.md`)

**Branch:** `phase-4-1-nse-data-foundation`  
**Date:** 2026-12-02

---

## 1. NSE Equity Symbol Master Summary

Implemented in [nse_universe_master.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/nse_universe_master.py) and persisted locally (outside Git) at `data/universe/nse_symbol_master.parquet`.

| Metric | Observed Count |
|---|---:|
| **Total Symbols Discovered** | **2,648** |
| **Active Current Listed (`CURRENT_LISTED`)** | **2,640** (from official NSE `EQUITY_L.csv`) |
| **Historical / Delisted / Corporate-Event Records (`HISTORICAL_VERIFIED`)** | **8** (`nse_corporate_registry`) |
| **Records with Verified `listing_date`** | **2,648** |
| **Delisted / Historical Symbols with Usable Price Data** | **1** (`JETAIRWAYS.NS` up to `2024-11-07`) |

---

## 2. Historical Membership, Mergers, Renames & Delistings

Today's active NSE constituents (`CURRENT_LISTED`) are strictly distinguished from `HISTORICAL_VERIFIED` records:
- **Mergers / Renames:** `HDFC` → `HDFCBANK` (`2023-07-13`), `MINDTREE` → `LTIM` (`2022-11-24`), `IDFC` → `IDFCFIRSTB` (`2024-10-10`), `CADILAHC` → `ZYDUSLIFE` (`2022-02-24`), `ZOMATO` → `ETERNAL` (`2025-04-09`).
- **Delisted / Suspended / Inactive:** `DHFL` (`2021-06-14`), `SREINFRA` (`2023-08-29`), `JETAIRWAYS` (`2024-11-07`).
- **Listing/Delisting Boundary Enforcement:** `filter_by_listing_window(df, listing_date, delisting_date)` clips all OHLCV rows to `[listing_date, delisting_date]`.

---

## 3. Source Limitations (Honest Disclosure)
- Free public Yahoo Finance (`yfinance`) drops historical price feeds for most delisted/merged NSE tickers (`HDFC.NS`, `MINDTREE.NS`, `IDFC.NS`, `CADILAHC.NS`, `ZOMATO.NS`, `DHFL.NS`, `SREINFRA.NS` all returned empty/404). Only `JETAIRWAYS.NS` returned usable historical data.
- Full survivorship-bias-free historical constituent archives require a licensed vendor or permitted NSE historical bhavcopy archive (`NSE_DELISTED_CSV` / `NSE_DATA_DIR`). The schema and ingestion hooks are ready for those sources without inventing unavailable coverage.
