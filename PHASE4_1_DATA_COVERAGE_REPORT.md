# AI Trader 2.0 — Phase 4.1 Data Coverage Report (`PHASE4_1_DATA_COVERAGE_REPORT.md`)

**Branch:** `phase-4-1-nse-data-foundation`  
**Date:** 2026-12-02

---

## 1. Historical Collection Summary (`5y` Daily OHLCV)

Executed via `run_resumable_historical_collection()` in [historical_pipeline.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/historical_pipeline.py):

| Metric | Observed Value |
|---|---:|
| **Symbols Attempted** | **184** (`DEFAULT_UNIVERSE` + 8 historical/delisted + 120 active master symbols) |
| **Accepted (Usable Historical Data)** | **152** |
| **Symbols with >= 5 Years (`>= 1,100` sessions)** | **122** |
| **Quarantined (`< 250` sessions / low completeness)** | **21** |
| **Rejected (Invalid OHLC or unavailable feed)** | **11** |
| **Delisted / Historical Symbols with Usable Data** | **1** (`JETAIRWAYS.NS`) |
| **Average Calendar Completeness (Accepted)** | **99.97%** |

---

## 2. Validated NSE Trading Calendar

Implemented in [nse_calendar.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/nse_calendar.py) and integrated into [dataset_builder.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/ml/dataset_builder.py):
- **Date Range Covered:** `2021-12-02` to `2026-12-02`
- **Total Validated Trading Days:** **1,236**
- **Special Weekend Sessions Detected:** `2025-02-01` (Saturday Union Budget special session)

---

## 3. Storage & Resumability Architecture
- **Raw Data Preservation:** Unclipped provider downloads stored in `data/raw_parquet/{symbol}_1d_raw.parquet` (outside Git).
- **Cleaned/Validated Cache:** Stored in `data/parquet_cache/daily/{symbol}_1d.parquet` with `.meta.json` sidecars.
- **Resumable Manifest:** `data/universe/download_manifest.json` tracks per-symbol `quality_status`, `source`, and `retrieved_at`, skipping already-accepted symbols on resume.
