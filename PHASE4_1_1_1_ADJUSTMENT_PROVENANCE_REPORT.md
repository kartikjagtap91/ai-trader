# PHASE 4.1.1.1 — Yahoo Price Adjustment Provenance & Double-Adjustment Safety Report

**Branch:** `phase-4-1-1-1-adjustment-safety`  
**Base Commit:** `d8d65e5` (`phase-4-1-1-corporate-action-audit`)  
**Scope:** Persistent `price_basis` provenance across provider fetch, standardization, Parquet storage, cache reloads, incremental merges, and `apply_split_bonus_adjustments()`.

---

## 1. What Changed

1. **[core/data/data_validator.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/data_validator.py)**
   - Added canonical price-basis constants: `PRICE_BASIS_YFINANCE_SPLIT` (`"yfinance_split_adjusted"`), `PRICE_BASIS_YFINANCE_AUTO` (`"yfinance_auto_adjusted"`), `PRICE_BASIS_RAW_UNADJUSTED` (`"raw_unadjusted"`), `PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED` (`"pipeline_split_adjusted"`), and `PRICE_BASIS_UNKNOWN` (`"unknown"`).
   - Updated `standardize_ohlcv_df(..., price_basis=None)` to persist a `price_basis` column whenever `price_basis` is provided, already present as a column, or present in `df.attrs`, while preserving `REQUIRED_COLUMNS` compatibility for legacy callers that pass no `price_basis`.
   - Mirrored `price_basis`, `is_split_adjusted`, `is_dividend_adjusted`, and `has_executable_ohlc` in `df.attrs` without relying solely on `attrs`.

2. **[core/data/yfinance_provider.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/yfinance_provider.py)**
   - `YFinanceProvider.fetch_ohlcv()` now tags `auto_adjust=False` responses with `price_basis="yfinance_split_adjusted"` (keeping `adj_close` separate from executable `open/high/low/close`).
   - When `auto_adjust=False` returns empty and the `auto_adjust=True` fallback is used, it emits an explicit `UserWarning` and tags `price_basis="yfinance_auto_adjusted"` (`has_executable_ohlc=False`), preventing dividend-adjusted OHLC from being silently treated as executable prices.

3. **[core/data/data_cache.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/data_cache.py)** & **[core/data/historical_pipeline.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/historical_pipeline.py)**
   - `MarketDataCache.write()` persists `price_basis` both as a Parquet column and in `.meta.json` (`"mixed"` if multiple bases appear in one series).
   - `MarketDataCache.read()` preserves the Parquet `price_basis` column or falls back to `.meta.json`; legacy cache files without `price_basis` in either Parquet or `.meta.json` are explicitly marked `"unknown"` (never guessed as raw).
   - `MarketDataCache.merge_incremental()` preserves row-level `price_basis` across incremental appends.
   - `run_resumable_historical_collection()` records `price_basis` in `collection_manifest.json` alongside raw Parquet files.

4. **[core/data/corporate_actions.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/corporate_actions.py)**
   - Updated `inspect_price_adjustment_state()` to read the persistent `price_basis` column first (falling back to `attrs`, defaulting to `"unknown"`).
   - Updated `apply_split_bonus_adjustments()` to return explicit `adjustment_status`:
     - `"refused_already_adjusted"` (`double_adjustment_prevented=True`) when `price_basis` is `yfinance_split_adjusted`, `yfinance_auto_adjusted`, or `pipeline_split_adjusted` (even if `df.attrs` is empty).
     - `"refused_unknown_provenance"` when `price_basis` is `unknown` or mixed.
     - `"applied"` only when `price_basis == "raw_unadjusted"` (or `allow_already_adjusted=True`), transitioning the output copy's `price_basis` to `"pipeline_split_adjusted"` while leaving the input DataFrame untouched.

---

## 2. Provenance Semantics

| `price_basis` | Split/Bonus Adjusted? | Dividend Adjusted? | Executable OHLC? | `apply_split_bonus_adjustments()` |
| --- | --- | --- | --- | --- |
| `raw_unadjusted` | No | No | Yes | Allowed once $\rightarrow$ `pipeline_split_adjusted` |
| `pipeline_split_adjusted` | Yes | No | Yes | Refused (`refused_already_adjusted`) |
| `yfinance_split_adjusted` | Yes (by Yahoo) | No (only `adj_close`) | Yes | Refused (`refused_already_adjusted`) |
| `yfinance_auto_adjusted` | Yes (by Yahoo) | Yes | **No** | Refused (`refused_already_adjusted`) |
| `unknown` / mixed | Unknown | Unknown | Unknown | Refused (`refused_unknown_provenance`) |

---

## 3. Cache Compatibility

- Existing Phase 4.1 Parquet files (`data/raw_parquet/` and `data/parquet_cache/`) written before this change do not have a `price_basis` column or `.meta.json` field; `MarketDataCache.read()` and `inspect_price_adjustment_state()` classify them as `"unknown"` rather than guessing, and refuse unsafe split/bonus re-adjustment.
- Newly written or incrementally updated Parquet files persist `price_basis` as a native Parquet column and in `.meta.json`.

---

## 4. Tests and Results

Executed:
`python -m pytest -v tests/test_phase4_1_1_1_adjustment_provenance.py tests/test_phase4_1_1_corporate_actions.py tests/test_phase4_1_data_foundation.py tests/test_phase1_data_and_backtest.py tests/test_phase3_1_audit.py`

- **Result:** **34 passed** in `26.00s` (0 failed, 0 skipped), including all 8 new deterministic tests in [tests/test_phase4_1_1_1_adjustment_provenance.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/tests/test_phase4_1_1_1_adjustment_provenance.py).

---

## 5. Remaining Limitations

- Jump/corporate-action target quarantine in `dataset_builder.py` and dividend total-return integration in `dataset_builder.py` / `oos_validator.py` remain intentionally out of scope for Task 1 and will be addressed in subsequent Phase 4.1.1.x tasks.
- Existing pre-Task-1 files in `data/raw_parquet/` and `data/parquet_cache/` were not rewritten and therefore remain marked `"unknown"` until refreshed.
