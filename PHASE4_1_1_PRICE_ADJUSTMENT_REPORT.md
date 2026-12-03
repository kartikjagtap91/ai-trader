# PHASE 4.1.1 — Price Adjustment Audit Report

**Branch:** `phase-4-1-1-corporate-action-audit`  
**Scope:** Adjustment state of existing OHLCV data, double-adjustment protection, volume scaling, and price-return vs. total-return separation.

---

## 1. Current OHLCV Adjustment State

Inspection of [core/data/yfinance_provider.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/yfinance_provider.py) and [core/data/data_validator.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/data_validator.py) establishes:
- `YFinanceProvider.fetch_ohlcv()` calls `ticker.history(period=period, interval=interval, auto_adjust=False)`.
- Under `auto_adjust=False`, Yahoo Finance returns:
  - `open`, `high`, `low`, `close`: **split-adjusted** (for splits/bonuses known to Yahoo) and **NOT dividend-adjusted**.
  - `adj_close`: **split + dividend-adjusted** (confirmed across `85` of `174` scanned symbols with `449` step divergences > `0.5%` between `adj_close` and `close`).
- `standardize_ohlcv_df()` preserves `adj_close` when present, but drops `Dividends` and `Stock Splits` columns during schema normalization.

---

## 2. Reproducible Adjustment & Accounting Design

Implemented in [core/data/corporate_actions.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/corporate_actions.py):

1. **Raw Preservation:** `apply_split_bonus_adjustments(raw_df, events)` always operates on a `.copy()` of `raw_df` and never mutates the input DataFrame or `data/raw_parquet/`.
2. **Consistent OHLC + Volume Scaling:** For each verified `split` or `bonus` with share multiplier $F = \text{new\_shares} / \text{old\_shares}$ (e.g., 2:1 split $\rightarrow F=2.0$, 1:1 bonus $\rightarrow F=2.0$), all rows strictly before `ex_date` have `open`, `high`, `low`, `close` divided by $F$ and `volume` multiplied by $F$, preserving share turnover ($\text{close} \times \text{volume}$).
3. **Double-Adjustment Guard:** `apply_split_bonus_adjustments()` tracks `attrs["is_split_adjusted"]` and `attrs["is_bonus_adjusted"]`. Re-running adjustment on an already-adjusted series returns `double_adjustment_prevented=True` and leaves prices and volumes untouched.
4. **Quarantine Gate:** Events with `reliability_status != "verified"` (`conflicting`, `quarantined`, `missing_details`, `inferred_unverified`) are skipped and recorded in `quarantined_events` without modifying historical prices.
5. **Price Return vs. Dividend Total Return:**
   - `compute_total_return_series()` computes `price_return` and `price_index` separately from `dividend_cash`, `total_return`, and `total_return_index`.
   - `compute_ca_aware_trade_return()` evaluates `T+1 Open -> T+H Close` on split/bonus-adjusted executable prices while accounting for ex-date `dividend_cash` separately (`price_return`, `dividend_return`, `total_return_gross`, `total_return_net`).
