# PHASE 4.1.1 — Corporate Action Audit Report

**Branch:** `phase-4-1-1-corporate-action-audit`  
**Scope:** Historical OHLCV & corporate action integrity audit across the Phase 4.1 NSE dataset (`data/raw_parquet/`).  
**Code Added:** [core/data/corporate_actions.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/corporate_actions.py)

---

## 1. Summary of Observed Numbers

| Metric | Observed Value | Notes |
| --- | ---: | --- |
| Raw Parquet symbols scanned | 174 | All files in `data/raw_parquet/` |
| Symbols with `adj_close` vs `close` divergence (>0.5%) | 85 | Indicates dividend / CA adjustments present in `adj_close` |
| Total `adj_close` step events (>0.5%) | 449 | Detected across the 85 symbols |
| Known NSE events in `KNOWN_NSE_CORPORATE_EVENTS` | 8 | Mergers, symbol changes, delistings (`missing_details` where ratio/ISIN absent) |
| Overnight price jumps > 20% | 8 | Across 7 symbols (`ABFRL.NS`, `ABINFRA.NS`, `ACL.NS`, `AHLADA.NS`, `AKSHAR.NS`, `TRENT.NS`, `VEDL.NS`) |
| Verified matched overnight jumps | 0 | No verified split/demerger ratios present in local registry for those dates |
| Unexplained / uncertain jumps quarantined | 8 | Quarantined rather than auto-modified |
| Registry conflicts detected | 0 | No conflicting multi-source ratios in local registry |

---

## 2. Corporate Action Types & Metadata Schema

`CorporateActionEvent` in [core/data/corporate_actions.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/corporate_actions.py) records:
- `symbol`, `company_name`, `isin`
- `event_type`: `split`, `bonus`, `rights`, `dividend`, `merger`, `demerger`, `symbol_change`, `other`
- `announcement_date`, `ex_date`, `record_date`
- `ratio_or_amount`, `numerator`, `denominator`
- `source`, `retrieved_at`, `reliability_status` (`verified`, `inferred_unverified`, `conflicting`, `quarantined`, `missing_details`), `notes`

Missing fields (such as `isin`, `announcement_date`, `record_date`, or `ratio_or_amount` when absent from `KNOWN_NSE_CORPORATE_EVENTS`) are preserved as `None` and never fabricated.

---

## 3. Quarantined Overnight Jumps (> 20%)

Because `raw_parquet` was saved via `standardize_ohlcv_df()` (which stripped Yahoo Finance's `Dividends` and `Stock Splits` columns) and `KNOWN_NSE_CORPORATE_EVENTS` does not contain demerger/split ratios for these dates, all 8 jumps below are quarantined until verified against exchange corporate-action records:

| Symbol | Trade Date | Overnight Return | Volume Ratio | Status |
| --- | --- | ---: | ---: | --- |
| `ABFRL.NS` | `2025-05-22` | -63.56% | 2.158x | `unmatched` (quarantined) |
| `ABINFRA.NS` | `2023-03-03` | +20.72% | `null` | `unmatched` (quarantined) |
| `ABINFRA.NS` | `2023-03-14` | +32.67% | `null` | `unmatched` (quarantined) |
| `ACL.NS` | `2023-05-10` | -44.55% | `null` | `unmatched` (quarantined) |
| `AHLADA.NS` | `2024-05-27` | +20.00% | 4.785x | `unmatched` (quarantined) |
| `AKSHAR.NS` | `2024-08-14` | -32.77% | 1.383x | `unmatched` (quarantined) |
| `TRENT.NS` | `2026-01-01` | -33.33% | 1.318x | `unmatched` (quarantined) |
| `VEDL.NS` | `2026-04-30` | -62.58% | 1.350x | `unmatched` (quarantined) |

---

## 4. Do Existing Historical ML Targets Need Rebuilding?

**Yes, selectively / conditionally:**
1. **Unadjusted demergers/restructuring events:** Any symbol with an unverified or unadjusted corporate restructuring discontinuity (such as the 7 symbols / 8 jump dates above) should be excluded or rebuilt once authoritative split/demerger ratios are verified, because a `-62%` to `-64%` demerger drop in `open`/`close` would otherwise pollute `target_net_ret_{H}d`.
2. **Dividend-inclusive total returns:** Existing `dataset_builder.py` targets (`exit_close / entry_open - 1 - cost`) measure **price return** on Yahoo split-adjusted OHLC. If dividend-inclusive total returns are required in Phase 4+, targets must incorporate ex-date `dividend_cash` via `compute_ca_aware_trade_return()`.
3. **Raw data preservation:** No files in `data/raw_parquet/` were modified or deleted during this audit.
