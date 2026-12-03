# PHASE 4.1.1 — NSE Calendar Validation Report

**Branch:** `phase-4-1-1-corporate-action-audit`  
**Scope:** Integrity audit of `data/universe/nse_trading_calendar.parquet` using `audit_calendar_integrity()` in [core/data/nse_calendar.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/nse_calendar.py).

---

## 1. Observed Audit Results

| Metric | Observed Value |
| --- | --- |
| Start date | `2021-12-02` |
| End date | `2026-12-02` |
| Total trading days | `1,236` |
| Duplicate dates | `0` |
| Chronologically sorted | `True` |
| Weekend sessions | `1` (`2025-02-01`) |
| Known special sessions | `1` (`2025-02-01` — Union Budget Saturday session) |
| Unexpected weekend sessions | `0` |
| Weekday holidays detected | `70` |
| Missing sessions vs reference (`^NSEI` + equity union) | `0` |
| Authoritative exchange calendar verified | `False` |

---

## 2. Explicit Limitation

`nse_trading_calendar.parquet` is **inferred from historical price series (`^NSEI` and liquid equities)** and is **NOT an authoritative NSE exchange holiday master**.

Because no local authoritative NSE historical session/holiday file was bundled in the repository:
- If both `^NSEI` and all sampled equities lacked data on a genuine exchange session, that session would appear as an inferred weekday holiday.
- Conversely, `audit_calendar_integrity()` now accepts an explicit `authoritative_sessions` list/set so that once an official NSE session/holiday master is supplied, `missing_sessions_vs_authoritative` and `extra_sessions_vs_authoritative` are reported deterministically.
