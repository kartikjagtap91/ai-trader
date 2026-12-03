# PHASE 4.1.1.1, Task 2 — Corporate-Action Jump Quarantine in ML Targets

**Branch:** `phase-4-1-1-2-ml-target-quarantine`  
**Base Commit:** `8748f47` (`phase-4-1-1-1-adjustment-safety`)  
**Scope:** Prevent ML training, calibration, validation, and ranking targets from using holding windows contaminated by unexplained or unverified corporate-action discontinuities.

---

## 1. Quarantine Mechanism Reused & Extended

- **Reused & Unified:** Extended [core/data/corporate_actions.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/data/corporate_actions.py) with `QuarantinedJumpEvent` (recording `symbol`, `event_date`, `reason`, `verification_status`, `source`, `overnight_return`, `evidence`) and `detect_quarantined_jumps_for_df()`, which is now shared by both `audit_historical_corporate_actions()` and `dataset_builder.py`.
- **Event Classification Rules:**
  1. **Verified Corporate Action** (`reliability_status == "verified"` in `CorporateActionRegistry`): **NOT** treated as an unexplained discontinuity; target windows remain valid according to their verified price provenance.
  2. **Unverified / Conflicting Corporate Action** (`reliability_status` in `{"conflicting", "quarantined", "missing_details", "inferred_unverified"}`): **Quarantined** with the event's `verification_status` and `source`.
  3. **Unexplained Discontinuity** (`|open[t] / close[t-1] - 1| > 20%` with no verified CA match in `CorporateActionRegistry`): **Quarantined** with `verification_status="unexplained_discontinuity"`.
  4. **Ordinary Market Movements** (`<= 20%` overnight move): **Not** quarantined.

---

## 2. Target Exclusion & Downstream Propagation

- In [core/ml/dataset_builder.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/core/ml/dataset_builder.py), `compute_stock_features()` and `build_multi_stock_dataset()` accept `quarantined_events`, `corporate_action_registry`, and `quarantine_unexplained_jumps=True`.
- For each horizon `H` in `[1, 3, 5, 10, 15, 20, 30]` with `entry_date` (`T+1 Open`) and `exit_date` (`T+H Close`):
  - If any quarantined `event_date` for that `symbol` satisfies **`entry_date < event_date <= exit_date`**, both `target_net_ret_{H}d` and `target_up_{H}d` are set to `NaN`.
  - Events on `entry_date` (`event_date == entry_date`, before `T+1 Open`) or after `exit_date` (`event_date > exit_date`) are **not** excluded.
- **Downstream Training / Calibration / Validation / Ranking:**
  - `core/ml/model_comparison.py`, `core/ml/oos_validator.py` (`run_three_way_oos_validation` and `simulate_non_overlapping_portfolio`), and `core/ml/predictor.py` all filter via `.dropna(subset=[target_up_{H}d, target_net_ret_{H}d])` / `.notna()`, so quarantined observations are automatically excluded from training, calibration, validation, and portfolio ranking while preserving unaffected horizons and unaffected symbols.
- `work.attrs["quarantine_summary"]` and `pooled.attrs["quarantine_summary"]` record the exact `QuarantinedJumpEvent` list and per-horizon exclusion counts.

---

## 3. Before / After Affected Observation Counts (7 Audit Symbols)

Measured directly on the 7 Phase 4.1 symbols (`ABFRL.NS`, `ABINFRA.NS`, `ACL.NS`, `AHLADA.NS`, `AKSHAR.NS`, `TRENT.NS`, `VEDL.NS`) in `data/raw_parquet/` across the 8 detected unexplained jumps:

| Horizon | Valid Targets Before | Valid Targets After | Excluded Observations |
| --- | ---: | ---: | ---: |
| `1d` | 8,525 | 8,525 | **0** |
| `3d` | 8,509 | 8,493 | **16** |
| `5d` | 8,495 | 8,463 | **32** |
| `10d` | 8,460 | 8,391 | **69** |
| `15d` | 8,425 | 8,321 | **104** |
| `20d` | 8,390 | 8,251 | **139** |
| `30d` | 8,320 | 8,111 | **209** |
| **Total** | **59,124** | **58,555** | **569** |

> **Note:** Sum of per-event `(H - 1)` across 8 events is `616`, while unique excluded target observations is **`569`** because `ABINFRA.NS` has two jumps 7 trading days apart (`2023-03-03` and `2023-03-14`), creating `47` overlapping windows (`3` at `10d`, `8` at `15d`, `13` at `20d`, `23` at `30d`) that are each excluded once.

---

## 4. Tests and Results

Executed:
`python -m pytest -v tests/test_phase4_1_1_2_ml_target_quarantine.py tests/test_phase4_1_1_corporate_actions.py tests/test_phase4_1_1_1_adjustment_provenance.py tests/test_phase2_ml.py tests/test_phase3_4_date_alignment.py`

- **Result:** **31 passed** in `22.71s` (0 failed, 0 skipped), including all 6 test functions covering the 9 deterministic scenarios in [tests/test_phase4_1_1_2_ml_target_quarantine.py](file:///C:/Users/Kartik%20jagtap/.gemini/antigravity/scratch/ai-trader/tests/test_phase4_1_1_2_ml_target_quarantine.py).

---

## 5. Remaining Limitations

- Genuine extreme overnight market moves exceeding `20%` with no corporate action will be conservatively quarantined unless an explicit verified override or market-move classification is added to `CorporateActionRegistry`.
- Dividend total-return accounting remains intentionally out of scope for Task 2.
