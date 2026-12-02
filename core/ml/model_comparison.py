"""Multi-model comparison, out-of-sample selection, and probability calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.ml.dataset_builder import FEATURE_COLUMNS
from core.ml.validation import EvaluationReport, evaluate_predictions, purged_walk_forward_splits


@dataclass
class ModelCandidateSpec:
    name: str
    clf_factory: Callable[[], Any]
    reg_factory: Callable[[], Any]
    available: bool = True
    note: str = "installed"


@dataclass
class ModelComparisonResult:
    horizon: int
    best_model_name: str
    clf_pipeline: Any
    reg_pipeline: Any
    calibrator: Optional[IsotonicRegression]
    reports: List[EvaluationReport] = field(default_factory=list)
    unavailable_models: Dict[str, str] = field(default_factory=dict)
    oof_downside_p20_pct: float = -4.0
    reliability_score: float = 0.0


def get_available_model_specs() -> Tuple[List[ModelCandidateSpec], Dict[str, str]]:
    """Build model registry: LogisticRegression, RandomForest, HistGBM + optional XGB/LGBM/CatBoost."""
    specs: List[ModelCandidateSpec] = [
        ModelCandidateSpec(
            name="LogisticRegression",
            clf_factory=lambda: LogisticRegression(max_iter=500, C=0.5, random_state=42),
            reg_factory=lambda: Ridge(alpha=5.0, random_state=42),
        ),
        ModelCandidateSpec(
            name="RandomForest",
            clf_factory=lambda: RandomForestClassifier(
                n_estimators=100, max_depth=5, min_samples_leaf=12, random_state=42, n_jobs=1
            ),
            reg_factory=lambda: RandomForestRegressor(
                n_estimators=100, max_depth=5, min_samples_leaf=12, random_state=42, n_jobs=1
            ),
        ),
        ModelCandidateSpec(
            name="HistGradientBoosting",
            clf_factory=lambda: HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.05, max_iter=100, min_samples_leaf=20, random_state=42
            ),
            reg_factory=lambda: HistGradientBoostingRegressor(
                max_depth=4, learning_rate=0.05, max_iter=100, min_samples_leaf=20, random_state=42
            ),
        ),
    ]
    unavailable: Dict[str, str] = {}

    try:
        from xgboost import XGBClassifier, XGBRegressor  # type: ignore

        specs.append(
            ModelCandidateSpec(
                name="XGBoost",
                clf_factory=lambda: XGBClassifier(
                    n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42, eval_metric="logloss"
                ),
                reg_factory=lambda: XGBRegressor(
                    n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42
                ),
            )
        )
    except ImportError:
        unavailable["XGBoost"] = "not_installed (optional)"

    try:
        from lightgbm import LGBMClassifier, LGBMRegressor  # type: ignore

        specs.append(
            ModelCandidateSpec(
                name="LightGBM",
                clf_factory=lambda: LGBMClassifier(
                    n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1
                ),
                reg_factory=lambda: LGBMRegressor(
                    n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1
                ),
            )
        )
    except ImportError:
        unavailable["LightGBM"] = "not_installed (optional)"

    try:
        from catboost import CatBoostClassifier, CatBoostRegressor  # type: ignore

        specs.append(
            ModelCandidateSpec(
                name="CatBoost",
                clf_factory=lambda: CatBoostClassifier(iterations=120, depth=4, learning_rate=0.05, random_seed=42, verbose=0),
                reg_factory=lambda: CatBoostRegressor(iterations=120, depth=4, learning_rate=0.05, random_seed=42, verbose=0),
            )
        )
    except ImportError:
        unavailable["CatBoost"] = "not_installed (optional)"

    return specs, unavailable


def _make_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _compute_reliability_score(rep: EvaluationReport) -> float:
    """Summarize out-of-sample reliability (0 to 100) from AUC, Brier, calibration, and Sharpe."""
    auc_part = max(0.0, min(1.0, (rep.roc_auc - 0.45) / 0.25)) * 35.0
    brier_part = max(0.0, min(1.0, (0.30 - rep.brier_score) / 0.15)) * 25.0
    cal_part = max(0.0, min(1.0, (0.15 - rep.calibration_ece) / 0.15)) * 20.0
    sharpe_part = max(0.0, min(1.0, (rep.sharpe_ratio + 0.5) / 2.5)) * 20.0
    return round(auc_part + brier_part + cal_part + sharpe_part, 1)


def train_and_compare_horizon(
    dataset: pd.DataFrame,
    horizon: int,
    n_splits: int = 4,
    feature_cols: Optional[List[str]] = None,
) -> ModelComparisonResult:
    """Run purged walk-forward comparison for a single horizon, calibrate OOF probs, and refit best model."""
    cols = feature_cols or FEATURE_COLUMNS
    target_cls = f"target_up_{horizon}d"
    target_reg = f"target_net_ret_{horizon}d"

    work = dataset.dropna(subset=[target_cls, target_reg]).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    if len(work) < 120:
        raise ValueError(f"Insufficient labeled samples ({len(work)}) for {horizon}d horizon training.")

    splits = purged_walk_forward_splits(work["timestamp"], n_splits=n_splits, horizon_days=horizon, embargo_days=2)
    if not splits:
        raise ValueError(f"Unable to construct purged walk-forward splits for {horizon}d horizon.")

    specs, unavailable = get_available_model_specs()
    reports: List[EvaluationReport] = []
    oof_store: Dict[str, Tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}

    for spec in specs:
        oof_frames: List[pd.DataFrame] = []
        oof_probs: List[np.ndarray] = []
        oof_rets: List[np.ndarray] = []

        for train_idx, val_idx in splits:
            tr = work.iloc[train_idx]
            va = work.iloc[val_idx]

            X_tr = tr[cols].values
            y_tr_cls = tr[target_cls].astype(int).values
            y_tr_reg = tr[target_reg].astype(float).values
            X_va = va[cols].values

            if len(np.unique(y_tr_cls)) < 2:
                continue

            clf_pipe = _make_pipeline(spec.clf_factory())
            reg_pipe = _make_pipeline(spec.reg_factory())

            clf_pipe.fit(X_tr, y_tr_cls)
            reg_pipe.fit(X_tr, y_tr_reg)

            probs = clf_pipe.predict_proba(X_va)[:, 1]
            pred_r = reg_pipe.predict(X_va)

            oof_frames.append(va)
            oof_probs.append(probs)
            oof_rets.append(pred_r)

        if not oof_frames:
            continue

        val_all = pd.concat(oof_frames, ignore_index=True)
        probs_all = np.concatenate(oof_probs)
        rets_all = np.concatenate(oof_rets)

        # Fit out-of-sample isotonic calibrator on first half of OOF, evaluate on second half (or full OOF if small)
        split_cal = max(20, len(val_all) // 2)
        if len(val_all) >= 60 and len(np.unique(val_all[target_cls].iloc[:split_cal])) >= 2:
            cal_eval = IsotonicRegression(out_of_bounds="clip")
            cal_eval.fit(probs_all[:split_cal], val_all[target_cls].iloc[:split_cal].values)
            eval_df = val_all.iloc[split_cal:].reset_index(drop=True)
            eval_probs = cal_eval.predict(probs_all[split_cal:])
            eval_rets = rets_all[split_cal:]
        else:
            eval_df = val_all
            eval_probs = probs_all
            eval_rets = rets_all

        rep = evaluate_predictions(eval_df, eval_probs, eval_rets, horizon=horizon, model_name=spec.name)
        reports.append(rep)
        oof_store[spec.name] = (val_all, probs_all, rets_all)

    if not reports:
        raise RuntimeError(f"No model produced valid out-of-sample splits for {horizon}d horizon.")

    # Select best model by out-of-sample reliability (ROC-AUC, Brier, ECE, Sharpe)
    reports.sort(key=lambda r: _compute_reliability_score(r), reverse=True)
    best_rep = reports[0]
    best_spec = next(s for s in specs if s.name == best_rep.model_name)

    # Fit final isotonic calibrator strictly on best model's OOF predictions
    val_all_best, probs_all_best, _ = oof_store[best_spec.name]
    calibrator = None
    if len(probs_all_best) >= 30 and len(np.unique(val_all_best[target_cls])) >= 2:
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(probs_all_best, val_all_best[target_cls].astype(int).values)

    # Empirical 20th percentile downside from OOF realized net returns
    oof_downside_p20 = float(np.percentile(val_all_best[target_reg].values, 20) * 100.0)

    # Refit final production pipelines on full labeled training dataset
    final_clf = _make_pipeline(best_spec.clf_factory())
    final_reg = _make_pipeline(best_spec.reg_factory())
    final_clf.fit(work[cols].values, work[target_cls].astype(int).values)
    final_reg.fit(work[cols].values, work[target_reg].astype(float).values)

    return ModelComparisonResult(
        horizon=horizon,
        best_model_name=best_spec.name,
        clf_pipeline=final_clf,
        reg_pipeline=final_reg,
        calibrator=calibrator,
        reports=reports,
        unavailable_models=unavailable,
        oof_downside_p20_pct=round(min(-0.5, oof_downside_p20), 2),
        reliability_score=_compute_reliability_score(best_rep),
    )
