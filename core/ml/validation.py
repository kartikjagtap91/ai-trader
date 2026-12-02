"""Purged chronological walk-forward validation & comprehensive out-of-sample metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EvaluationReport:
    horizon: int
    model_name: str
    n_samples: int
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    brier_score: float
    calibration_ece: float
    precision_at_5: float
    precision_at_10: float
    avg_selected_net_ret_pct: float
    win_rate_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    turnover: float
    buy_and_hold_ret_pct: float
    momentum_baseline_ret_pct: float
    calibration_bins: List[Dict[str, float]] = field(default_factory=list)


def purged_walk_forward_splits(
    timestamps: pd.Series,
    n_splits: int = 4,
    horizon_days: int = 5,
    embargo_days: int = 2,
    min_train_dates: int = 80,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate expanding-window chronological splits with label purging and embargo.

    Ensures every training sample's [t, t + horizon_days] label window ends strictly
    before the validation fold's start date, preventing overlapping-label leakage.
    """
    ts = pd.to_datetime(timestamps).reset_index(drop=True)
    unique_dates = np.sort(ts.unique())
    n_dates = len(unique_dates)
    if n_dates < min_train_dates + n_splits * 10:
        # Fallback to fewer splits if dataset is short
        n_splits = max(2, min(n_splits, (n_dates - min_train_dates) // 10))
    if n_dates < min_train_dates + 15:
        return []

    purge_gap = horizon_days + embargo_days
    val_block = max(10, (n_dates - min_train_dates) // n_splits)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []

    for k in range(n_splits):
        val_start_idx = min_train_dates + k * val_block
        val_end_idx = min(n_dates, val_start_idx + val_block)
        if val_start_idx >= n_dates or val_end_idx <= val_start_idx:
            break

        train_end_idx = val_start_idx - purge_gap
        if train_end_idx < 30:
            continue

        train_cutoff_date = unique_dates[train_end_idx - 1]
        val_start_date = unique_dates[val_start_idx]
        val_end_date = unique_dates[val_end_idx - 1]

        train_mask = (ts <= train_cutoff_date).values
        val_mask = ((ts >= val_start_date) & (ts <= val_end_date)).values

        train_idx = np.where(train_mask)[0]
        val_idx = np.where(val_mask)[0]
        if len(train_idx) >= 50 and len(val_idx) >= 10:
            splits.append((train_idx, val_idx))

    return splits


def _compute_calibration_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 5) -> Tuple[float, List[Dict[str, float]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows: List[Dict[str, float]] = []
    n = len(y_true)
    if n == 0:
        return 0.0, bin_rows

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(probs[mask].mean())
            emp_acc = float(y_true[mask].mean())
            ece += (cnt / n) * abs(emp_acc - avg_conf)
            bin_rows.append(
                {
                    "bin_low": round(float(lo), 2),
                    "bin_high": round(float(hi), 2),
                    "count": cnt,
                    "predicted_prob": round(avg_conf, 3),
                    "actual_win_rate": round(emp_acc, 3),
                }
            )
    return round(float(ece), 4), bin_rows


def evaluate_predictions(
    val_df: pd.DataFrame,
    probs: np.ndarray,
    pred_returns: np.ndarray,
    horizon: int,
    model_name: str,
    prob_threshold: float = 0.55,
) -> EvaluationReport:
    """Compute classification, calibration, ranking (P@5/P@10), and portfolio metrics."""
    y_true = val_df[f"target_up_{horizon}d"].astype(int).values
    y_ret = val_df[f"target_net_ret_{horizon}d"].astype(float).values
    y_pred = (probs >= prob_threshold).astype(int)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    has_two_classes = len(np.unique(y_true)) >= 2
    roc_auc = float(roc_auc_score(y_true, probs)) if has_two_classes else 0.5
    pr_auc = float(average_precision_score(y_true, probs)) if has_two_classes else float(y_true.mean())
    brier = float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0)))
    ece, cal_bins = _compute_calibration_ece(y_true, probs)

    work = val_df[["timestamp", "symbol", "ret_20d"]].copy()
    work["prob"] = probs
    work["pred_ret"] = pred_returns
    work["y_true"] = y_true
    work["y_ret"] = y_ret

    # Precision@5 and Precision@10 across validation dates
    p5_list: List[float] = []
    p10_list: List[float] = []
    daily_strat_rets: List[float] = []
    daily_bh_rets: List[float] = []
    daily_mom_rets: List[float] = []
    prev_top: set = set()
    turnovers: List[float] = []

    for _, grp in work.groupby("timestamp"):
        ranked = grp.sort_values("prob", ascending=False)
        top5 = ranked.head(5)
        top10 = ranked.head(10)
        p5_list.append(float(top5["y_true"].mean()))
        p10_list.append(float(top10["y_true"].mean()))

        selected = ranked[ranked["prob"] >= prob_threshold].head(5)
        if not selected.empty:
            daily_strat_rets.append(float(selected["y_ret"].mean()))
            curr_set = set(selected["symbol"].tolist())
        else:
            daily_strat_rets.append(0.0)
            curr_set = set()

        if prev_top or curr_set:
            union_sz = max(1, len(prev_top | curr_set))
            turnovers.append(len(prev_top ^ curr_set) / union_sz)
        prev_top = curr_set

        daily_bh_rets.append(float(grp["y_ret"].mean()))
        mom_top5 = grp.sort_values("ret_20d", ascending=False).head(5)
        daily_mom_rets.append(float(mom_top5["y_ret"].mean()))

    strat_arr = np.array(daily_strat_rets, dtype=float)
    active_trades = work[work["prob"] >= prob_threshold]
    avg_sel_ret = float(active_trades["y_ret"].mean() * 100.0) if not active_trades.empty else 0.0
    win_rate = float((active_trades["y_ret"] > 0).mean() * 100.0) if not active_trades.empty else 0.0

    # Annualized Sharpe scaled by horizon non-overlapping frequency
    periods_per_year = max(1.0, 252.0 / max(1, horizon))
    sharpe = (
        float((strat_arr.mean() / strat_arr.std()) * np.sqrt(periods_per_year))
        if len(strat_arr) > 2 and strat_arr.std() > 0
        else 0.0
    )

    # Approximate equity curve over non-overlapping steps (sampling every `horizon` steps)
    sampled = strat_arr[:: max(1, horizon)]
    eq = np.cumprod(1.0 + np.clip(sampled, -0.95, 2.0))
    peak = np.maximum.accumulate(eq) if len(eq) > 0 else np.array([1.0])
    max_dd = float(((eq / peak) - 1.0).min() * 100.0) if len(eq) > 0 else 0.0

    return EvaluationReport(
        horizon=horizon,
        model_name=model_name,
        n_samples=len(val_df),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        roc_auc=round(roc_auc, 4),
        pr_auc=round(pr_auc, 4),
        brier_score=round(brier, 4),
        calibration_ece=ece,
        precision_at_5=round(float(np.mean(p5_list)) if p5_list else 0.0, 4),
        precision_at_10=round(float(np.mean(p10_list)) if p10_list else 0.0, 4),
        avg_selected_net_ret_pct=round(avg_sel_ret, 3),
        win_rate_pct=round(win_rate, 2),
        sharpe_ratio=round(sharpe, 3),
        max_drawdown_pct=round(max_dd, 2),
        turnover=round(float(np.mean(turnovers)) if turnovers else 0.0, 3),
        buy_and_hold_ret_pct=round(float(np.mean(daily_bh_rets) * 100.0) if daily_bh_rets else 0.0, 3),
        momentum_baseline_ret_pct=round(float(np.mean(daily_mom_rets) * 100.0) if daily_mom_rets else 0.0, 3),
        calibration_bins=cal_bins,
    )
