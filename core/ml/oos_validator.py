"""Phase 3 Strict Out-of-Sample Walk-Forward Validation, Regime Analysis & Portfolio Simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from core.data.data_validator import IST
from core.data.market_data_manager import MarketDataManager
from core.ml.dataset_builder import (
    DEFAULT_ROUND_TRIP_COST_PCT,
    FEATURE_COLUMNS,
    HORIZONS,
    build_multi_stock_dataset,
)
from core.ml.model_comparison import _make_pipeline, get_available_model_specs
from core.ml.validation import EvaluationReport, evaluate_predictions


@dataclass
class UniverseDownloadReport:
    stock_dfs: Dict[str, pd.DataFrame]
    nifty_df: Optional[pd.DataFrame]
    downloaded: List[str]
    rejected: Dict[str, str]
    providers_used: Dict[str, int]
    min_date: str
    max_date: str
    freshness: str
    missing_data_notes: List[str] = field(default_factory=list)


@dataclass
class PortfolioSimResult:
    label: str
    top_k: int
    horizon: int
    rebalance_count: int
    num_trades: int
    total_return_pct: float
    avg_period_return_pct: float
    win_rate_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    avg_turnover: float
    total_txn_costs_inr: float


@dataclass
class HorizonOOSReport:
    horizon: int
    selected_model: str
    n_test_samples: int
    model_comparison: List[EvaluationReport]
    unavailable_models: Dict[str, str]
    unseen_test_report: EvaluationReport
    top5_sim: PortfolioSimResult
    top10_sim: PortfolioSimResult
    buy_hold_sim: PortfolioSimResult
    momentum_top5_sim: PortfolioSimResult
    regime_breakdown: List[Dict]
    calibration_bands: List[Dict]
    classification: str  # "PROMISING" | "INCONCLUSIVE" | "UNDERPERFORMING"
    decision_reason: str


def fetch_real_nse_universe(
    symbols: List[str],
    period: str = "5y",
    min_rows: int = 500,
    manager: Optional[MarketDataManager] = None,
) -> UniverseDownloadReport:
    """Download real NSE historical data via MarketDataManager without synthetic fallback."""
    mgr = manager or MarketDataManager()
    stock_dfs: Dict[str, pd.DataFrame] = {}
    downloaded: List[str] = []
    rejected: Dict[str, str] = {}
    providers_used: Dict[str, int] = {}
    missing_notes: List[str] = []

    nifty_df: Optional[pd.DataFrame] = None
    try:
        n_resp = mgr.get_ohlcv("^NSEI", period=period, interval="1d", cache_ttl_hours=12)
        if not n_resp.df.empty and n_resp.validation.is_valid:
            nifty_df = n_resp.df
            providers_used[n_resp.source] = providers_used.get(n_resp.source, 0) + 1
    except Exception as exc:
        missing_notes.append(f"^NSEI benchmark download failed: {exc}")

    min_dates = []
    max_dates = []

    for sym in symbols:
        if sym.startswith("^"):
            continue
        try:
            resp = mgr.get_ohlcv(sym, period=period, interval="1d", cache_ttl_hours=12, allow_stale_cache=False)
            if resp.df.empty:
                rejected[sym] = "Empty dataset returned"
                continue
            if not resp.validation.is_valid:
                rejected[sym] = f"Validation failed: {resp.validation.errors}"
                continue
            if len(resp.df) < min_rows:
                rejected[sym] = f"Insufficient history ({len(resp.df)} rows < {min_rows})"
                continue

            stock_dfs[sym] = resp.df
            downloaded.append(sym)
            providers_used[resp.source] = providers_used.get(resp.source, 0) + 1
            min_dates.append(pd.to_datetime(resp.df["timestamp"]).min())
            max_dates.append(pd.to_datetime(resp.df["timestamp"]).max())
            if resp.warnings:
                missing_notes.append(f"{sym}: {'; '.join(resp.warnings)}")
        except Exception as exc:
            rejected[sym] = str(exc)

    min_d_str = min(min_dates).strftime("%Y-%m-%d") if min_dates else "N/A"
    max_d_str = max(max_dates).strftime("%Y-%m-%d") if max_dates else "N/A"
    age_days = (datetime.now(tz=IST).date() - max(max_dates).date()).days if max_dates else -1
    freshness = f"{max_d_str} ({age_days}d old)" if max_dates else "UNAVAILABLE"

    return UniverseDownloadReport(
        stock_dfs=stock_dfs,
        nifty_df=nifty_df,
        downloaded=downloaded,
        rejected=rejected,
        providers_used=providers_used,
        min_date=min_d_str,
        max_date=max_d_str,
        freshness=freshness,
        missing_data_notes=missing_notes,
    )


def compute_nifty_regimes(nifty_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Compute strictly backward-looking market trend and volatility regimes from NIFTY 50."""
    if nifty_df is None or nifty_df.empty:
        return pd.DataFrame(columns=["timestamp", "trend_regime", "vol_regime"])

    if "timestamp" not in nifty_df.columns or "close" not in nifty_df.columns:
        from core.data.data_validator import standardize_ohlcv_df

        work = standardize_ohlcv_df(nifty_df, symbol="^NSEI", source="nifty")
    else:
        work = nifty_df.sort_values("timestamp").copy()
    c = work["close"].astype(float)
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    vol20 = c.pct_change().rolling(20).std() * np.sqrt(252)
    vol_med = vol20.expanding(min_periods=40).median()

    trend = np.where((c > sma50) & (sma20 > sma50), "Bullish", np.where((c < sma50) & (sma20 < sma50), "Bearish", "Sideways"))
    vol_reg = np.where(vol20 > vol_med, "High-Volatility", "Low-Volatility")

    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(work["timestamp"]),
            "trend_regime": trend,
            "vol_regime": vol_reg,
        }
    )


def strict_three_way_splits(
    timestamps: pd.Series,
    n_folds: int = 3,
    horizon_days: int = 5,
    embargo_days: int = 2,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Chronological Train -> Purge -> Calibrate/Select -> Purge -> Unseen Test splits."""
    ts = pd.to_datetime(timestamps).reset_index(drop=True)
    unique_dates = np.sort(ts.unique())
    n_dates = len(unique_dates)
    purge = horizon_days + embargo_days

    min_train = max(120, int(n_dates * 0.45))
    remaining = n_dates - min_train - 2 * purge
    if remaining < 40:
        return []

    cal_len = max(30, remaining // (n_folds + 1))
    test_len = max(25, (remaining - cal_len) // max(1, n_folds))

    splits: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        test_end_idx = n_dates - (n_folds - 1 - k) * test_len
        test_start_idx = test_end_idx - test_len
        cal_end_idx = test_start_idx - purge
        cal_start_idx = cal_end_idx - cal_len
        train_end_idx = cal_start_idx - purge

        if train_end_idx < 60 or cal_start_idx < 0 or test_start_idx <= cal_end_idx:
            continue

        tr_cut = unique_dates[train_end_idx - 1]
        cal_s, cal_e = unique_dates[cal_start_idx], unique_dates[cal_end_idx - 1]
        te_s, te_e = unique_dates[test_start_idx], unique_dates[test_end_idx - 1]

        tr_idx = np.where((ts <= tr_cut).values)[0]
        cal_idx = np.where(((ts >= cal_s) & (ts <= cal_e)).values)[0]
        te_idx = np.where(((ts >= te_s) & (ts <= te_e)).values)[0]

        if len(tr_idx) >= 100 and len(cal_idx) >= 30 and len(te_idx) >= 25:
            splits.append((tr_idx, cal_idx, te_idx))

    return splits


def simulate_non_overlapping_portfolio(
    test_df: pd.DataFrame,
    rank_col: str,
    horizon: int,
    top_k: Optional[int],
    label: str,
    initial_capital: float = 1_000_000.0,
    round_trip_cost_pct: float = DEFAULT_ROUND_TRIP_COST_PCT,
) -> PortfolioSimResult:
    """Simulate non-overlapping equal-weight rebalancing every `horizon` trading days."""
    if test_df.empty:
        return PortfolioSimResult(label, top_k or 0, horizon, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    unique_dates = np.sort(test_df["timestamp"].unique())
    rebal_dates = unique_dates[:: max(1, horizon)]

    capital = initial_capital
    eq_curve = [capital]
    period_rets: List[float] = []
    turnovers: List[float] = []
    prev_syms: set = set()
    total_costs = 0.0
    num_trades = 0
    ret_col = f"target_net_ret_{horizon}d"

    for dt in rebal_dates:
        day_slice = test_df[test_df["timestamp"] == dt].dropna(subset=[ret_col])
        if day_slice.empty:
            continue

        if top_k is not None:
            chosen = day_slice.sort_values(rank_col, ascending=False).head(top_k)
        else:
            chosen = day_slice

        if chosen.empty:
            continue

        curr_syms = set(chosen["symbol"].tolist())
        if prev_syms:
            union_sz = max(1, len(prev_syms | curr_syms))
            turnovers.append(len(prev_syms ^ curr_syms) / union_sz)
        prev_syms = curr_syms

        # target_net_ret already deducts round_trip_cost_pct
        avg_net_ret = float(chosen[ret_col].mean())
        total_costs += capital * round_trip_cost_pct
        num_trades += len(chosen)

        capital = capital * (1.0 + avg_net_ret)
        eq_curve.append(capital)
        period_rets.append(avg_net_ret)

    if not period_rets:
        return PortfolioSimResult(label, top_k or 0, horizon, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    eq_arr = np.array(eq_curve, dtype=float)
    peak = np.maximum.accumulate(eq_arr)
    max_dd = float(((eq_arr / peak) - 1.0).min() * 100.0)
    rets_arr = np.array(period_rets, dtype=float)
    periods_per_year = max(1.0, 252.0 / max(1, horizon))
    sharpe = float((rets_arr.mean() / rets_arr.std()) * np.sqrt(periods_per_year)) if len(rets_arr) > 2 and rets_arr.std() > 0 else 0.0
    total_ret_pct = ((capital / initial_capital) - 1.0) * 100.0

    return PortfolioSimResult(
        label=label,
        top_k=top_k or 0,
        horizon=horizon,
        rebalance_count=len(period_rets),
        num_trades=num_trades,
        total_return_pct=round(total_ret_pct, 2),
        avg_period_return_pct=round(float(rets_arr.mean() * 100.0), 3),
        win_rate_pct=round(float((rets_arr > 0).mean() * 100.0), 1),
        sharpe_ratio=round(sharpe, 3),
        max_drawdown_pct=round(max_dd, 2),
        avg_turnover=round(float(np.mean(turnovers)) if turnovers else 1.0, 3),
        total_txn_costs_inr=round(total_costs, 2),
    )


def verify_calibration_bands(y_true: np.ndarray, probs: np.ndarray) -> List[Dict]:
    """Compare predicted probability bands against actual win rates and sample counts."""
    bands = [
        ("<50%", 0.0, 0.50),
        ("50-55%", 0.50, 0.55),
        ("55-60%", 0.55, 0.60),
        ("60-65%", 0.60, 0.65),
        ("65-70%", 0.65, 0.70),
        ("70%+", 0.70, 1.01),
    ]
    rows = []
    for name, lo, hi in bands:
        mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        rows.append(
            {
                "band": name,
                "count": cnt,
                "avg_predicted_prob": round(float(probs[mask].mean()), 3) if cnt > 0 else None,
                "actual_win_rate": round(float(y_true[mask].mean()), 3) if cnt > 0 else None,
                "abs_error": round(abs(float(y_true[mask].mean()) - float(probs[mask].mean())), 3) if cnt > 0 else None,
                "sufficient_samples": cnt >= 20,
            }
        )
    return rows


def validate_horizon_oos(
    dataset: pd.DataFrame,
    horizon: int,
    nifty_df: Optional[pd.DataFrame] = None,
    n_folds: int = 3,
) -> HorizonOOSReport:
    """Run strict 3-way OOS validation, baseline comparison, regime slicing & Top-K simulation."""
    target_cls = f"target_up_{horizon}d"
    target_reg = f"target_net_ret_{horizon}d"
    work = dataset.dropna(subset=[target_cls, target_reg]).sort_values(["timestamp", "symbol"]).reset_index(drop=True)

    splits = strict_three_way_splits(work["timestamp"], n_folds=n_folds, horizon_days=horizon, embargo_days=2)
    if not splits:
        raise ValueError(f"Insufficient chronological history for {horizon}d strict 3-way splits.")

    specs, unavailable = get_available_model_specs()
    model_cal_reports: Dict[str, List[EvaluationReport]] = {s.name: [] for s in specs}

    unseen_frames: List[pd.DataFrame] = []
    unseen_probs: List[np.ndarray] = []
    unseen_rets: List[np.ndarray] = []
    fold_selected_models: List[str] = []

    for tr_idx, cal_idx, te_idx in splits:
        tr = work.iloc[tr_idx]
        cal = work.iloc[cal_idx]
        te = work.iloc[te_idx]

        X_tr, y_tr_cls, y_tr_reg = tr[FEATURE_COLUMNS].values, tr[target_cls].astype(int).values, tr[target_reg].astype(float).values
        X_cal, y_cal_cls = cal[FEATURE_COLUMNS].values, cal[target_cls].astype(int).values
        X_te = te[FEATURE_COLUMNS].values

        if len(np.unique(y_tr_cls)) < 2 or len(np.unique(y_cal_cls)) < 2:
            continue

        best_name = None
        best_score = -1e9
        best_cal_probs = None
        best_clf = None
        best_reg = None

        for spec in specs:
            clf_p = _make_pipeline(spec.clf_factory())
            reg_p = _make_pipeline(spec.reg_factory())
            clf_p.fit(X_tr, y_tr_cls)
            reg_p.fit(X_tr, y_tr_reg)

            cal_raw_p = clf_p.predict_proba(X_cal)[:, 1]
            cal_pred_r = reg_p.predict(X_cal)
            rep_cal = evaluate_predictions(cal, cal_raw_p, cal_pred_r, horizon=horizon, model_name=spec.name)
            model_cal_reports[spec.name].append(rep_cal)

            sel_score = (rep_cal.roc_auc - 0.5) * 40.0 + (0.25 - rep_cal.brier_score) * 30.0 + rep_cal.sharpe_ratio
            if sel_score > best_score:
                best_score = sel_score
                best_name = spec.name
                best_cal_probs = cal_raw_p
                best_clf = clf_p
                best_reg = reg_p

        if best_clf is None or best_reg is None or best_name is None:
            continue

        # Fit isotonic calibrator ONLY on Cal/Select window (never Test!)
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(best_cal_probs, y_cal_cls)

        te_raw_p = best_clf.predict_proba(X_te)[:, 1]
        te_cal_p = np.clip(iso.predict(te_raw_p), 0.01, 0.99)
        te_pred_r = best_reg.predict(X_te)

        unseen_frames.append(te)
        unseen_probs.append(te_cal_p)
        unseen_rets.append(te_pred_r)
        fold_selected_models.append(best_name)

    if not unseen_frames:
        raise RuntimeError(f"No valid 3-way OOS folds produced for {horizon}d horizon.")

    test_all = pd.concat(unseen_frames, ignore_index=True)
    probs_all = np.concatenate(unseen_probs)
    rets_all = np.concatenate(unseen_rets)
    test_all["prob_up"] = probs_all
    test_all["pred_ret"] = rets_all
    test_all["rank_score"] = test_all["prob_up"] * np.maximum(0.001, test_all["pred_ret"] + 0.01)

    selected_model = max(set(fold_selected_models), key=fold_selected_models.count)
    unseen_report = evaluate_predictions(test_all, probs_all, rets_all, horizon=horizon, model_name=selected_model)

    # Aggregate calibration-window model comparison
    comp_summary: List[EvaluationReport] = []
    for m_name, reps in model_cal_reports.items():
        if not reps:
            continue
        comp_summary.append(
            EvaluationReport(
                horizon=horizon,
                model_name=m_name,
                n_samples=sum(r.n_samples for r in reps),
                precision=round(float(np.mean([r.precision for r in reps])), 4),
                recall=round(float(np.mean([r.recall for r in reps])), 4),
                f1=round(float(np.mean([r.f1 for r in reps])), 4),
                roc_auc=round(float(np.mean([r.roc_auc for r in reps])), 4),
                pr_auc=round(float(np.mean([r.pr_auc for r in reps])), 4),
                brier_score=round(float(np.mean([r.brier_score for r in reps])), 4),
                calibration_ece=round(float(np.mean([r.calibration_ece for r in reps])), 4),
                precision_at_5=round(float(np.mean([r.precision_at_5 for r in reps])), 4),
                precision_at_10=round(float(np.mean([r.precision_at_10 for r in reps])), 4),
                avg_selected_net_ret_pct=round(float(np.mean([r.avg_selected_net_ret_pct for r in reps])), 3),
                win_rate_pct=round(float(np.mean([r.win_rate_pct for r in reps])), 2),
                sharpe_ratio=round(float(np.mean([r.sharpe_ratio for r in reps])), 3),
                max_drawdown_pct=round(float(np.mean([r.max_drawdown_pct for r in reps])), 2),
                turnover=round(float(np.mean([r.turnover for r in reps])), 3),
                buy_and_hold_ret_pct=round(float(np.mean([r.buy_and_hold_ret_pct for r in reps])), 3),
                momentum_baseline_ret_pct=round(float(np.mean([r.momentum_baseline_ret_pct for r in reps])), 3),
            )
        )

    # Non-overlapping Top-5, Top-10, Buy & Hold, and Momentum simulations on unseen test dates
    top5_sim = simulate_non_overlapping_portfolio(test_all, "prob_up", horizon, top_k=5, label="ML Top-5")
    top10_sim = simulate_non_overlapping_portfolio(test_all, "prob_up", horizon, top_k=10, label="ML Top-10")
    bh_sim = simulate_non_overlapping_portfolio(test_all, "prob_up", horizon, top_k=None, label="Buy & Hold (Universe)")
    mom_sim = simulate_non_overlapping_portfolio(test_all, "ret_20d", horizon, top_k=5, label="Momentum Top-5")

    # Market regime breakdown
    regime_rows: List[Dict] = []
    reg_df = compute_nifty_regimes(nifty_df)
    if not reg_df.empty:
        merged_reg = pd.merge_asof(
            test_all.sort_values("timestamp"),
            reg_df.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        )
        for col in ["trend_regime", "vol_regime"]:
            for r_val, grp in merged_reg.groupby(col):
                sim_r = simulate_non_overlapping_portfolio(grp, "prob_up", horizon, top_k=5, label=str(r_val))
                regime_rows.append(
                    {
                        "regime_type": col,
                        "regime": str(r_val),
                        "samples": len(grp),
                        "rebalances": sim_r.rebalance_count,
                        "top5_total_ret_pct": sim_r.total_return_pct,
                        "top5_win_rate_pct": sim_r.win_rate_pct,
                        "top5_sharpe": sim_r.sharpe_ratio,
                    }
                )

    cal_bands = verify_calibration_bands(test_all[target_cls].astype(int).values, probs_all)

    # Honest horizon classification
    if len(test_all) < 100 or top5_sim.rebalance_count < 6:
        cls_label = "INCONCLUSIVE"
        reason = f"Insufficient unseen test samples ({len(test_all)}) or rebalances ({top5_sim.rebalance_count})."
    elif (
        top5_sim.total_return_pct > 0
        and top5_sim.sharpe_ratio > 0.3
        and (top5_sim.total_return_pct > bh_sim.total_return_pct or top5_sim.sharpe_ratio > bh_sim.sharpe_ratio)
        and unseen_report.roc_auc >= 0.52
    ):
        cls_label = "PROMISING"
        reason = (
            f"ML Top-5 achieved {top5_sim.total_return_pct:+.2f}% (Sharpe {top5_sim.sharpe_ratio:.2f}) "
            f"vs Buy & Hold {bh_sim.total_return_pct:+.2f}% (Sharpe {bh_sim.sharpe_ratio:.2f}) after costs."
        )
    elif top5_sim.total_return_pct < 0 and top5_sim.total_return_pct < bh_sim.total_return_pct:
        cls_label = "UNDERPERFORMING"
        reason = (
            f"ML Top-5 returned {top5_sim.total_return_pct:+.2f}% (Sharpe {top5_sim.sharpe_ratio:.2f}), "
            f"underperforming Buy & Hold ({bh_sim.total_return_pct:+.2f}%) and No-Trade (0.00%) after costs."
        )
    else:
        cls_label = "INCONCLUSIVE"
        reason = (
            f"Mixed edge: ML Top-5 {top5_sim.total_return_pct:+.2f}% (Sharpe {top5_sim.sharpe_ratio:.2f}, "
            f"AUC {unseen_report.roc_auc:.3f}) vs Buy & Hold {bh_sim.total_return_pct:+.2f}%."
        )

    return HorizonOOSReport(
        horizon=horizon,
        selected_model=selected_model,
        n_test_samples=len(test_all),
        model_comparison=comp_summary,
        unavailable_models=unavailable,
        unseen_test_report=unseen_report,
        top5_sim=top5_sim,
        top10_sim=top10_sim,
        buy_hold_sim=bh_sim,
        momentum_top5_sim=mom_sim,
        regime_breakdown=regime_rows,
        calibration_bands=cal_bands,
        classification=cls_label,
        decision_reason=reason,
    )
