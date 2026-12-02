"""Phase 3.1 Audited Out-of-Sample Walk-Forward Validator, Ledger Simulator & Calibration Diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from core.data.data_validator import IST, standardize_ohlcv_df
from core.data.market_data_manager import MarketDataManager
from core.ml.dataset_builder import DEFAULT_ROUND_TRIP_COST_PCT, FEATURE_COLUMNS
from core.ml.model_comparison import _make_pipeline, get_available_model_specs
from core.ml.validation import EvaluationReport, _compute_calibration_ece, evaluate_predictions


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
class PortfolioLedgerRow:
    fold_id: int
    signal_date: str
    entry_date: str
    exit_date: str
    selected_symbols: List[str]
    weights: List[float]
    gross_return_pct: float
    txn_cost_inr: float
    net_return_pct: float
    equity_before: float
    equity_after: float


@dataclass
class PortfolioSimResult:
    label: str
    top_k: int
    horizon: int
    rebalance_count: int
    profitable_periods: int
    losing_periods: int
    num_trades: int
    total_return_pct: float
    avg_period_return_pct: float
    median_period_return_pct: float
    best_period_return_pct: float
    worst_period_return_pct: float
    excl_best3_return_pct: float
    excl_worst3_return_pct: float
    win_rate_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    avg_turnover: float
    avg_exposure_pct: float
    total_txn_costs_inr: float
    skipped_incomplete_signals: int = 0
    skipped_reasons: List[str] = field(default_factory=list)
    ledger: List[PortfolioLedgerRow] = field(default_factory=list)


@dataclass
class NiftyBenchmarkResult:
    rebal_aligned_return_pct: float
    continuous_buy_hold_pct: float
    periods_matched: int
    total_periods: int = 0
    unmatched_periods: int = 0
    coverage_ratio: float = 0.0
    ml_matched_return_pct: float = 0.0
    missing_dates: List[str] = field(default_factory=list)
    missing_signal_dates: List[str] = field(default_factory=list)
    missing_entry_dates: List[str] = field(default_factory=list)
    missing_exit_dates: List[str] = field(default_factory=list)


@dataclass
class HorizonOOSReport:
    horizon: int
    selected_model: str
    selected_calibrator: str
    rank_by_used: str
    calibration_quality: str  # "CALIBRATED" | "LOW_CONFIDENCE" | "UNCALIBRATED"
    n_test_samples: int
    model_comparison: List[EvaluationReport]
    unavailable_models: Dict[str, str]
    unseen_test_report: EvaluationReport
    top5_sim: PortfolioSimResult
    top10_sim: PortfolioSimResult
    raw_top5_sim: PortfolioSimResult
    platt_top5_sim: PortfolioSimResult
    universe_rebal_sim: PortfolioSimResult
    momentum_top5_sim: PortfolioSimResult
    nifty_passive_return_pct: float  # alias for rebal_aligned_return_pct (T+1 Open to T+H Close)
    nifty_continuous_buy_hold_pct: float
    nifty_missing_dates: List[str]
    no_trade_return_pct: float
    per_fold_calibration: List[Dict]
    per_fold_top5: List[Dict]
    per_year_top5: List[Dict]
    regime_breakdown: List[Dict]
    calibration_bands: List[Dict]
    classification: str  # "PROMISING" | "INCONCLUSIVE" | "UNDERPERFORMING"
    decision_reason: str
    ml_matched_return_pct: float = 0.0
    nifty_coverage_ratio: float = 0.0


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


def _compound_excluding_k(rets: np.ndarray, exclude_best: int = 0, exclude_worst: int = 0) -> float:
    if len(rets) == 0:
        return 0.0
    sorted_r = np.sort(rets)
    if exclude_best > 0 and len(sorted_r) > exclude_best:
        sorted_r = sorted_r[:-exclude_best]
    if exclude_worst > 0 and len(sorted_r) > exclude_worst:
        sorted_r = sorted_r[exclude_worst:]
    if len(sorted_r) == 0:
        return 0.0
    return round(float((np.prod(1.0 + sorted_r) - 1.0) * 100.0), 2)


def simulate_non_overlapping_portfolio(
    test_df: pd.DataFrame,
    rank_col: str,
    horizon: int,
    top_k: Optional[int],
    label: str,
    initial_capital: float = 1_000_000.0,
    round_trip_cost_pct: float = DEFAULT_ROUND_TRIP_COST_PCT,
) -> PortfolioSimResult:
    """Simulate non-overlapping equal-weight rebalancing strictly within each fold with full ledger."""
    empty_res = PortfolioSimResult(
        label, top_k or 0, horizon, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, [], []
    )
    if test_df.empty:
        return empty_res

    work = test_df.copy()
    if "fold_id" not in work.columns:
        work["fold_id"] = 0

    ret_col = f"target_net_ret_{horizon}d"
    capital = initial_capital
    eq_curve = [capital]
    period_net_rets: List[float] = []
    turnovers: List[float] = []
    exposures: List[float] = []
    ledger: List[PortfolioLedgerRow] = []
    skipped_incomplete = 0
    skipped_reasons: List[str] = []
    prev_syms: set = set()
    prev_exit_dt: Optional[pd.Timestamp] = None
    total_costs = 0.0
    num_trades = 0

    for fold_id in sorted(work["fold_id"].unique()):
        fold_df = work[work["fold_id"] == fold_id].sort_values("timestamp")
        unique_dates = np.sort(fold_df["timestamp"].unique())
        idx = 0
        while idx < len(unique_dates):
            sig_dt = pd.Timestamp(unique_dates[idx])
            entry_idx = idx + 1
            exit_idx = idx + horizon

            # Never clip incomplete holding periods at fold boundaries
            if entry_idx >= len(unique_dates) or exit_idx >= len(unique_dates):
                skipped_incomplete += 1
                skipped_reasons.append(
                    f"Fold {fold_id} signal {sig_dt.strftime('%Y-%m-%d')}: "
                    f"T+{horizon} exit lies outside fold boundary (need idx {exit_idx} < {len(unique_dates)})."
                )
                break

            entry_dt = pd.Timestamp(unique_dates[entry_idx])
            exit_dt = pd.Timestamp(unique_dates[exit_idx])

            # Execution-date integrity checks
            if not (sig_dt < entry_dt <= exit_dt):
                raise RuntimeError(f"Execution date ordering violated: {sig_dt} < {entry_dt} <= {exit_dt}")
            if prev_exit_dt is not None and entry_dt <= prev_exit_dt:
                raise RuntimeError(f"Overlapping invested period detected: entry {entry_dt} <= prev_exit {prev_exit_dt}")

            day_slice = fold_df[fold_df["timestamp"] == unique_dates[idx]].dropna(subset=[ret_col])
            # Enforce exact entry/exit date alignment when target date columns are present
            entry_dt_str = entry_dt.strftime("%Y-%m-%d")
            exit_dt_str = exit_dt.strftime("%Y-%m-%d")
            if "target_entry_date" in day_slice.columns:
                day_slice = day_slice[day_slice["target_entry_date"] == entry_dt_str]
            exit_date_col = f"target_exit_date_{horizon}d"
            if exit_date_col in day_slice.columns:
                day_slice = day_slice[day_slice[exit_date_col] == exit_dt_str]
            if day_slice.empty:
                idx += horizon
                continue

            chosen = day_slice.sort_values(rank_col, ascending=False).head(top_k) if top_k is not None else day_slice
            if chosen.empty:
                idx += horizon
                continue

            syms = chosen["symbol"].tolist()
            n_sel = len(syms)
            weights = [round(1.0 / n_sel, 6)] * n_sel
            curr_syms = set(syms)
            if prev_syms:
                union_sz = max(1, len(prev_syms | curr_syms))
                turnovers.append(len(prev_syms ^ curr_syms) / union_sz)
            prev_syms = curr_syms

            # Reconcile gross return, explicit transaction cost, and net return
            net_rets_arr = chosen[ret_col].astype(float).values
            gross_rets_arr = net_rets_arr + round_trip_cost_pct
            avg_gross = float(np.mean(gross_rets_arr))
            avg_net = avg_gross - round_trip_cost_pct
            cost_inr = capital * round_trip_cost_pct
            eq_before = capital
            capital = capital * (1.0 + avg_net)

            total_costs += cost_inr
            num_trades += n_sel
            exposures.append(100.0)
            eq_curve.append(capital)
            period_net_rets.append(avg_net)
            prev_exit_dt = exit_dt

            ledger.append(
                PortfolioLedgerRow(
                    fold_id=int(fold_id),
                    signal_date=sig_dt.strftime("%Y-%m-%d"),
                    entry_date=entry_dt.strftime("%Y-%m-%d"),
                    exit_date=exit_dt.strftime("%Y-%m-%d"),
                    selected_symbols=syms,
                    weights=weights,
                    gross_return_pct=round(avg_gross * 100.0, 3),
                    txn_cost_inr=round(cost_inr, 2),
                    net_return_pct=round(avg_net * 100.0, 3),
                    equity_before=round(eq_before, 2),
                    equity_after=round(capital, 2),
                )
            )
            idx += horizon

    if not period_net_rets:
        empty_res.skipped_incomplete_signals = skipped_incomplete
        empty_res.skipped_reasons = skipped_reasons
        return empty_res

    eq_arr = np.array(eq_curve, dtype=float)
    peak = np.maximum.accumulate(eq_arr)
    max_dd = float(((eq_arr / peak) - 1.0).min() * 100.0)
    rets_arr = np.array(period_net_rets, dtype=float)
    periods_per_year = max(1.0, 252.0 / max(1, horizon))
    sharpe = float((rets_arr.mean() / rets_arr.std()) * np.sqrt(periods_per_year)) if len(rets_arr) > 2 and rets_arr.std() > 0 else 0.0
    total_ret_pct = ((capital / initial_capital) - 1.0) * 100.0

    return PortfolioSimResult(
        label=label,
        top_k=top_k or 0,
        horizon=horizon,
        rebalance_count=len(rets_arr),
        profitable_periods=int((rets_arr > 0).sum()),
        losing_periods=int((rets_arr <= 0).sum()),
        num_trades=num_trades,
        total_return_pct=round(total_ret_pct, 2),
        avg_period_return_pct=round(float(rets_arr.mean() * 100.0), 3),
        median_period_return_pct=round(float(np.median(rets_arr) * 100.0), 3),
        best_period_return_pct=round(float(rets_arr.max() * 100.0), 3),
        worst_period_return_pct=round(float(rets_arr.min() * 100.0), 3),
        excl_best3_return_pct=_compound_excluding_k(rets_arr, exclude_best=3),
        excl_worst3_return_pct=_compound_excluding_k(rets_arr, exclude_worst=3),
        win_rate_pct=round(float((rets_arr > 0).mean() * 100.0), 1),
        sharpe_ratio=round(sharpe, 3),
        max_drawdown_pct=round(max_dd, 2),
        avg_turnover=round(float(np.mean(turnovers)) if turnovers else 1.0, 3),
        avg_exposure_pct=round(float(np.mean(exposures)) if exposures else 0.0, 1),
        total_txn_costs_inr=round(total_costs, 2),
        skipped_incomplete_signals=skipped_incomplete,
        skipped_reasons=skipped_reasons,
        ledger=ledger,
    )


def compute_nifty_aligned_benchmarks(
    ledger: List[PortfolioLedgerRow],
    test_df: pd.DataFrame,
    nifty_df: Optional[pd.DataFrame],
    horizon: int,
) -> NiftyBenchmarkResult:
    """Compute (1) exact T+1 Open to T+H Close NIFTY return aligned to ML ledger dates (never substituting
    missing exit dates), and (2) continuous Close-to-Close NIFTY Buy & Hold across full test span."""
    if nifty_df is None or nifty_df.empty or test_df.empty:
        return NiftyBenchmarkResult(0.0, 0.0, 0, len(ledger), 0.0, [], [], [], [])

    n_work = (
        standardize_ohlcv_df(nifty_df, "^NSEI", "nifty")
        if "timestamp" not in nifty_df.columns
        else nifty_df.sort_values("timestamp").copy()
    )
    n_work["date_str"] = pd.to_datetime(n_work["timestamp"]).dt.strftime("%Y-%m-%d")
    n_work = n_work.drop_duplicates(subset=["date_str"]).reset_index(drop=True)
    date_to_idx = {d: i for i, d in enumerate(n_work["date_str"])}

    comp_aligned = 1.0
    comp_ml_matched = 1.0
    matched = 0
    missing_sig: List[str] = []
    missing_entry: List[str] = []
    missing_exit: List[str] = []

    for row in ledger:
        sig_idx = date_to_idx.get(row.signal_date)
        if sig_idx is None:
            missing_sig.append(row.signal_date)
            continue

        if row.entry_date:
            entry_idx = date_to_idx.get(row.entry_date)
        else:
            entry_idx = (sig_idx + 1) if (sig_idx + 1) < len(n_work) else None

        if entry_idx is None:
            missing_entry.append(row.entry_date or f"next_after_{row.signal_date}")
            continue

        exit_idx = date_to_idx.get(row.exit_date)
        if exit_idx is None:
            # Never silently substitute sig_idx + horizon or count as matched
            missing_exit.append(row.exit_date)
            continue

        entry_open = float(n_work["open"].iloc[entry_idx])
        exit_close = float(n_work["close"].iloc[exit_idx])
        if entry_open > 0:
            comp_aligned *= exit_close / entry_open
            comp_ml_matched *= 1.0 + (row.net_return_pct / 100.0)
            matched += 1

    all_missing = sorted(set(missing_sig + missing_entry + missing_exit))
    total_periods = len(ledger)
    unmatched = total_periods - matched
    coverage = round((matched / total_periods), 4) if total_periods > 0 else 0.0

    first_dt = pd.to_datetime(test_df["timestamp"].min())
    last_dt = pd.to_datetime(test_df["timestamp"].max())
    span = n_work[(n_work["timestamp"] >= first_dt) & (n_work["timestamp"] <= last_dt)]
    cont_bh = (
        round(((float(span["close"].iloc[-1]) / float(span["close"].iloc[0])) - 1.0) * 100.0, 2)
        if len(span) >= 2
        else 0.0
    )

    return NiftyBenchmarkResult(
        rebal_aligned_return_pct=round((comp_aligned - 1.0) * 100.0, 2) if matched > 0 else 0.0,
        continuous_buy_hold_pct=cont_bh,
        periods_matched=matched,
        total_periods=total_periods,
        unmatched_periods=unmatched,
        coverage_ratio=coverage,
        ml_matched_return_pct=round((comp_ml_matched - 1.0) * 100.0, 2) if matched > 0 else 0.0,
        missing_dates=all_missing,
        missing_signal_dates=sorted(set(missing_sig)),
        missing_entry_dates=sorted(set(missing_entry)),
        missing_exit_dates=sorted(set(missing_exit)),
    )


def compute_nifty_passive_return(test_df: pd.DataFrame, nifty_df: Optional[pd.DataFrame]) -> float:
    """Backward-compatible wrapper returning continuous NIFTY Close-to-Close across full test span."""
    if nifty_df is None or nifty_df.empty or test_df.empty:
        return 0.0
    n_work = (
        standardize_ohlcv_df(nifty_df, "^NSEI", "nifty")
        if "timestamp" not in nifty_df.columns
        else nifty_df.sort_values("timestamp")
    )
    first_dt = pd.to_datetime(test_df["timestamp"].min())
    last_dt = pd.to_datetime(test_df["timestamp"].max())
    sub = n_work[(n_work["timestamp"] >= first_dt) & (n_work["timestamp"] <= last_dt)]
    if len(sub) < 2:
        return 0.0
    return round(((float(sub["close"].iloc[-1]) / float(sub["close"].iloc[0])) - 1.0) * 100.0, 2)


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


def _fit_platt_calibrator(cal_probs: np.ndarray, y_cal: np.ndarray) -> LogisticRegression:
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300)
    lr.fit(cal_probs.reshape(-1, 1), y_cal)
    return lr


def validate_horizon_oos(
    dataset: pd.DataFrame,
    horizon: int,
    nifty_df: Optional[pd.DataFrame] = None,
    n_folds: int = 3,
    rank_by: str = "auto",  # "auto" | "raw" | "calibrated"
) -> HorizonOOSReport:
    """Run strict 3-way OOS validation, calibrator & Platt-slope audit, ledger sim & attribution."""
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
    unseen_raw_probs: List[np.ndarray] = []
    unseen_platt_probs: List[np.ndarray] = []
    unseen_rank_probs: List[np.ndarray] = []
    unseen_rets: List[np.ndarray] = []
    fold_selected_models: List[str] = []
    fold_cal_comparison: List[Dict] = []
    selected_cal_methods: List[str] = []
    rank_methods_used: List[str] = []

    for fold_idx, (tr_idx, cal_idx, te_idx) in enumerate(splits):
        tr = work.iloc[tr_idx]
        cal = work.iloc[cal_idx]
        te = work.iloc[te_idx].copy()
        te["fold_id"] = fold_idx

        X_tr, y_tr_cls, y_tr_reg = tr[FEATURE_COLUMNS].values, tr[target_cls].astype(int).values, tr[target_reg].astype(float).values
        X_cal, y_cal_cls = cal[FEATURE_COLUMNS].values, cal[target_cls].astype(int).values
        X_te = te[FEATURE_COLUMNS].values
        y_te_cls = te[target_cls].astype(int).values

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

        if best_clf is None or best_reg is None or best_name is None or best_cal_probs is None:
            continue

        # Fit Isotonic and Platt ONLY on Cal window (never Test!)
        iso = IsotonicRegression(out_of_bounds="clip").fit(best_cal_probs, y_cal_cls)
        platt = _fit_platt_calibrator(best_cal_probs, y_cal_cls)
        prior_prob = float(y_cal_cls.mean())

        te_raw_p = np.clip(best_clf.predict_proba(X_te)[:, 1], 0.01, 0.99)
        te_iso_p = np.clip(iso.predict(te_raw_p), 0.01, 0.99)
        te_platt_p = np.clip(platt.predict_proba(te_raw_p.reshape(-1, 1))[:, 1], 0.01, 0.99)
        te_prior_p = np.full(len(y_te_cls), prior_prob)

        # Evaluate calibration methods strictly on unseen test fold for audit reporting
        cal_metrics = {}
        for m_lbl, p_arr in [("raw", te_raw_p), ("isotonic", te_iso_p), ("platt", te_platt_p), ("prior", te_prior_p)]:
            brier_m = round(float(brier_score_loss(y_te_cls, p_arr)), 4)
            ece_m, _ = _compute_calibration_ece(y_te_cls, p_arr)
            cal_metrics[f"{m_lbl}_brier"] = brier_m
            cal_metrics[f"{m_lbl}_ece"] = ece_m

        platt_coef = float(platt.coef_[0][0])
        slope_sign = "positive" if platt_coef > 1e-9 else ("negative" if platt_coef < -1e-9 else "zero")
        rho, _ = spearmanr(te_raw_p, te_platt_p)
        rank_corr = round(float(rho), 4) if not np.isnan(rho) else 0.0

        # Check Top-5 symbol overlap between Raw & Platt across fold dates
        te_tmp = te[["timestamp", "symbol"]].copy()
        te_tmp["r_p"] = te_raw_p
        te_tmp["p_p"] = te_platt_p
        overlaps = []
        for _, grp in te_tmp.groupby("timestamp"):
            s_raw = set(grp.sort_values("r_p", ascending=False).head(5)["symbol"])
            s_platt = set(grp.sort_values("p_p", ascending=False).head(5)["symbol"])
            overlaps.append(len(s_raw & s_platt))
        avg_top5_overlap = round(float(np.mean(overlaps)) if overlaps else 0.0, 2)

        # Select probability calibration method using Cal-window Brier
        cal_platt_brier = float(brier_score_loss(y_cal_cls, platt.predict_proba(best_cal_probs.reshape(-1, 1))[:, 1]))
        cal_raw_brier = float(brier_score_loss(y_cal_cls, best_cal_probs))
        if cal_platt_brier <= cal_raw_brier:
            chosen_p = te_platt_p
            chosen_cal = "Platt"
        else:
            chosen_p = te_raw_p
            chosen_cal = "Raw"

        # Decoupled ranking: never let a negative Platt slope silently reverse stock rankings
        if rank_by == "raw":
            rank_p = te_raw_p
            rank_used = "raw"
        elif rank_by == "calibrated":
            rank_p = chosen_p
            rank_used = "calibrated"
        else:
            if platt_coef > 1e-9 and chosen_cal == "Platt":
                rank_p = te_platt_p
                rank_used = "calibrated"
            else:
                rank_p = te_raw_p
                rank_used = "raw"

        fold_cal_comparison.append(
            {
                "fold": fold_idx,
                "model": best_name,
                "selected_calibrator": chosen_cal,
                "rank_by_used": rank_used,
                "platt_coef": round(platt_coef, 4),
                "platt_slope_sign": slope_sign,
                "rank_corr_raw_vs_platt": rank_corr,
                "avg_top5_overlap": avg_top5_overlap,
                "n_test": len(y_te_cls),
                **cal_metrics,
            }
        )

        te_pred_r = best_reg.predict(X_te)
        unseen_frames.append(te)
        unseen_probs.append(chosen_p)
        unseen_raw_probs.append(te_raw_p)
        unseen_platt_probs.append(te_platt_p)
        unseen_rank_probs.append(rank_p)
        unseen_rets.append(te_pred_r)
        fold_selected_models.append(best_name)
        selected_cal_methods.append(chosen_cal)
        rank_methods_used.append(rank_used)

    if not unseen_frames:
        raise RuntimeError(f"No valid 3-way OOS folds produced for {horizon}d horizon.")

    test_all = pd.concat(unseen_frames, ignore_index=True)
    probs_all = np.concatenate(unseen_probs)
    raw_probs_all = np.concatenate(unseen_raw_probs)
    platt_probs_all = np.concatenate(unseen_platt_probs)
    rank_probs_all = np.concatenate(unseen_rank_probs)
    rets_all = np.concatenate(unseen_rets)
    test_all["prob_up"] = probs_all
    test_all["raw_prob_up"] = raw_probs_all
    test_all["platt_prob_up"] = platt_probs_all
    test_all["rank_prob"] = rank_probs_all
    test_all["pred_ret"] = rets_all

    selected_model = max(set(fold_selected_models), key=fold_selected_models.count)
    selected_calibrator = max(set(selected_cal_methods), key=selected_cal_methods.count)
    rank_by_summary = max(set(rank_methods_used), key=rank_methods_used.count)
    unseen_report = evaluate_predictions(test_all, probs_all, rets_all, horizon=horizon, model_name=selected_model)

    avg_prior_brier = float(np.mean([f["prior_brier"] for f in fold_cal_comparison])) if fold_cal_comparison else 0.25
    if unseen_report.calibration_ece > 0.05 or unseen_report.brier_score >= avg_prior_brier:
        cal_quality = "LOW_CONFIDENCE"
    else:
        cal_quality = "CALIBRATED"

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

    top5_sim = simulate_non_overlapping_portfolio(test_all, "rank_prob", horizon, top_k=5, label="ML Top-5")
    top10_sim = simulate_non_overlapping_portfolio(test_all, "rank_prob", horizon, top_k=10, label="ML Top-10")
    raw_top5_sim = simulate_non_overlapping_portfolio(test_all, "raw_prob_up", horizon, top_k=5, label="Raw Prob Top-5")
    platt_top5_sim = simulate_non_overlapping_portfolio(test_all, "platt_prob_up", horizon, top_k=5, label="Platt Prob Top-5")
    univ_sim = simulate_non_overlapping_portfolio(
        test_all, "rank_prob", horizon, top_k=None, label="Equal-Weight Universe (Rebalanced)"
    )
    mom_sim = simulate_non_overlapping_portfolio(test_all, "ret_20d", horizon, top_k=5, label="Momentum Top-5")
    nifty_bench = compute_nifty_aligned_benchmarks(top5_sim.ledger, test_all, nifty_df, horizon)
    nifty_passive_ret = nifty_bench.rebal_aligned_return_pct

    # Per-fold and per-year attribution from Top-5 ledger
    per_fold_top5 = []
    for fid in sorted(test_all["fold_id"].unique()):
        f_sim = simulate_non_overlapping_portfolio(
            test_all[test_all["fold_id"] == fid], "rank_prob", horizon, top_k=5, label=f"Fold {fid}"
        )
        per_fold_top5.append(
            {
                "fold": int(fid),
                "rebalances": f_sim.rebalance_count,
                "return_pct": f_sim.total_return_pct,
                "win_rate_pct": f_sim.win_rate_pct,
                "sharpe": f_sim.sharpe_ratio,
                "max_dd_pct": f_sim.max_drawdown_pct,
            }
        )

    per_year_top5 = []
    test_all["year"] = pd.to_datetime(test_all["timestamp"]).dt.year
    for yr in sorted(test_all["year"].unique()):
        y_sim = simulate_non_overlapping_portfolio(
            test_all[test_all["year"] == yr], "rank_prob", horizon, top_k=5, label=str(yr)
        )
        per_year_top5.append(
            {
                "year": int(yr),
                "rebalances": y_sim.rebalance_count,
                "return_pct": y_sim.total_return_pct,
                "win_rate_pct": y_sim.win_rate_pct,
                "sharpe": y_sim.sharpe_ratio,
            }
        )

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
                sim_r = simulate_non_overlapping_portfolio(grp, "rank_prob", horizon, top_k=5, label=str(r_val))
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

    if len(test_all) < 100 or top5_sim.rebalance_count < 6:
        cls_label = "INCONCLUSIVE"
        reason = f"Insufficient unseen test samples ({len(test_all)}) or rebalances ({top5_sim.rebalance_count})."
    elif (
        top5_sim.total_return_pct > 0
        and top5_sim.excl_best3_return_pct > 0
        and top5_sim.sharpe_ratio > 0.5
        and top5_sim.total_return_pct > nifty_passive_ret
        and unseen_report.roc_auc >= 0.53
    ):
        cls_label = "PROMISING"
        reason = (
            f"ML Top-5 returned {top5_sim.total_return_pct:+.2f}% (excl. best 3: {top5_sim.excl_best3_return_pct:+.2f}%, "
            f"Sharpe {top5_sim.sharpe_ratio:.2f}) vs NIFTY 50 Passive {nifty_passive_ret:+.2f}%."
        )
    elif top5_sim.total_return_pct < 0 and top5_sim.total_return_pct < nifty_passive_ret:
        cls_label = "UNDERPERFORMING"
        reason = (
            f"ML Top-5 returned {top5_sim.total_return_pct:+.2f}% (Sharpe {top5_sim.sharpe_ratio:.2f}), "
            f"underperforming NIFTY 50 Passive ({nifty_passive_ret:+.2f}%) and No-Trade (0.00%)."
        )
    else:
        cls_label = "INCONCLUSIVE"
        reason = (
            f"No clear edge: ML Top-5 {top5_sim.total_return_pct:+.2f}% (excl. best 3: {top5_sim.excl_best3_return_pct:+.2f}%, "
            f"AUC {unseen_report.roc_auc:.3f}) vs NIFTY 50 Passive {nifty_passive_ret:+.2f}%."
        )

    return HorizonOOSReport(
        horizon=horizon,
        selected_model=selected_model,
        selected_calibrator=selected_calibrator,
        rank_by_used=rank_by_summary,
        calibration_quality=cal_quality,
        n_test_samples=len(test_all),
        model_comparison=comp_summary,
        unavailable_models=unavailable,
        unseen_test_report=unseen_report,
        top5_sim=top5_sim,
        top10_sim=top10_sim,
        raw_top5_sim=raw_top5_sim,
        platt_top5_sim=platt_top5_sim,
        universe_rebal_sim=univ_sim,
        momentum_top5_sim=mom_sim,
        nifty_passive_return_pct=nifty_passive_ret,
        nifty_continuous_buy_hold_pct=nifty_bench.continuous_buy_hold_pct,
        nifty_missing_dates=nifty_bench.missing_dates,
        no_trade_return_pct=0.0,
        ml_matched_return_pct=nifty_bench.ml_matched_return_pct,
        nifty_coverage_ratio=nifty_bench.coverage_ratio,
        per_fold_calibration=fold_cal_comparison,
        per_fold_top5=per_fold_top5,
        per_year_top5=per_year_top5,
        regime_breakdown=regime_rows,
        calibration_bands=cal_bands,
        classification=cls_label,
        decision_reason=reason,
    )
