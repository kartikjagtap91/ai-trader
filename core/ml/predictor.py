"""Inference & training orchestrator loading saved versioned models (no refresh retraining)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import CostConfig, DEFAULT_UNIVERSE
from core.data.corporate_actions import inspect_price_adjustment_state
from core.data.data_validator import (
    IST,
    PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED,
    PRICE_BASIS_RAW_UNADJUSTED,
    PRICE_BASIS_YFINANCE_AUTO,
    PRICE_BASIS_YFINANCE_SPLIT,
)
from core.data.market_data_manager import MarketDataManager
from core.data.nse_calendar import (
    compute_swing_trade_dates,
    evaluate_swing_prediction_cutoff,
    is_completed_daily_bar,
    require_ist_timestamp,
)
from core.ml.dataset_builder import (
    FEATURE_COLUMNS,
    build_multi_stock_dataset,
    compute_stock_features,
)
from core.ml.model_comparison import train_and_compare_horizon
from core.ml.model_store import ModelStore
from core.ml.ranker import RankingConfig, evaluate_individual_gates, rank_stocks
from core.provenance import (
    capture_runtime_environment,
    compute_environment_hash,
    get_git_commit_info,
    sha256_canonical,
)


EXECUTABLE_SWING_BASES = {
    PRICE_BASIS_RAW_UNADJUSTED,
    PRICE_BASIS_YFINANCE_SPLIT,
    PRICE_BASIS_PIPELINE_SPLIT_ADJUSTED,
}


def serialize_raw_feature_row(
    row_values: Sequence[Any],
    feature_version: str,
    feature_columns: Sequence[str],
) -> Tuple[List[Optional[float]], str]:
    """Convert raw model-input row to native floats/nulls (-0.0 -> 0.0, reject +/-inf) and hash."""
    if len(row_values) != len(feature_columns):
        raise ValueError(
            f"Feature length mismatch: got {len(row_values)} values for {len(feature_columns)} columns."
        )
    clean_vals: List[Optional[float]] = []
    for col_name, val in zip(feature_columns, row_values):
        if val is None or pd.isna(val):
            clean_vals.append(None)
            continue
        if isinstance(val, bool):
            raise ValueError(f"Invalid boolean value in numeric feature '{col_name}'.")
        f_val = float(val)
        if not math.isfinite(f_val):
            raise ValueError(f"Non-finite infinity value in feature '{col_name}': {val!r}")
        clean_vals.append(0.0 if f_val == 0.0 else f_val)

    payload = {
        "feature_version": str(feature_version),
        "feature_columns": [str(c) for c in feature_columns],
        "feature_values": clean_vals,
    }
    return clean_vals, sha256_canonical(payload)


@dataclass
class HorizonPredictionOutput:
    """Prediction output container.

    Future PredictionLedger, shadow logger, paper broker, and execution components
    MUST explicitly reject outputs unless ``is_executable is True`` and
    ``not metadata.get("is_replay_only", False)``.
    """

    horizon: int
    model_name: str
    trained_at: str
    model_version: str
    data_freshness: str
    stocks_evaluated: int
    model_reliability: float
    status: str
    ranked_df: pd.DataFrame
    all_predictions_df: pd.DataFrame
    metadata: Dict
    is_executable: bool = False


class MultiStockPredictor:
    """Trains, versions, loads, and serves calibrated multi-horizon NSE predictions."""

    def __init__(
        self,
        store: Optional[ModelStore] = None,
        manager: Optional[MarketDataManager] = None,
    ):
        self.store = store or ModelStore()
        self.manager = manager or MarketDataManager()

    def train_and_save_horizons(
        self,
        horizons: List[int],
        stock_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        sector_map: Optional[Dict[str, str]] = None,
        nifty_df: Optional[pd.DataFrame] = None,
        symbols: Optional[List[str]] = None,
        period: str = "3y",
        n_splits: int = 4,
    ) -> Dict[int, str]:
        """Build pooled dataset once, then run purged walk-forward comparison & save per horizon."""
        dataset = build_multi_stock_dataset(
            stock_dfs=stock_dfs,
            sector_map=sector_map,
            nifty_df=nifty_df,
            symbols=symbols,
            period=period,
            manager=self.manager,
        )
        if dataset.empty:
            raise RuntimeError("Failed to build multi-stock dataset (no valid stock data).")

        n_stocks = int(dataset["symbol"].nunique())
        max_ts = str(dataset["timestamp"].max())
        versions: Dict[int, str] = {}

        for h in horizons:
            res = train_and_compare_horizon(dataset, horizon=h, n_splits=n_splits)
            n_samples = int(dataset[f"target_up_{h}d"].notna().sum())
            ver = self.store.save(res, n_stocks=n_stocks, n_samples=n_samples, data_max_timestamp=max_ts)
            versions[h] = ver

        return versions

    def predict_horizon(
        self,
        horizon: int,
        stock_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        sector_map: Optional[Dict[str, str]] = None,
        nifty_df: Optional[pd.DataFrame] = None,
        symbols: Optional[List[str]] = None,
        period: str = "1y",
        ranking_cfg: RankingConfig = RankingConfig(),
        cost_cfg: Optional[CostConfig] = None,
        as_of: Optional[datetime] = None,
        max_data_age_days: int = 7,
        holidays: Optional[List[str]] = None,
        special_sessions: Optional[List[str]] = None,
        authoritative_future_sessions: Optional[List[str]] = None,
    ) -> HorizonPredictionOutput:
        """Load saved model for `horizon` and score/rank latest NSE stocks with full Swing safety."""
        return self._run_horizon_inference(
            horizon=horizon,
            stock_dfs=stock_dfs,
            sector_map=sector_map,
            nifty_df=nifty_df,
            symbols=symbols,
            period=period,
            ranking_cfg=ranking_cfg,
            cost_cfg=cost_cfg,
            as_of=as_of,
            enforce_safety=True,
            max_data_age_days=max_data_age_days,
            holidays=holidays,
            special_sessions=special_sessions,
            authoritative_future_sessions=authoritative_future_sessions,
        )

    def predict_horizon_replay(
        self,
        horizon: int,
        stock_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        sector_map: Optional[Dict[str, str]] = None,
        nifty_df: Optional[pd.DataFrame] = None,
        symbols: Optional[List[str]] = None,
        period: str = "1y",
        ranking_cfg: RankingConfig = RankingConfig(),
        cost_cfg: Optional[CostConfig] = None,
        as_of: Optional[datetime] = None,
    ) -> HorizonPredictionOutput:
        """Test/replay-only scoring path (NOT for executable Swing predictions or shadow logging)."""
        return self._run_horizon_inference(
            horizon=horizon,
            stock_dfs=stock_dfs,
            sector_map=sector_map,
            nifty_df=nifty_df,
            symbols=symbols,
            period=period,
            ranking_cfg=ranking_cfg,
            cost_cfg=cost_cfg,
            as_of=as_of,
            enforce_safety=False,
        )

    def _run_horizon_inference(
        self,
        horizon: int,
        stock_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        sector_map: Optional[Dict[str, str]] = None,
        nifty_df: Optional[pd.DataFrame] = None,
        symbols: Optional[List[str]] = None,
        period: str = "1y",
        ranking_cfg: RankingConfig = RankingConfig(),
        cost_cfg: Optional[CostConfig] = None,
        as_of: Optional[datetime] = None,
        enforce_safety: bool = True,
        max_data_age_days: int = 7,
        holidays: Optional[List[str]] = None,
        special_sessions: Optional[List[str]] = None,
        authoritative_future_sessions: Optional[List[str]] = None,
    ) -> HorizonPredictionOutput:
        now_ist = require_ist_timestamp(as_of) if as_of is not None else datetime.now(tz=IST)

        artifact, meta = self.store.load_latest(horizon)
        if artifact is None or meta is None:
            raise FileNotFoundError(
                f"No trained model found for {horizon}d horizon. Train models first."
            )

        resolved_sector_map = sector_map or {
            sym: sec
            for sec, syms in DEFAULT_UNIVERSE.items()
            if sec != "Indices (F&O)"
            for sym in syms
        }
        resolved_stock_dfs = stock_dfs
        resolved_nifty_df = nifty_df
        if resolved_stock_dfs is None:
            target_syms = symbols or list(resolved_sector_map.keys())
            resolved_stock_dfs = {}
            for sym in target_syms:
                try:
                    resp = self.manager.get_ohlcv(sym, period=period, interval="1d", cache_ttl_hours=12)
                    if not resp.df.empty:
                        resolved_stock_dfs[sym] = resp.df
                except Exception:
                    continue
            if resolved_nifty_df is None:
                try:
                    resolved_nifty_df = self.manager.get_ohlcv("^NSEI", period=period, interval="1d", cache_ttl_hours=12).df
                except Exception:
                    resolved_nifty_df = None

        auto_adj_rejected: List[str] = []
        unknown_basis_rejected: List[str] = []
        partial_day_rejected: List[str] = []
        filtered_stock_dfs = resolved_stock_dfs
        if enforce_safety:
            filtered_stock_dfs = {}
            for sym, df in resolved_stock_dfs.items():
                if df is None or df.empty:
                    continue
                adj_state = inspect_price_adjustment_state(df)
                p_basis = adj_state["price_basis"]
                if p_basis == PRICE_BASIS_YFINANCE_AUTO or adj_state["has_executable_ohlc"] is False:
                    auto_adj_rejected.append(sym)
                    continue
                if p_basis not in EXECUTABLE_SWING_BASES:
                    unknown_basis_rejected.append(sym)
                    continue
                ts_col = df["timestamp"] if "timestamp" in df.columns else df.index
                latest_bar_dt = pd.to_datetime(ts_col).max()
                if pd.isna(latest_bar_dt) or not is_completed_daily_bar(latest_bar_dt.date(), now_ist):
                    partial_day_rejected.append(sym)
                    continue
                filtered_stock_dfs[sym] = df

            if not filtered_stock_dfs:
                reasons = []
                if auto_adj_rejected:
                    reasons.append(f"AUTO_ADJUSTED_OHLC_REJECTED ({len(auto_adj_rejected)} symbol(s))")
                if unknown_basis_rejected:
                    reasons.append(f"UNKNOWN_OR_MIXED_PRICE_BASIS_REJECTED ({len(unknown_basis_rejected)} symbol(s))")
                if partial_day_rejected:
                    reasons.append(f"PARTIAL_DAY_CANDLE_REJECTED ({len(partial_day_rejected)} symbol(s))")
                reason_str = "; ".join(reasons) if reasons else "No executable historical data available."
                return HorizonPredictionOutput(
                    horizon=horizon,
                    model_name=artifact["best_model_name"],
                    trained_at=meta["trained_at"],
                    model_version=meta["version"],
                    data_freshness="REJECTED",
                    stocks_evaluated=0,
                    model_reliability=float(artifact["reliability_score"]),
                    status=f"NO TRADE — {reason_str}",
                    ranked_df=pd.DataFrame(),
                    all_predictions_df=pd.DataFrame(),
                    metadata={
                        **meta,
                        "is_replay_only": False,
                        "auto_adjusted_rejected": auto_adj_rejected,
                        "unknown_basis_rejected": unknown_basis_rejected,
                        "partial_day_rejected": partial_day_rejected,
                    },
                )

        feat_df = build_multi_stock_dataset(
            stock_dfs=filtered_stock_dfs,
            sector_map=resolved_sector_map,
            nifty_df=resolved_nifty_df,
            symbols=symbols,
            period=period,
            manager=self.manager,
        )
        if feat_df.empty:
            return HorizonPredictionOutput(
                horizon=horizon,
                model_name=artifact["best_model_name"],
                trained_at=meta["trained_at"],
                model_version=meta["version"],
                data_freshness="UNAVAILABLE",
                stocks_evaluated=0,
                model_reliability=float(artifact["reliability_score"]),
                status="NO TRADE — No market data available for inference.",
                ranked_df=pd.DataFrame(),
                all_predictions_df=pd.DataFrame(),
                metadata=meta,
            )

        # Latest row per stock
        latest = feat_df.sort_values("timestamp").groupby("symbol", as_index=False).tail(1).reset_index(drop=True)
        cols = artifact.get("feature_columns", FEATURE_COLUMNS)
        X = latest[cols].values

        clf = artifact["clf_pipeline"]
        reg = artifact["reg_pipeline"]
        calibrator = artifact.get("calibrator")
        reliability = float(artifact.get("reliability_score", 0.0))
        oof_downside_p20 = float(artifact.get("oof_downside_p20_pct", -4.0))

        raw_probs = clf.predict_proba(X)[:, 1]
        if calibrator is not None:
            cal_probs = np.clip(calibrator.predict(raw_probs), 0.01, 0.99)
        else:
            cal_probs = np.clip(raw_probs, 0.01, 0.99)

        exp_ret_pct = reg.predict(X) * 100.0

        # Expected downside scaled by stock volatility & OOF 20th-percentile tail
        vol_20 = latest["volatility_20d"].fillna(0.25).values
        horizon_vol_pct = vol_20 * np.sqrt(horizon / 252.0) * 100.0
        exp_downside_pct = -np.maximum(abs(oof_downside_p20), 1.25 * horizon_vol_pct)
        risk_reward = np.where(
            np.abs(exp_downside_pct) > 0,
            exp_ret_pct / np.abs(exp_downside_pct),
            0.0,
        )

        # Check data staleness, completed-bar integrity, and Swing 09:15 IST cutoff
        latest_ts = pd.to_datetime(latest["timestamp"]).max()
        age_days = (now_ist.date() - latest_ts.date()).days if not pd.isna(latest_ts) else 999
        freshness = f"{latest_ts.strftime('%Y-%m-%d')} ({age_days}d ago)" if not pd.isna(latest_ts) else "UNKNOWN"
        signal_date_str = latest_ts.strftime("%Y-%m-%d") if not pd.isna(latest_ts) else now_ist.strftime("%Y-%m-%d")

        trade_dates = compute_swing_trade_dates(
            signal_date=signal_date_str,
            horizon=horizon,
            holidays=holidays,
            special_sessions=special_sessions,
            authoritative_future_sessions=authoritative_future_sessions,
        )
        cutoff = evaluate_swing_prediction_cutoff(now_ist, target_entry_date=trade_dates.entry_date)
        now_utc_iso = now_ist.astimezone(timezone.utc).isoformat(timespec="seconds")
        inf_env = capture_runtime_environment()
        inf_env_hash = compute_environment_hash(inf_env)
        inf_git = get_git_commit_info()
        resolved_cost_cfg = cost_cfg or CostConfig()
        feat_version = str(artifact.get("feature_version", meta.get("feature_version", "")))

        enriched_meta = {
            **meta,
            "is_replay_only": not enforce_safety,
            "model_version": meta.get("version"),
            "artifact_sha256": meta.get("artifact_sha256"),
            "artifact_hash_status": meta.get("artifact_hash_status"),
            "historically_verified": meta.get("historically_verified"),
            "latest_pointer_hash_status": meta.get("latest_pointer_hash_status"),
            "feature_version": feat_version,
            "feature_columns": list(cols),
            "signal_date": trade_dates.signal_date,
            "target_entry_date": trade_dates.entry_date,
            "target_exit_date": trade_dates.exit_date,
            "calendar_authority": trade_dates.authority_status,
            "cutoff_status": cutoff.status,
            "cutoff_ist": cutoff.cutoff_ist,
            "prediction_time_ist": now_ist.isoformat(timespec="seconds"),
            "logged_at_utc": now_utc_iso,
            "inference_data_max_timestamp": latest_ts.isoformat() if not pd.isna(latest_ts) else None,
            "train_data_max_timestamp": meta.get("data_max_timestamp"),
            "inference_environment": inf_env,
            "inference_env_hash": inf_env_hash,
            "inference_git_commit": inf_git.get("git_commit"),
            "inference_git_dirty": inf_git.get("git_dirty"),
            "inference_git_available": inf_git.get("git_available"),
            "train_environment": meta.get("train_environment"),
            "train_env_hash": meta.get("train_env_hash"),
            "train_git_commit": meta.get("git_commit"),
            "ranking_cfg_json": ranking_cfg.to_canonical_json(),
            "cost_cfg_json": resolved_cost_cfg.to_canonical_json(),
            "symbols_evaluated": len(latest),
            "symbols_passed_individual_gates": 0,
            "portfolio_allocation_applied": False,
            "auto_adjusted_rejected": auto_adj_rejected,
            "unknown_basis_rejected": unknown_basis_rejected,
            "partial_day_rejected": partial_day_rejected,
        }

        if enforce_safety:
            if pd.isna(latest_ts) or not is_completed_daily_bar(latest_ts.date(), now_ist):
                return HorizonPredictionOutput(
                    horizon=horizon,
                    model_name=artifact["best_model_name"],
                    trained_at=meta["trained_at"],
                    model_version=meta["version"],
                    data_freshness=freshness,
                    stocks_evaluated=0,
                    model_reliability=float(artifact["reliability_score"]),
                    status=f"NO TRADE — PARTIAL_DAY_CANDLE_REJECTED: latest bar {signal_date_str} is not a completed session as of {now_ist.isoformat(timespec='seconds')}.",
                    ranked_df=pd.DataFrame(),
                    all_predictions_df=pd.DataFrame(),
                    metadata=enriched_meta,
                )
            if not cutoff.is_valid:
                return HorizonPredictionOutput(
                    horizon=horizon,
                    model_name=artifact["best_model_name"],
                    trained_at=meta["trained_at"],
                    model_version=meta["version"],
                    data_freshness=freshness,
                    stocks_evaluated=0,
                    model_reliability=float(artifact["reliability_score"]),
                    status=f"NO TRADE — {cutoff.status}: {cutoff.reason}",
                    ranked_df=pd.DataFrame(),
                    all_predictions_df=pd.DataFrame(),
                    metadata=enriched_meta,
                )
            if age_days > max_data_age_days:
                return HorizonPredictionOutput(
                    horizon=horizon,
                    model_name=artifact["best_model_name"],
                    trained_at=meta["trained_at"],
                    model_version=meta["version"],
                    data_freshness=freshness,
                    stocks_evaluated=0,
                    model_reliability=float(artifact["reliability_score"]),
                    status=f"NO TRADE — STALE_DATA_REJECTED: latest data {signal_date_str} is {age_days}d old (> {max_data_age_days}d).",
                    ranked_df=pd.DataFrame(),
                    all_predictions_df=pd.DataFrame(),
                    metadata=enriched_meta,
                )

        na_counts = latest[cols].isna().sum(axis=1).values
        conf_labels = []
        for na_c in na_counts:
            if na_c > 5:
                conf_labels.append("UNAVAILABLE")
            elif calibrator is None or reliability < 35.0 or age_days > 7:
                conf_labels.append("LOW_CONFIDENCE")
            else:
                conf_labels.append("CALIBRATED")

        raw_feature_vectors: List[Optional[List[Optional[float]]]] = []
        feature_hashes: List[Optional[str]] = []
        serialization_errors: List[Dict[str, str]] = []
        for idx_row in range(len(latest)):
            sym_name = str(latest["symbol"].iloc[idx_row])
            try:
                vec, f_hash = serialize_raw_feature_row(
                    X[idx_row],
                    feature_version=feat_version,
                    feature_columns=cols,
                )
                raw_feature_vectors.append(vec)
                feature_hashes.append(f_hash)
            except Exception as exc:
                raw_feature_vectors.append(None)
                feature_hashes.append(None)
                serialization_errors.append({"symbol": sym_name, "error": str(exc)})

        if serialization_errors:
            enriched_meta["feature_serialization_errors"] = serialization_errors
            return HorizonPredictionOutput(
                horizon=horizon,
                model_name=artifact["best_model_name"],
                trained_at=meta["trained_at"],
                model_version=meta["version"],
                data_freshness=freshness,
                stocks_evaluated=0,
                model_reliability=float(artifact["reliability_score"]),
                status=f"NO TRADE — FEATURE_SERIALIZATION_FAILED: {serialization_errors}",
                ranked_df=pd.DataFrame(),
                all_predictions_df=pd.DataFrame(),
                metadata=enriched_meta,
                is_executable=False,
            )

        pred_time = now_ist.isoformat(timespec="seconds")
        all_preds = pd.DataFrame(
            {
                "symbol": latest["symbol"],
                "sector": latest["sector"],
                "close": np.round(latest["close"].values, 2),
                "prob_up": np.round(cal_probs, 3),
                "prob_down": np.round(1.0 - cal_probs, 3),
                "raw_prob_up": raw_probs.astype(float),
                "calibrated_prob_up": cal_probs.astype(float),
                "expected_return_pct": np.round(exp_ret_pct, 2),
                "expected_return_raw_pct": exp_ret_pct.astype(float),
                "expected_downside_pct": np.round(exp_downside_pct, 2),
                "risk_reward": np.round(risk_reward, 2),
                "avg_turnover_cr_20d": np.round(latest["avg_turnover_cr_20d"].values, 2),
                "volatility_20d": np.round(vol_20, 3),
                "rel_strength_nifty_20d": np.round(latest["rel_strength_nifty_20d"].fillna(0.0).values, 4),
                "model_reliability": reliability,
                "confidence_label": conf_labels,
                "prediction_timestamp": pred_time,
                "data_timestamp": pd.to_datetime(latest["timestamp"]).dt.strftime("%Y-%m-%d"),
                "price_basis": latest["price_basis"].values if "price_basis" in latest.columns else "unknown",
                "raw_feature_values": raw_feature_vectors,
                "feature_hash": feature_hashes,
            }
        )

        all_preds, n_passed_gates = evaluate_individual_gates(all_preds, cfg=ranking_cfg)
        enriched_meta["symbols_passed_individual_gates"] = n_passed_gates

        ranked_df, status = rank_stocks(all_preds, cfg=ranking_cfg)
        is_exec = bool(enforce_safety and not ranked_df.empty and not status.startswith("NO TRADE"))
        if not enforce_safety:
            status = f"REPLAY_ONLY (NON-EXECUTABLE) — {status}"

        return HorizonPredictionOutput(
            horizon=horizon,
            model_name=artifact["best_model_name"],
            trained_at=meta["trained_at"],
            model_version=meta["version"],
            data_freshness=freshness,
            stocks_evaluated=len(all_preds),
            model_reliability=reliability,
            status=status,
            ranked_df=ranked_df,
            all_predictions_df=all_preds.sort_values("prob_up", ascending=False).reset_index(drop=True),
            metadata=enriched_meta,
            is_executable=is_exec,
        )
