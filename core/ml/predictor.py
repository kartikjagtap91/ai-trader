"""Inference & training orchestrator loading saved versioned models (no refresh retraining)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from core.data.data_validator import IST
from core.data.market_data_manager import MarketDataManager
from core.ml.dataset_builder import (
    FEATURE_COLUMNS,
    build_multi_stock_dataset,
    compute_stock_features,
)
from core.ml.model_comparison import train_and_compare_horizon
from core.ml.model_store import ModelStore
from core.ml.ranker import RankingConfig, rank_stocks


@dataclass
class HorizonPredictionOutput:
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
    ) -> HorizonPredictionOutput:
        """Load saved model for `horizon` and score/rank latest NSE stocks without retraining."""
        artifact, meta = self.store.load_latest(horizon)
        if artifact is None or meta is None:
            raise FileNotFoundError(
                f"No trained model found for {horizon}d horizon. Train models first."
            )

        feat_df = build_multi_stock_dataset(
            stock_dfs=stock_dfs,
            sector_map=sector_map,
            nifty_df=nifty_df,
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

        # Check data staleness & minimum feature completeness
        now_ist = datetime.now(tz=IST)
        latest_ts = pd.to_datetime(latest["timestamp"]).max()
        age_days = (now_ist.date() - latest_ts.date()).days if not pd.isna(latest_ts) else 999
        freshness = f"{latest_ts.strftime('%Y-%m-%d')} ({age_days}d ago)" if not pd.isna(latest_ts) else "UNKNOWN"

        na_counts = latest[cols].isna().sum(axis=1).values
        conf_labels = []
        for na_c in na_counts:
            if na_c > 5:
                conf_labels.append("UNAVAILABLE")
            elif calibrator is None or reliability < 35.0 or age_days > 7:
                conf_labels.append("LOW_CONFIDENCE")
            else:
                conf_labels.append("CALIBRATED")

        pred_time = now_ist.isoformat(timespec="seconds")
        all_preds = pd.DataFrame(
            {
                "symbol": latest["symbol"],
                "sector": latest["sector"],
                "close": np.round(latest["close"].values, 2),
                "prob_up": np.round(cal_probs, 3),
                "prob_down": np.round(1.0 - cal_probs, 3),
                "expected_return_pct": np.round(exp_ret_pct, 2),
                "expected_downside_pct": np.round(exp_downside_pct, 2),
                "risk_reward": np.round(risk_reward, 2),
                "avg_turnover_cr_20d": np.round(latest["avg_turnover_cr_20d"].values, 2),
                "volatility_20d": np.round(vol_20, 3),
                "rel_strength_nifty_20d": np.round(latest["rel_strength_nifty_20d"].fillna(0.0).values, 4),
                "model_reliability": reliability,
                "confidence_label": conf_labels,
                "prediction_timestamp": pred_time,
                "data_timestamp": pd.to_datetime(latest["timestamp"]).dt.strftime("%Y-%m-%d"),
            }
        )

        ranked_df, status = rank_stocks(all_preds, cfg=ranking_cfg)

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
            metadata=meta,
        )
