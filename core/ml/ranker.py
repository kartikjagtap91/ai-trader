"""Multi-factor NSE stock ranking engine with liquidity, downside, and NO TRADE filters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class RankingConfig:
    min_calibrated_prob: float = 0.54
    min_expected_return_pct: float = 0.5
    min_risk_reward: float = 1.15
    min_turnover_cr: float = 1.0
    max_annual_volatility: float = 0.70
    min_model_reliability: float = 30.0


def rank_stocks(
    predictions_df: pd.DataFrame,
    cfg: RankingConfig = RankingConfig(),
) -> Tuple[pd.DataFrame, str]:
    """Rank stocks across probability, return, downside, liquidity, vol, relative strength & reliability.

    Returns (ranked_df, status_message). Returns empty DataFrame + 'NO TRADE' if no stock qualifies.
    """
    if predictions_df is None or predictions_df.empty:
        return pd.DataFrame(), "NO TRADE — No stock predictions available."

    df = predictions_df.copy()

    # Eligibility gates
    eligible = df[
        (df["confidence_label"] != "UNAVAILABLE")
        & (df["prob_up"] >= cfg.min_calibrated_prob)
        & (df["expected_return_pct"] >= cfg.min_expected_return_pct)
        & (df["risk_reward"] >= cfg.min_risk_reward)
        & (df["avg_turnover_cr_20d"] >= cfg.min_turnover_cr)
        & (df["volatility_20d"] <= cfg.max_annual_volatility)
        & (df["model_reliability"] >= cfg.min_model_reliability)
    ].copy()

    if eligible.empty:
        return pd.DataFrame(), "NO TRADE — No NSE stock met minimum calibrated probability, risk/reward, and liquidity criteria."

    # Multi-factor composite ranking score (never probability alone)
    prob_z = (eligible["prob_up"] - 0.50) * 100.0
    ret_score = eligible["expected_return_pct"].clip(-10.0, 25.0) * 1.8
    rr_score = eligible["risk_reward"].clip(0.0, 5.0) * 6.0
    rel_str = (eligible["rel_strength_nifty_20d"] * 100.0).clip(-15.0, 15.0) * 0.6
    liq_score = np.log1p(eligible["avg_turnover_cr_20d"].clip(0.0, 500.0)) * 2.0
    vol_penalty = (eligible["volatility_20d"].clip(0.0, 1.0) * 100.0) * 0.15
    rel_bonus = eligible["model_reliability"] * 0.15

    eligible["rank_score"] = (
        prob_z + ret_score + rr_score + rel_str + liq_score + rel_bonus - vol_penalty
    ).round(2)

    eligible = eligible.sort_values("rank_score", ascending=False).reset_index(drop=True)
    eligible.insert(0, "rank", np.arange(1, len(eligible) + 1))
    return eligible, f"QUALIFIED ({len(eligible)} stock(s) passed all filters)"
