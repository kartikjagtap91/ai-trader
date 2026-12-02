"""Multi-factor AI & Quantitative Signal Engine (Technical + ML + Fundamentals)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


@dataclass
class TradeSignal:
    symbol: str
    action: str  # "BUY" | "SELL" | "HOLD"
    price: float
    confidence: float  # 0 to 100
    ml_up_prob: float  # 0 to 1
    predicted_upside_pct: float  # dynamic ML-predicted 20d upside %
    fundamental_score: Optional[float]  # 0 to 100, or None if unavailable point-in-time
    atr: float
    suggested_stop_loss: float
    suggested_take_profit: float
    regime: str  # "UPTREND" | "DOWNTREND" | "SIDEWAYS"
    rationale: List[str] = field(default_factory=list)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators on an OHLCV DataFrame without lookahead."""
    data = df.copy()
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    vol = data["Volume"]

    data["EMA_20"] = close.ewm(span=20, adjust=False).mean()
    data["EMA_50"] = close.ewm(span=50, adjust=False).mean()
    data["EMA_200"] = close.ewm(span=200, adjust=False).mean()

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    data["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    data["BB_Upper"] = sma20 + 2.0 * std20
    data["BB_Lower"] = sma20 - 2.0 * std20

    # ATR(14)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["ATR_14"] = tr.rolling(14).mean()

    # Volume Ratio & Momentum
    data["Vol_Ratio"] = vol / vol.rolling(20).mean().replace(0, np.nan)
    data["Ret_5d"] = close.pct_change(5)
    data["Ret_20d"] = close.pct_change(20)
    data["Volatility_20d"] = close.pct_change().rolling(20).std() * np.sqrt(252)

    return data


def _compute_ml_predictions(feat_df: pd.DataFrame, cls_horizon: int = 5, reg_horizon: int = 20) -> tuple[float, float]:
    """Train walk-forward RF Classifier (5d up-prob) & Regressor (20d max-upside %) with zero lookahead."""
    feature_cols = [
        "RSI_14",
        "MACD",
        "MACD_Signal",
        "Vol_Ratio",
        "Ret_5d",
        "Ret_20d",
        "Volatility_20d",
    ]
    work = feat_df.copy()
    work["EMA_Spread"] = (work["EMA_20"] - work["EMA_50"]) / work["Close"]
    cols = feature_cols + ["EMA_Spread"]
    latest = work[cols].iloc[[-1]]
    if latest.isna().any(axis=1).iloc[0]:
        return 0.50, 12.0

    # 1. Classifier: 5-day direction probability
    prob = 0.50
    work["Target_Cls"] = (work["Close"].shift(-cls_horizon) > work["Close"]).astype(int)
    train_cls = work.iloc[:-cls_horizon].dropna(subset=cols + ["Target_Cls"]).iloc[-400:]
    if len(train_cls) >= 80 and len(np.unique(train_cls["Target_Cls"].values)) >= 2:
        clf = RandomForestClassifier(
            n_estimators=80, max_depth=4, min_samples_leaf=8, random_state=42, n_jobs=1
        )
        clf.fit(train_cls[cols].values, train_cls["Target_Cls"].values)
        prob = float(clf.predict_proba(latest.values)[0][1])

    # 2. Regressor: 20-day forward peak upside % (how high the stock can realistically run)
    upside_pct = 14.0
    fwd_peak = work["High"].iloc[::-1].rolling(reg_horizon).max().iloc[::-1].shift(-1)
    work["Target_Reg"] = ((fwd_peak / work["Close"]) - 1.0) * 100.0
    train_reg = work.iloc[:-reg_horizon].dropna(subset=cols + ["Target_Reg"]).iloc[-400:]
    if len(train_reg) >= 80:
        reg = RandomForestRegressor(
            n_estimators=80, max_depth=5, min_samples_leaf=8, random_state=42, n_jobs=1
        )
        reg.fit(train_reg[cols].values, train_reg["Target_Reg"].values)
        pred_up = float(reg.predict(latest.values)[0])
        upside_pct = max(4.0, round(pred_up, 2))

    return prob, upside_pct


def generate_signal(
    symbol: str,
    df: pd.DataFrame,
    fundamental_score: Optional[float] = 60.0,
    stop_loss_pct: float = 0.05,
    take_profit_pct: float = 0.14,
    use_ml: bool = True,
) -> TradeSignal:
    """Generate a high-conviction BUY / SELL / HOLD signal with trend, pullback & ATR filters."""
    feat = add_indicators(df)
    last = feat.iloc[-1]
    prev_5 = feat.iloc[-6] if len(feat) >= 6 else feat.iloc[0]
    price = float(last["Close"])
    atr = float(last["ATR_14"]) if not pd.isna(last["ATR_14"]) else price * 0.02

    ema20 = float(last["EMA_20"])
    ema50 = float(last["EMA_50"])
    ema50_prev = float(prev_5["EMA_50"])
    ema200 = float(last["EMA_200"])
    rsi = float(last["RSI_14"]) if not pd.isna(last["RSI_14"]) else 50.0
    macd = float(last["MACD"])
    macd_sig = float(last["MACD_Signal"])
    bb_upper = float(last["BB_Upper"]) if not pd.isna(last["BB_Upper"]) else price * 1.1
    vol_ratio = float(last["Vol_Ratio"]) if not pd.isna(last["Vol_Ratio"]) else 1.0

    # Regime classification
    if price > ema50 and ema20 > ema50 and ema50 >= ema50_prev:
        regime = "UPTREND"
    elif price < ema50 and ema20 < ema50:
        regime = "DOWNTREND"
    else:
        regime = "SIDEWAYS"

    rationale: List[str] = []
    score = 50.0

    # 1. Structural Trend Alignment (mandatory for high-win-rate entries)
    if regime == "UPTREND" and price > ema200:
        score += 18
        rationale.append("Confirmed uptrend: Price > EMA200, EMA20 > EMA50 (rising)")
    elif regime == "UPTREND":
        score += 12
        rationale.append("Uptrend: Price & EMA20 above rising EMA50")
    elif regime == "DOWNTREND":
        score -= 18
        rationale.append("Downtrend: Price & EMA20 below EMA50")

    # 2. Momentum & Pullback Quality (avoid chasing overbought spikes)
    if macd > macd_sig:
        score += 8
        rationale.append("MACD bullish above signal line")
    else:
        score -= 8
        rationale.append("MACD below signal line")

    if 46 <= rsi <= 66:
        score += 10
        rationale.append(f"Optimal momentum zone (RSI {rsi:.1f})")
    elif rsi > 72 or price > bb_upper:
        score -= 14
        rationale.append(f"Overextended (RSI {rsi:.1f}) — avoid chasing")
    elif rsi < 38:
        score -= 6
        rationale.append(f"Weak RSI ({rsi:.1f}) — wait for confirmation")

    # 3. Volume confirmation
    if vol_ratio >= 1.15:
        score += 5
        rationale.append(f"Volume support ({vol_ratio:.2f}x 20-day avg)")

    # 4. Fundamental quality filter (skip cleanly if point-in-time score is unavailable)
    if fundamental_score is None:
        rationale.append("Historical fundamentals unavailable (point-in-time neutral)")
    elif fundamental_score >= 70:
        score += 8
        rationale.append(f"Strong balance sheet (Score {fundamental_score:.0f}/100)")
    elif fundamental_score < 45:
        score -= 14
        rationale.append(f"Weak balance sheet (Score {fundamental_score:.0f}/100) — penalized")

    # 5. Walk-forward ML probability & dynamic upside prediction
    if use_ml:
        ml_prob, ml_upside_pct = _compute_ml_predictions(feat)
        if ml_prob >= 0.56:
            score += 9
            rationale.append(f"Walk-forward ML bullish ({ml_prob*100:.1f}% 5d up-prob)")
        elif ml_prob <= 0.44:
            score -= 9
            rationale.append(f"Walk-forward ML bearish ({ml_prob*100:.1f}% 5d up-prob)")
        if ml_upside_pct >= 12.0:
            score += 6
            rationale.append(f"ML 20d upside forecast: +{ml_upside_pct:.1f}%")
    else:
        ml_prob = 0.50
        ml_upside_pct = round(max(take_profit_pct * 100.0, (4.5 * atr / price) * 100.0), 2)

    confidence = max(0.0, min(100.0, round(score, 1)))

    # Strict entry: require UPTREND + healthy RSI + high confidence
    fund_ok = (fundamental_score is None) or (fundamental_score >= 45)
    if regime == "UPTREND" and rsi <= 68 and confidence >= 68 and fund_ok:
        action = "BUY"
    elif regime == "DOWNTREND" and confidence <= 34:
        action = "SELL"
    else:
        action = "HOLD"

    # ATR-adaptive stop loss (wide enough to avoid daily noise whipsaws)
    atr_sl_dist = max(2.2 * atr, price * stop_loss_pct)
    atr_sl_dist = min(atr_sl_dist, price * 0.08)  # cap max SL at 8%
    sl_price = round(price - atr_sl_dist, 2)

    # Dynamic uncapped target based on ML upside forecast & minimum 2.5:1 R:R
    min_rr_upside_pct = ((atr_sl_dist * 2.5) / price) * 100.0
    final_upside_pct = round(max(ml_upside_pct, min_rr_upside_pct, take_profit_pct * 100.0), 2)
    tp_price = round(price * (1.0 + final_upside_pct / 100.0), 2)

    return TradeSignal(
        symbol=symbol,
        action=action,
        price=round(price, 2),
        confidence=confidence,
        ml_up_prob=round(ml_prob, 3),
        predicted_upside_pct=final_upside_pct,
        fundamental_score=fundamental_score,
        atr=round(atr, 2),
        suggested_stop_loss=sl_price,
        suggested_take_profit=tp_price,
        regime=regime,
        rationale=rationale,
    )
