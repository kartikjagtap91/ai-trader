"""Near-Expiry F&O pricing, Greeks, Option Chain, and Multi-Timeframe Intraday Chart Engine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import FNO_SPECS, RISK_FREE_RATE
from core.strategy import add_indicators, generate_signal


@dataclass
class OptionGreeks:
    price: float
    delta: float
    gamma: float
    theta_per_day: float
    vega: float


@dataclass
class IntradayChartAnalysis:
    trend: str  # "BULLISH" | "BEARISH" | "CHOPPY"
    ema9: float
    ema21: float
    vwap: float
    efficiency_ratio: float  # 0 (pure chop) to 1 (clean trend)
    is_choppy: bool
    summary: str


@dataclass
class FnOSignal:
    index_symbol: str
    index_name: str
    spot_price: float
    iv_annual: float
    expiry_date: str
    expiry_tag: str
    days_to_expiry: int
    lot_size: int
    regime: str
    intraday_trend: str
    efficiency_ratio: float
    direction: str  # "BULLISH" | "BEARISH" | "NEUTRAL"
    instrument_type: str  # "CE" | "PE" | "NONE"
    contract_symbol: str
    strike: float
    entry_premium: float
    stop_loss_premium: float
    take_profit_premium: float
    confidence: float
    ml_up_prob: float
    rationale: List[str] = field(default_factory=list)


def get_nearest_expiry(
    expiry_weekday: int = 3,  # 3 = Thursday
    ref_dt: Optional[datetime] = None,
) -> Tuple[date, int, str]:
    """Return (nearest_expiry_date, days_to_expiry, tag like '03DEC26')."""
    now = ref_dt or datetime.now()
    today = now.date()
    days_ahead = (expiry_weekday - today.weekday()) % 7
    if days_ahead == 0 and now.hour >= 15 and now.minute >= 30:
        days_ahead = 7
    exp_date = today + timedelta(days=days_ahead)
    dte = max(1, days_ahead)  # floor at 1 calendar day for stable BS pricing on expiry day
    tag = exp_date.strftime("%d%b%y").upper()
    return exp_date, dte, tag


def black_scholes_greeks(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    vol: float,
    option_type: str,  # "CE" | "PE"
) -> OptionGreeks:
    """Compute Black-Scholes option price and Greeks."""
    t = max(t_years, 1e-4)
    v = max(vol, 0.05)
    sqrt_t = math.sqrt(t)

    d1 = (math.log(spot / strike) + (rate + 0.5 * v * v) * t) / (v * sqrt_t)
    d2 = d1 - v * sqrt_t

    pdf_d1 = norm.pdf(d1)
    disc = math.exp(-rate * t)

    if option_type == "CE":
        price = spot * norm.cdf(d1) - strike * disc * norm.cdf(d2)
        delta = norm.cdf(d1)
        theta_annual = -(spot * pdf_d1 * v) / (2.0 * sqrt_t) - rate * strike * disc * norm.cdf(d2)
    else:
        price = strike * disc * norm.cdf(-d2) - spot * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0
        theta_annual = -(spot * pdf_d1 * v) / (2.0 * sqrt_t) + rate * strike * disc * norm.cdf(-d2)

    gamma = pdf_d1 / (spot * v * sqrt_t)
    vega = spot * pdf_d1 * sqrt_t / 100.0

    return OptionGreeks(
        price=max(0.5, round(price, 2)),
        delta=round(delta, 3),
        gamma=round(gamma, 5),
        theta_per_day=round(theta_annual / 365.0, 2),
        vega=round(vega, 2),
    )


def estimate_index_iv(df: pd.DataFrame) -> float:
    """Estimate implied volatility from 20-day realized vol with a 15% risk premium."""
    ind = add_indicators(df)
    rv = float(ind["Volatility_20d"].dropna().iloc[-1]) if not ind["Volatility_20d"].dropna().empty else 0.16
    return round(max(0.12, min(0.45, rv * 1.15)), 4)


def analyze_intraday_chart(intraday_df: pd.DataFrame) -> IntradayChartAnalysis:
    """Analyze 15m/5m intraday chart structure, VWAP, EMA9/21, and chop/fluctuation filter."""
    if intraday_df is None or len(intraday_df) < 25:
        return IntradayChartAnalysis(
            trend="CHOPPY",
            ema9=0.0,
            ema21=0.0,
            vwap=0.0,
            efficiency_ratio=0.0,
            is_choppy=True,
            summary="Insufficient intraday bars — waiting for clearer chart structure.",
        )

    work = intraday_df.copy()
    close = work["Close"]
    work["EMA_9"] = close.ewm(span=9, adjust=False).mean()
    work["EMA_21"] = close.ewm(span=21, adjust=False).mean()

    typical = (work["High"] + work["Low"] + close) / 3.0
    vol = work["Volume"].replace(0, np.nan).fillna(1.0)
    # Rolling 20-bar VWAP proxy (works even on index feeds with synthetic/zero volume)
    vwap_series = (typical * vol).rolling(20).sum() / vol.rolling(20).sum()

    last_px = float(close.iloc[-1])
    ema9 = float(work["EMA_9"].iloc[-1])
    ema21 = float(work["EMA_21"].iloc[-1])
    vwap = float(vwap_series.iloc[-1]) if not pd.isna(vwap_series.iloc[-1]) else last_px

    # Kaufman Efficiency Ratio over last 14 intraday bars (measures trend vs wild fluctuation)
    lookback = min(14, len(close) - 1)
    net_move = abs(float(close.iloc[-1]) - float(close.iloc[-1 - lookback]))
    total_path = float(close.diff().abs().iloc[-lookback:].sum())
    eff_ratio = round((net_move / total_path) if total_path > 0 else 0.0, 3)

    is_choppy = eff_ratio < 0.22
    if is_choppy:
        trend = "CHOPPY"
        summary = f"High intraday fluctuation / chop (Efficiency {eff_ratio:.2f} < 0.22) — avoid whipsaw."
    elif ema9 > ema21 and last_px >= vwap:
        trend = "BULLISH"
        summary = f"Intraday graph bullish: Price > VWAP (₹{vwap:,.1f}), EMA9 > EMA21, Efficiency {eff_ratio:.2f}."
    elif ema9 < ema21 and last_px <= vwap:
        trend = "BEARISH"
        summary = f"Intraday graph bearish: Price < VWAP (₹{vwap:,.1f}), EMA9 < EMA21, Efficiency {eff_ratio:.2f}."
    else:
        trend = "CHOPPY"
        is_choppy = True
        summary = f"Mixed intraday signals (EMA9 vs VWAP conflict, Efficiency {eff_ratio:.2f}) — wait."

    return IntradayChartAnalysis(
        trend=trend,
        ema9=round(ema9, 2),
        ema21=round(ema21, 2),
        vwap=round(vwap, 2),
        efficiency_ratio=eff_ratio,
        is_choppy=is_choppy,
        summary=summary,
    )


def build_option_chain(
    index_symbol: str,
    spot_price: float,
    iv_annual: float,
    days_to_expiry: int = 3,
    num_strikes_each_side: int = 5,
) -> pd.DataFrame:
    """Generate a near-expiry Black-Scholes Option Chain around ATM for Nifty / BankNifty."""
    spec = FNO_SPECS.get(index_symbol, {"name": index_symbol, "strike_step": 50})
    step = spec["strike_step"]
    atm_strike = round(spot_price / step) * step
    t_years = days_to_expiry / 365.0

    rows = []
    for k in range(-num_strikes_each_side, num_strikes_each_side + 1):
        strike = atm_strike + k * step
        smile_iv = iv_annual * (1.0 + 0.04 * abs(k))
        ce = black_scholes_greeks(spot_price, strike, t_years, RISK_FREE_RATE, smile_iv, "CE")
        pe = black_scholes_greeks(spot_price, strike, t_years, RISK_FREE_RATE, smile_iv, "PE")
        rows.append(
            {
                "CE Delta": ce.delta,
                "CE Theta": ce.theta_per_day,
                "CE LTP (₹)": ce.price,
                "Strike": strike,
                "PE LTP (₹)": pe.price,
                "PE Theta": pe.theta_per_day,
                "PE Delta": pe.delta,
                "IV (%)": round(smile_iv * 100.0, 1),
            }
        )
    return pd.DataFrame(rows)


def generate_fno_signal(
    index_symbol: str,
    daily_df: pd.DataFrame,
    intraday_df: Optional[pd.DataFrame] = None,
    use_ml: bool = True,
) -> FnOSignal:
    """Generate a near-expiry F&O Options signal only after Daily + Intraday graph confirmation."""
    spec = FNO_SPECS.get(index_symbol, {"name": index_symbol, "lot_size": 50, "strike_step": 50, "expiry_weekday": 3})
    name = spec["name"]
    lot_size = spec["lot_size"]
    step = spec["strike_step"]

    exp_date, dte, exp_tag = get_nearest_expiry(expiry_weekday=spec.get("expiry_weekday", 3))

    base_sig = generate_signal(
        symbol=index_symbol,
        df=daily_df,
        fundamental_score=65.0,
        use_ml=use_ml,
    )
    spot = float(intraday_df["Close"].iloc[-1]) if (intraday_df is not None and not intraday_df.empty) else base_sig.price
    iv = estimate_index_iv(daily_df)
    atm_strike = float(round(spot / step) * step)
    t_years = dte / 365.0

    intra = analyze_intraday_chart(intraday_df) if intraday_df is not None else None
    intra_trend = intra.trend if intra else "UNAVAILABLE"
    eff_ratio = intra.efficiency_ratio if intra else 0.5

    rationale = list(base_sig.rationale)
    if intra:
        rationale.append(intra.summary)

    # Multi-timeframe alignment: Daily + Intraday must agree & not be choppy
    aligned_bull = base_sig.action == "BUY" and (intra is None or intra.trend == "BULLISH")
    aligned_bear = base_sig.action == "SELL" and (intra is None or intra.trend == "BEARISH")

    if aligned_bull:
        direction = "BULLISH"
        inst_type = "CE"
        # Use 1-step ITM when DTE <= 2 to protect against rapid Theta decay
        chosen_strike = atm_strike - step if dte <= 2 else atm_strike
        greeks = black_scholes_greeks(spot, chosen_strike, t_years, RISK_FREE_RATE, iv, "CE")
        contract = f"{name}-{exp_tag}-{int(chosen_strike)}CE"
        entry_prem = greeks.price
        sl_prem = round(entry_prem * 0.72, 2)  # 28% tight option SL
        tp_prem = round(entry_prem * 1.65, 2)
        rationale.append(
            f"Near-Expiry Optimal Trade: {contract} (DTE {dte}d, Lot {lot_size}, Delta {greeks.delta}, Theta {greeks.theta_per_day}/day)"
        )
    elif aligned_bear:
        direction = "BEARISH"
        inst_type = "PE"
        chosen_strike = atm_strike + step if dte <= 2 else atm_strike
        greeks = black_scholes_greeks(spot, chosen_strike, t_years, RISK_FREE_RATE, iv, "PE")
        contract = f"{name}-{exp_tag}-{int(chosen_strike)}PE"
        entry_prem = greeks.price
        sl_prem = round(entry_prem * 0.72, 2)
        tp_prem = round(entry_prem * 1.65, 2)
        rationale.append(
            f"Near-Expiry Optimal Trade: {contract} (DTE {dte}d, Lot {lot_size}, Delta {greeks.delta}, Theta {greeks.theta_per_day}/day)"
        )
    else:
        direction = "NEUTRAL"
        inst_type = "NONE"
        chosen_strike = atm_strike
        contract = f"{name}-{exp_tag}-WAIT"
        entry_prem = 0.0
        sl_prem = 0.0
        tp_prem = 0.0
        rationale.append(
            "F&O Optimal Action: STAY FLAT — waiting for Daily & Intraday charts to align without chop."
        )

    return FnOSignal(
        index_symbol=index_symbol,
        index_name=name,
        spot_price=round(spot, 2),
        iv_annual=iv,
        expiry_date=exp_date.isoformat(),
        expiry_tag=exp_tag,
        days_to_expiry=dte,
        lot_size=lot_size,
        regime=base_sig.regime,
        intraday_trend=intra_trend,
        efficiency_ratio=eff_ratio,
        direction=direction,
        instrument_type=inst_type,
        contract_symbol=contract,
        strike=chosen_strike,
        entry_premium=entry_prem,
        stop_loss_premium=sl_prem,
        take_profit_premium=tp_prem,
        confidence=base_sig.confidence,
        ml_up_prob=base_sig.ml_up_prob,
        rationale=rationale,
    )


def compute_payoff_curve(
    spot_price: float,
    strike: float,
    premium: float,
    lot_size: int,
    option_type: str,
    lots: int = 1,
) -> pd.DataFrame:
    """Compute expiry payoff curve across +/- 6% spot range."""
    low = spot_price * 0.94
    high = spot_price * 1.06
    spots = np.linspace(low, high, 60)
    qty = lot_size * lots

    if option_type == "CE":
        intrinsic = np.maximum(spots - strike, 0.0)
    else:
        intrinsic = np.maximum(strike - spots, 0.0)

    pnl = (intrinsic - premium) * qty
    return pd.DataFrame({"Spot at Expiry": np.round(spots, 1), "Payoff (INR)": np.round(pnl, 2)})
