"""Central configuration for the AI Paper-Trading & Analytics Platform."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from core.provenance import canonical_json

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "paper_trader.db"


@dataclass
class RiskConfig:
    initial_capital: float = 1_000_000.0  # INR 10 Lakhs default paper capital
    max_risk_per_trade_pct: float = 0.02  # 2.0% max capital at risk per trade
    max_position_pct: float = 0.25  # 25% max sleeve capital in a single symbol
    max_open_positions: int = 8
    default_stop_loss_pct: float = 0.05  # 5% ATR-bounded hard stop loss
    trailing_stop_pct: float = 0.055  # 5.5% Chandelier trailing stop
    take_profit_pct: float = 0.14  # 14% target (~2.8:1 R:R)
    daily_max_drawdown_pct: float = 0.03  # 3% daily kill-switch


@dataclass
class CostConfig:
    """Realistic Indian Equity / F&O transaction cost model (Zerodha-like)."""
    brokerage_pct: float = 0.0003  # 0.03% or Rs 20 capped per order
    brokerage_cap_inr: float = 20.0
    stt_delivery_pct: float = 0.001  # 0.1% on delivery buy/sell
    stt_intraday_sell_pct: float = 0.00025  # 0.025% on intraday sell
    exchange_txn_pct: float = 0.0000325
    sebi_charges_pct: float = 0.000001
    gst_pct: float = 0.18  # 18% GST on brokerage + txn charges
    slippage_pct: float = 0.0005  # 5 bps simulated slippage
    stamp_duty_buy_pct: float = 0.0
    dp_sell_charge_inr: float = 0.0
    bid_ask_spread_pct: float = 0.0

    def __post_init__(self) -> None:
        self.to_canonical_dict()

    def to_canonical_dict(self) -> Dict[str, float]:
        """Return a finite, deterministically ordered dictionary of all CostConfig fields."""
        fields_order = (
            "bid_ask_spread_pct",
            "brokerage_cap_inr",
            "brokerage_pct",
            "dp_sell_charge_inr",
            "exchange_txn_pct",
            "gst_pct",
            "sebi_charges_pct",
            "slippage_pct",
            "stamp_duty_buy_pct",
            "stt_delivery_pct",
            "stt_intraday_sell_pct",
        )
        out: Dict[str, float] = {}
        for name in fields_order:
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"CostConfig.{name} must be finite, got {val!r}")
            out[name] = 0.0 if val == 0.0 else val
        return out

    def to_canonical_json(self) -> str:
        """Return deterministic canonical JSON representation of CostConfig."""
        return canonical_json(self.to_canonical_dict())


# Comprehensive multi-sector Indian equity baseline (used alongside full NSE/BSE master loader)
DEFAULT_UNIVERSE: Dict[str, List[str]] = {
    "Indices (F&O)": ["^NSEI", "^NSEBANK", "^BSESN", "NIFTY_FIN_SERVICE.NS"],
    "Banking & Finance": ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "AXISBANK.NS", "KOTAKBANK.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "JIOFIN.NS"],
    "IT": ["TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS", "LTIM.NS", "PERSISTENT.NS"],
    "Energy & Oil": ["RELIANCE.NS", "ONGC.NS", "NTPC.NS", "POWERGRID.NS", "BPCL.NS", "TATAPOWER.NS"],
    "Auto & EV": ["TATAMOTORS.NS", "M&M.NS", "MARUTI.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS", "HEROMOTOCO.NS"],
    "Pharma & Healthcare": ["SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "DIVISLAB.NS", "APOLLOHOSP.NS"],
    "FMCG": ["ITC.NS", "HINDUNILVR.NS", "NESTLEIND.NS", "BRITANNIA.NS", "TATACONSUM.NS"],
    "Metals & Mining": ["TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "COALINDIA.NS", "VEDL.NS"],
    "Capital Goods & Infra": ["LT.NS", "ADANIPORTS.NS", "ADANIENT.NS", "SIEMENS.NS", "HAL.NS", "BEL.NS"],
    "Telecom & Tech": ["BHARTIARTL.NS", "INDUSTOWER.NS", "NAUKRI.NS", "ZOMATO.NS"],
    "Realty & Cement": ["DLF.NS", "ULTRACEMCO.NS", "GRASIM.NS", "AMBUJACEM.NS"],
    "Chemicals & Retail": ["PIDILITIND.NS", "ASIANPAINT.NS", "TITAN.NS", "TRENT.NS", "DMART.NS"],
}

# Index F&O specifications (lot size, strike step, expiry weekday, dedicated money reserve sleeve)
FNO_SPECS: Dict[str, dict] = {
    "^NSEI": {
        "name": "NIFTY",
        "lot_size": 75,
        "strike_step": 50,
        "expiry_weekday": 3,  # Thursday
        "sleeve": "FNO_NIFTY",
    },
    "^NSEBANK": {
        "name": "BANKNIFTY",
        "lot_size": 30,
        "strike_step": 100,
        "expiry_weekday": 3,  # Thursday
        "sleeve": "FNO_BANKNIFTY",
    },
    "^BSESN": {
        "name": "SENSEX",
        "lot_size": 20,
        "strike_step": 100,
        "expiry_weekday": 1,  # Tuesday (BSE weekly expiry)
        "sleeve": "FNO_SENSEX",
    },
    "NIFTY_FIN_SERVICE.NS": {
        "name": "FINNIFTY",
        "lot_size": 65,
        "strike_step": 50,
        "expiry_weekday": 1,  # Tuesday
        "sleeve": "FNO_FINNIFTY",
    },
}

# Dedicated separate money reserve allocation per trading sleeve (must sum to 1.0)
DEFAULT_RESERVE_ALLOCATION: Dict[str, float] = {
    "EQUITY_ALL": 0.40,
    "FNO_NIFTY": 0.20,
    "FNO_BANKNIFTY": 0.20,
    "FNO_SENSEX": 0.10,
    "FNO_FINNIFTY": 0.10,
}

RISK_FREE_RATE = 0.068  # ~6.8% India 91-day T-bill proxy for Black-Scholes
