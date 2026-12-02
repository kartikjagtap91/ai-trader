"""Historical backtesting engine with realistic Indian brokerage, STT, and slippage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from config import CostConfig, RiskConfig
from core.strategy import add_indicators, generate_signal


@dataclass
class BacktestResult:
    symbol: str
    initial_capital: float
    final_capital: float
    total_return_pct: float
    cagr_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    profit_factor: float
    total_trades: int
    total_costs_inr: float
    equity_curve: pd.DataFrame
    trades_df: pd.DataFrame


def calculate_indian_txn_cost(
    turnover: float,
    side: str,
    cost_cfg: CostConfig,
    is_delivery: bool = True,
) -> float:
    """Compute realistic Zerodha-like brokerage + STT + exchange + SEBI + GST."""
    brokerage = min(turnover * cost_cfg.brokerage_pct, cost_cfg.brokerage_cap_inr)
    if is_delivery:
        stt = turnover * cost_cfg.stt_delivery_pct
    else:
        stt = turnover * cost_cfg.stt_intraday_sell_pct if side == "SELL" else 0.0
    exch = turnover * cost_cfg.exchange_txn_pct
    sebi = turnover * cost_cfg.sebi_charges_pct
    gst = (brokerage + exch) * cost_cfg.gst_pct
    return round(brokerage + stt + exch + sebi + gst, 2)


def run_backtest(
    symbol: str,
    df: pd.DataFrame,
    risk_cfg: RiskConfig = RiskConfig(),
    cost_cfg: CostConfig = CostConfig(),
    fundamental_score: float = 65.0,
    use_ml_in_backtest: bool = False,
) -> BacktestResult:
    """Run bar-by-bar backtest with hard stop-loss, trailing SL, take-profit, and costs."""
    data = add_indicators(df).dropna().copy()
    if len(data) < 60:
        raise ValueError(f"Insufficient historical bars for {symbol} ({len(data)} rows).")

    cash = risk_cfg.initial_capital
    shares = 0
    entry_price = 0.0
    entry_date = None
    entry_atr = 0.0
    stop_loss = 0.0
    take_profit = 0.0
    highest_since_entry = 0.0
    cooldown_bars = 0
    total_costs = 0.0

    equity_rows: List[dict] = []
    trades: List[dict] = []

    # Step through bars; compute signals strictly from history up to index i
    for i in range(50, len(data)):
        bar = data.iloc[i]
        date = data.index[i]
        open_px = float(bar["Open"])
        high_px = float(bar["High"])
        low_px = float(bar["Low"])
        close_px = float(bar["Close"])
        bar_atr = float(bar["ATR_14"]) if not pd.isna(bar["ATR_14"]) else close_px * 0.02

        if cooldown_bars > 0:
            cooldown_bars -= 1

        # 1. Manage open position (Breakeven Lock + Chandelier Trailing SL + TP)
        if shares > 0:
            highest_since_entry = max(highest_since_entry, high_px)

            # Lock breakeven once trade moves +1.6 * entry_atr in profit
            breakeven_sl = entry_price * 1.003 if highest_since_entry >= entry_price + 1.6 * entry_atr else 0.0
            # Chandelier trailing stop: only activates meaningfully once up > 3%
            chandelier_dist = max(2.6 * bar_atr, highest_since_entry * risk_cfg.trailing_stop_pct)
            trailing_sl = highest_since_entry - chandelier_dist
            effective_sl = max(stop_loss, breakeven_sl, trailing_sl)

            exit_price = None
            exit_reason = None

            if low_px <= effective_sl:
                exit_price = min(open_px, effective_sl) * (1.0 - cost_cfg.slippage_pct)
                exit_reason = "Breakeven/Trailing Stop" if breakeven_sl > stop_loss else "Stop-Loss"
                cooldown_bars = 5
            elif high_px >= take_profit:
                exit_price = take_profit * (1.0 - cost_cfg.slippage_pct)
                exit_reason = "Take-Profit Target"

            if exit_price is not None:
                gross_val = shares * exit_price
                txn_cost = calculate_indian_txn_cost(gross_val, "SELL", cost_cfg)
                total_costs += txn_cost
                cash += gross_val - txn_cost

                pnl = (exit_price - entry_price) * shares - txn_cost
                ret_pct = ((exit_price / entry_price) - 1.0) * 100.0
                trades.append(
                    {
                        "Entry Date": entry_date,
                        "Exit Date": date,
                        "Symbol": symbol,
                        "Qty": shares,
                        "Entry Price": round(entry_price, 2),
                        "Exit Price": round(exit_price, 2),
                        "PnL (INR)": round(pnl, 2),
                        "Return (%)": round(ret_pct, 2),
                        "Exit Reason": exit_reason,
                    }
                )
                shares = 0

        # 2. Evaluate new signal at close if flat or check exit signal
        hist_slice = data.iloc[: i + 1]
        sig = generate_signal(
            symbol=symbol,
            df=hist_slice,
            fundamental_score=fundamental_score,
            stop_loss_pct=risk_cfg.default_stop_loss_pct,
            take_profit_pct=risk_cfg.take_profit_pct,
            use_ml=use_ml_in_backtest and (i % 10 == 0),
        )

        if shares == 0 and cooldown_bars == 0 and sig.action == "BUY":
            # Position sizing: risk-based + max position cap
            exec_px = close_px * (1.0 + cost_cfg.slippage_pct)
            risk_per_share = max(exec_px - sig.suggested_stop_loss, exec_px * 0.01)
            max_risk_inr = cash * risk_cfg.max_risk_per_trade_pct
            qty_by_risk = int(max_risk_inr / risk_per_share)
            qty_by_cap = int((cash * risk_cfg.max_position_pct) / exec_px)
            qty = min(qty_by_risk, qty_by_cap)

            if qty > 0:
                gross_buy = qty * exec_px
                txn_cost = calculate_indian_txn_cost(gross_buy, "BUY", cost_cfg)
                if gross_buy + txn_cost <= cash:
                    cash -= gross_buy + txn_cost
                    total_costs += txn_cost
                    shares = qty
                    entry_price = exec_px
                    entry_date = date
                    entry_atr = bar_atr
                    stop_loss = sig.suggested_stop_loss
                    take_profit = sig.suggested_take_profit
                    highest_since_entry = exec_px

        elif shares > 0 and sig.action == "SELL":
            exit_price = close_px * (1.0 - cost_cfg.slippage_pct)
            gross_val = shares * exit_price
            txn_cost = calculate_indian_txn_cost(gross_val, "SELL", cost_cfg)
            total_costs += txn_cost
            cash += gross_val - txn_cost

            pnl = (exit_price - entry_price) * shares - txn_cost
            ret_pct = ((exit_price / entry_price) - 1.0) * 100.0
            trades.append(
                {
                    "Entry Date": entry_date,
                    "Exit Date": date,
                    "Symbol": symbol,
                    "Qty": shares,
                    "Entry Price": round(entry_price, 2),
                    "Exit Price": round(exit_price, 2),
                    "PnL (INR)": round(pnl, 2),
                    "Return (%)": round(ret_pct, 2),
                    "Exit Reason": "AI Signal Exit",
                }
            )
            shares = 0

        total_equity = cash + shares * close_px
        equity_rows.append({"Date": date, "Equity": round(total_equity, 2), "Close": close_px})

    eq_df = pd.DataFrame(equity_rows).set_index("Date")
    eq_df["Peak"] = eq_df["Equity"].cummax()
    eq_df["Drawdown (%)"] = ((eq_df["Equity"] / eq_df["Peak"]) - 1.0) * 100.0

    daily_ret = eq_df["Equity"].pct_change().dropna()
    sharpe = (
        float((daily_ret.mean() / daily_ret.std()) * np.sqrt(252))
        if len(daily_ret) > 2 and daily_ret.std() > 0
        else 0.0
    )

    final_cap = float(eq_df["Equity"].iloc[-1])
    total_ret_pct = ((final_cap / risk_cfg.initial_capital) - 1.0) * 100.0
    years = max(len(eq_df) / 252.0, 1.0 / 252.0)
    cagr_pct = (((final_cap / risk_cfg.initial_capital) ** (1.0 / years)) - 1.0) * 100.0
    max_dd_pct = float(eq_df["Drawdown (%)"].min())

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        wins = trades_df[trades_df["PnL (INR)"] > 0]
        losses = trades_df[trades_df["PnL (INR)"] <= 0]
        win_rate = (len(wins) / len(trades_df)) * 100.0
        gross_profit = float(wins["PnL (INR)"].sum()) if not wins.empty else 0.0
        gross_loss = abs(float(losses["PnL (INR)"].sum())) if not losses.empty else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.9 if gross_profit > 0 else 0.0)
    else:
        win_rate = 0.0
        profit_factor = 0.0

    return BacktestResult(
        symbol=symbol,
        initial_capital=risk_cfg.initial_capital,
        final_capital=round(final_cap, 2),
        total_return_pct=round(total_ret_pct, 2),
        cagr_pct=round(cagr_pct, 2),
        sharpe_ratio=round(sharpe, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        win_rate_pct=round(win_rate, 1),
        profit_factor=round(profit_factor, 2),
        total_trades=len(trades_df),
        total_costs_inr=round(total_costs, 2),
        equity_curve=eq_df,
        trades_df=trades_df,
    )
