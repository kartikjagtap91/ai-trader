# AI Paper Trader & Investor Analytics Platform

A modular Python platform for **paper trading, historical backtesting, balance-sheet analysis, and investor-ready performance analytics** on Indian Equities & Indices (NSE), with a clean adapter interface ready for **Zerodha Kite Connect**.

> **Disclaimer:** This software is a simulated paper-trading and research platform. Past backtest or paper-trading performance does not guarantee future returns. Live algorithmic trading in India must comply with SEBI and broker regulations.

## Features
- **Paper Trading Engine (`core/paper_broker.py`)**: Persistent SQLite ledger tracking cash, open positions, trailing stop-losses, take-profit targets, Indian transaction costs (STT, brokerage, GST, slippage), and AI trade rationale logs.
- **Deterministic Risk Manager (`core/risk_manager.py`)**: Enforces risk-based position sizing, max open positions, hard stop-losses, and a daily drawdown kill-switch outside the AI.
- **Multi-Factor AI Strategy (`core/strategy.py`)**: Combines trend/momentum indicators (EMA 20/50/200, RSI, MACD, ATR, Volume), walk-forward RandomForest probability estimation (zero lookahead), and fundamental health filtering.
- **Balance Sheet & Fundamental Analyzer (`core/fundamentals.py`)**: Scores ROE, Debt-to-Equity, liquidity, net margins, and cash flows into an A–D health grade with strengths and red flags.
- **Multi-Source Data Layer (`core/data/`)**: Standardized `Asia/Kolkata` OHLCV schema (`timestamp, open, high, low, close, volume, symbol, source`) across Yahoo Finance, optional Zerodha Kite Connect, and permitted local NSE files (`NSE_DATA_DIR`), with 10-point OHLCV validation and separate daily/intraday Parquet caching (`pyarrow`).
- **Historical Backtester (`core/backtester.py`)**: Bar-by-bar simulator with **next-session (`T+1` Open) execution**, zero historical fundamental leakage, CAGR, Sharpe Ratio, Max Drawdown, Win Rate, Profit Factor, and Buy-and-Hold comparison.
- **Zerodha Kite Bridge (`core/zerodha_adapter.py`)**: Clean interface ready to connect `KITE_API_KEY` & `KITE_ACCESS_TOKEN` when moving from paper trading to live execution.

## Quick Start
```bash
cd "C:\Users\Kartik jagtap\.gemini\antigravity\scratch\ai-trader"
pip install -r requirements.txt
pytest
streamlit run app.py
```
