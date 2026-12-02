# AI Trader 2.0 — Phase 1 Audit (`PHASE1_AUDIT.md`)

**Date:** 2026-12-02  
**Scope:** Complete inspection of the existing AI Trader repository prior to Phase 1 foundation upgrades.

---

## 1. Existing Architecture & File Inventory

```text
ai-trader/
├── app.py                   # Streamlit 5-tab dashboard & live auto-monitor UI
├── config.py                # RiskConfig, CostConfig, DEFAULT_UNIVERSE, FNO_SPECS, DEFAULT_RESERVE_ALLOCATION
├── requirements.txt         # pandas, numpy, yfinance, streamlit, plotly, scikit-learn, pytest
├── README.md                # Project overview & quick start
├── core/
│   ├── __init__.py
│   ├── data_loader.py       # Single-provider yfinance OHLCV loader + CSV cache + synthetic fallback
│   ├── fundamentals.py      # yfinance balance sheet / income / cash-flow fetcher & 0–100 health scorer
│   ├── strategy.py          # Technical indicators + Walk-Forward RF Classifier & Regressor + TradeSignal
│   ├── backtester.py        # Bar-by-bar equity simulator with Indian transaction costs & ATR/Chandelier stops
│   ├── risk_manager.py      # Deterministic position sizing, lot-multiple rounding, daily DD kill-switch
│   ├── paper_broker.py      # SQLite-backed paper trading ledger with per-sleeve isolated capital reserves
│   ├── fno_engine.py        # Near-expiry Nifty/BankNifty/Sensex/FinNifty Black-Scholes Greeks & 15m chop filter
│   ├── universe.py          # NSE official EQUITY_L.csv / custom CSV loader + Stage-1 yf.download screener
│   └── zerodha_adapter.py   # Kite Connect configuration & SL order payload bridge
└── tests/
    └── test_core.py         # 8 unit/integration tests
```

---

## 2. Existing Functionality

- **Paper Trading & Capital Reserves (`core/paper_broker.py`, `core/risk_manager.py`):**
  - SQLite persistence (`data/paper_trader.db`) tracking `account`, `reserves`, `positions`, `trades`, and `equity_snapshots`.
  - Five isolated capital sleeves (`EQUITY_ALL`, `FNO_NIFTY`, `FNO_BANKNIFTY`, `FNO_SENSEX`, `FNO_FINNIFTY`).
  - Deterministic position sizing (`max_risk_per_trade_pct`, `max_position_pct`, `max_open_positions`, `lot_size` rounding, `daily_max_drawdown_pct` kill-switch).
- **Near-Expiry F&O Engine (`core/fno_engine.py`):**
  - Automatic nearest-expiry calculation, Black-Scholes Greeks (`Delta`, `Gamma`, `Theta`, `Vega`), Option Chain, Expiry Payoff, and `15m` intraday Efficiency Ratio chop filter.
- **All-Market Screener & Share Search (`core/universe.py`, `app.py`):**
  - Loads NSE `EQUITY_L.csv` (~2,000+ symbols) or custom 7,800-stock CSV; runs Stage-1 batch ranking and Stage-2 deep scoring.
  - Supports searching any share for an instant composite AI Rating (`0–100`) and 1-click paper buy.
- **Streamlit Dashboard (`app.py`):**
  - 5 tabs: Investor Performance & Reserves, F&O, All-Market Screener & Charts, Balance Sheet Analyzer, Historical Backtester, plus `@st.fragment(run_every=...)` live monitor.

---

## 3. Data Sources Currently Used

1. **Market OHLCV (`1d` & `15m`):** Yahoo Finance via `yfinance` (`yf.Ticker.history` in `core/data_loader.py` and `yf.download` in `core/universe.py`), cached as flat CSVs in `data/cache/`. Offline fallback uses `generate_synthetic_ohlcv()`.
2. **Equity Master:** `https://archives.nseindia.com/content/equities/EQUITY_L.csv` cached in `data/nse_equity_master.csv`, or user-uploaded CSV, or `DEFAULT_UNIVERSE`.
3. **Fundamentals:** Yahoo Finance (`yf.Ticker.info`, `.balance_sheet`, `.financials`) in `core/fundamentals.py`.
4. **F&O Option Chain:** Simulated via Black-Scholes from `yfinance` index spot + 20-day realized volatility.

---

## 4. How Predictions Are Generated

1. `core/strategy.py` (`add_indicators`) computes `EMA_20`, `EMA_50`, `EMA_200`, `RSI_14`, `MACD`, `MACD_Signal`, `BB_Upper`, `BB_Lower`, `ATR_14`, `Vol_Ratio`, `Ret_5d`, `Ret_20d`, `Volatility_20d`.
2. `_compute_ml_predictions` trains two walk-forward scikit-learn models strictly on completed past windows (last 400 bars, excluding the forward horizon):
   - `RandomForestClassifier` (5-day up probability)
   - `RandomForestRegressor` (20-day forward peak upside %)
3. `generate_signal` combines structural trend (`UPTREND`/`DOWNTREND`/`SIDEWAYS`), momentum, volume, `fundamental_score`, and ML predictions into `TradeSignal` (`BUY` / `SELL` / `HOLD`, `confidence`, `predicted_upside_pct`, `suggested_stop_loss`, `suggested_take_profit`).

---

## 5. How Backtesting Works

- `core/backtester.py` (`run_backtest`) steps bar-by-bar from index `50` to `len(data) - 1`.
- Manages open positions using `High`/`Low` against initial stop-loss, breakeven lock (`+1.6 * entry_atr`), Chandelier trailing stop, and take-profit target, with Zerodha-like Indian transaction costs (`calculate_indian_txn_cost`) and slippage.

---

## 6. Existing Problems, Bugs & Architectural Gaps

1. **Backtesting Same-Bar Close Look-Ahead Bias (`core/backtester.py`):**
   - At bar `i`, `generate_signal` uses bar `i`'s `Close` and indicators, and then immediately opens or closes a trade at bar `i`'s `Close` (`exec_px = close_px * (1 + slippage)`). In live trading, bar `i`'s closing price is not known until the session ends; orders generated at bar `i` close must execute at bar `i + 1`'s `Open` (next-session execution).
2. **Historical Fundamental Data Leakage (`app.py`, `core/backtester.py`, `core/fundamentals.py`):**
   - `app.py` (`tab_bt`) calls `analyze_fundamentals(bt_sym)` (which fetches **today's** `info`, ROE, D/E, P/E, cash flows) and passes that current `health_score` into a 1y/2y/5y historical backtest. Today's financials cannot be used for past trading decisions. Historical backtests must either use point-in-time dated fundamentals or explicitly mark historical fundamentals as unavailable (`None` / neutral without leaking today's score).
3. **Single-Provider Coupling & Non-Standard Schema (`core/data_loader.py`):**
   - Only `yfinance` is implemented; `zerodha_adapter.py` is not wired into a unified data manager; no `nse_provider.py` adapter exists.
   - Returned DataFrames use `Open, High, Low, Close, Volume` with a `Date` index instead of the standardized schema (`timestamp, open, high, low, close, volume, symbol, source`).
4. **No Data Validation Layer:**
   - Missing candles, duplicate timestamps, invalid OHLC relationships (`high < low`, `close > high`, etc.), negative prices/volumes, non-chronological ordering, extreme spikes, stale data, and timezone mismatches are not systematically validated or reported.
5. **Fragile CSV Caching (`core/data_loader.py`):**
   - Uses flat CSVs without metadata tracking, incremental updates, corruption recovery, or explicit separation of daily vs. intraday stores. (`pyarrow 26.0.0` is already installed in the environment, enabling Parquet storage with zero new package installs.)
6. **Direct `yf.download` Bypass (`core/universe.py`):**
   - `screen_all_sectors` calls `yf.download` directly instead of routing through a central `MarketDataManager`.

---

## 7. Files to Create / Modify vs. Untouched

### New Files (`core/data/`)
- `core/data/__init__.py`
- `core/data/market_data_manager.py`
- `core/data/yfinance_provider.py`
- `core/data/zerodha_provider.py`
- `core/data/nse_provider.py`
- `core/data/data_validator.py`
- `core/data/data_cache.py`

### Files to Modify Incrementally
- `core/data_loader.py` — route through `MarketDataManager` while preserving `load_ohlcv`, `get_latest_price`, `generate_synthetic_ohlcv`, and `MarketDataResult` backward compatibility.
- `core/backtester.py` — implement next-session (`T+1` Open) execution for `BUY`/`SELL` signals, handle missing sessions cleanly, and remove historical fundamental leakage (support optional point-in-time `fundamental_score: Optional[float] = None`, defaulting to unavailable/neutral in historical mode).
- `core/fundamentals.py` — add `is_point_in_time` / `as_of_date` awareness and explicit `get_historical_fundamental_score(...)` returning `None` (unavailable) unless point-in-time dated data is provided.
- `app.py` — pass `fundamental_score=None` (point-in-time unavailable) in Historical Backtester (`tab_bt`) with a clear note; display data validation / source info cleanly without breaking any existing tab.
- `tests/test_core.py` (and/or `tests/test_phase1_data_and_backtest.py`) — add comprehensive Phase 1 tests.
- `README.md` & `PHASE1_REPORT.md` — document Phase 1 architecture and instructions.

### Files to Keep Untouched (or Strictly Backward-Compatible)
- `core/risk_manager.py` — keep intact.
- `core/paper_broker.py` — keep intact.
- `core/zerodha_adapter.py` — keep intact (used/wrapped safely by `zerodha_provider.py`).
- `core/fno_engine.py` — keep intact.
- `core/strategy.py` — keep intact (or handle `fundamental_score: Optional[float] = None` cleanly so `None` is treated as neutral/unavailable without penalty or bonus!).
- `config.py` — keep existing defaults intact (only add cache directory path constant if needed).
