"""Streamlit Investor & AI Paper-Trading Analytics Dashboard (All-Market + Near-Expiry F&O + Live Monitor)."""

from __future__ import annotations

from datetime import datetime
import json
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import (
    CostConfig,
    DEFAULT_RESERVE_ALLOCATION,
    DEFAULT_UNIVERSE,
    FNO_SPECS,
    RISK_FREE_RATE,
    RiskConfig,
)
from core.backtester import run_backtest
from core.data_loader import get_latest_price, load_ohlcv
from core.fno_engine import (
    black_scholes_greeks,
    build_option_chain,
    compute_payoff_curve,
    estimate_index_iv,
    generate_fno_signal,
    get_nearest_expiry,
)
from core.fundamentals import analyze_fundamentals
from core.ml import HORIZONS, ModelStore, MultiStockPredictor, RankingConfig
from core.paper_broker import PaperBroker
from core.strategy import add_indicators, generate_signal
from core.universe import load_full_market_universe, screen_all_sectors
from core.zerodha_adapter import ZerodhaKiteAdapter

st.set_page_config(
    page_title="AI Paper Trader & Quant Analytics",
    page_icon="📈",
    layout="wide",
)

st.title("📈 AI Paper Trader & Investor Analytics Platform")
st.caption(
    "SIMULATED PAPER-TRADING & BACKTESTING ENVIRONMENT — Separate money reserves for All-Sector Equities "
    "and Near-Expiry F&O (NIFTY 50, BANKNIFTY, SENSEX, FINNIFTY). Not investment advice."
)

# ---------------------------------------------------------
# Sidebar Configuration: Capital, Reserves, Risk & All-Market Screener
# ---------------------------------------------------------
st.sidebar.header("⚙️ Capital & Risk Settings")
initial_cap = st.sidebar.number_input(
    "Total Paper Capital (₹)", min_value=100_000, max_value=50_000_000, value=1_000_000, step=100_000
)
max_risk_pct = st.sidebar.slider("Max Risk per Trade (%)", 0.5, 5.0, 1.5, 0.25) / 100.0
sl_pct = st.sidebar.slider("Default Hard Stop-Loss (%)", 1.0, 10.0, 5.0, 0.5) / 100.0
trail_pct = st.sidebar.slider("Trailing Stop-Loss (%)", 1.0, 10.0, 5.5, 0.5) / 100.0
tp_pct = st.sidebar.slider("Take-Profit Target (%)", 4.0, 25.0, 14.0, 0.5) / 100.0
daily_dd_pct = st.sidebar.slider("Daily Kill-Switch Drawdown (%)", 1.0, 10.0, 3.0, 0.5) / 100.0

with st.sidebar.expander("💰 Separate Money Reserves (%)", expanded=False):
    eq_pct = st.slider("All-Sector Equities (%)", 10, 80, int(DEFAULT_RESERVE_ALLOCATION["EQUITY_ALL"] * 100), 5)
    nifty_pct = st.slider("NIFTY 50 F&O (%)", 0, 50, int(DEFAULT_RESERVE_ALLOCATION["FNO_NIFTY"] * 100), 5)
    bnf_pct = st.slider("BANKNIFTY F&O (%)", 0, 50, int(DEFAULT_RESERVE_ALLOCATION["FNO_BANKNIFTY"] * 100), 5)
    sensex_pct = st.slider("SENSEX F&O (%)", 0, 50, int(DEFAULT_RESERVE_ALLOCATION["FNO_SENSEX"] * 100), 5)
    fin_pct = st.slider("FINNIFTY F&O (%)", 0, 50, int(DEFAULT_RESERVE_ALLOCATION["FNO_FINNIFTY"] * 100), 5)
    total_pct = max(1, eq_pct + nifty_pct + bnf_pct + sensex_pct + fin_pct)
    reserve_alloc = {
        "EQUITY_ALL": eq_pct / total_pct,
        "FNO_NIFTY": nifty_pct / total_pct,
        "FNO_BANKNIFTY": bnf_pct / total_pct,
        "FNO_SENSEX": sensex_pct / total_pct,
        "FNO_FINNIFTY": fin_pct / total_pct,
    }
    st.caption(f"Normalized to 100% (raw sum: {total_pct}%). Click Reset Paper Account to apply new split.")

risk_cfg = RiskConfig(
    initial_capital=float(initial_cap),
    max_risk_per_trade_pct=max_risk_pct,
    default_stop_loss_pct=sl_pct,
    trailing_stop_pct=trail_pct,
    take_profit_pct=tp_pct,
    daily_max_drawdown_pct=daily_dd_pct,
)

broker = PaperBroker(risk_cfg=risk_cfg, reserve_alloc=reserve_alloc)
kite_adapter = ZerodhaKiteAdapter()

st.sidebar.divider()
st.sidebar.header("🌐 All-Market Stock Screener")
use_full_market = st.sidebar.checkbox("Scan Full NSE/BSE Universe (All Sectors)", value=True)
scan_limit = st.sidebar.selectbox("Stage-1 Scan Depth (stocks)", [60, 200, 500, 1000, 2500], index=1)
uploaded_master = st.sidebar.file_uploader("Optional: Upload 7,800-Stock NSE+BSE CSV", type=["csv"])

universe_df, universe_src = load_full_market_universe(
    fetch_nse_official=use_full_market,
    custom_csv_bytes=uploaded_master.getvalue() if uploaded_master is not None else None,
)
st.sidebar.caption(f"Universe loaded: **{universe_src}**")

st.sidebar.divider()
st.sidebar.header("🔌 Zerodha Kite Bridge")
kite_status = kite_adapter.status_summary()
st.sidebar.info(f"Mode: **{kite_status['mode']}**\n\nKite API Configured: **{kite_status['ready_for_live']}**")

if st.sidebar.button("🔄 Reset Paper Account & Reserves", type="secondary"):
    broker.reset_account(float(initial_cap), reserve_alloc=reserve_alloc)
    st.sidebar.success("Paper account & separate reserves reset!")
    st.rerun()


def fetch_live_prices_for_positions() -> dict[str, float]:
    """Fetch fresh prices for all open Equity & Near-Expiry F&O positions."""
    open_pos_raw = broker.get_positions_df()
    prices: dict[str, float] = {}
    spot_cache = {}
    for sym in set(open_pos_raw["symbol"].tolist() if not open_pos_raw.empty else []):
        if "-" in sym and (sym.endswith("CE") or sym.endswith("PE")):
            parts = sym.split("-")
            prefix = parts[0]
            contract_part = parts[-1]
            opt_type = contract_part[-2:]
            strike_val = float(contract_part[:-2])
            idx_sym = next((k for k, v in FNO_SPECS.items() if v["name"] == prefix), None)
            if idx_sym:
                if idx_sym not in spot_cache:
                    spot_cache[idx_sym] = load_ohlcv(idx_sym, period="3mo", interval="1d", cache_ttl_hours=0).df
                idx_df = spot_cache[idx_sym]
                spot_px = float(idx_df["Close"].iloc[-1])
                iv_val = estimate_index_iv(idx_df)
                _, dte_now, _ = get_nearest_expiry(FNO_SPECS[idx_sym].get("expiry_weekday", 3))
                g = black_scholes_greeks(spot_px, strike_val, dte_now / 365.0, RISK_FREE_RATE, iv_val, opt_type)
                prices[sym] = g.price
                continue
        px, _ = get_latest_price(sym)
        prices[sym] = px
    return prices


def run_fno_and_equity_cycle(run_equity_screener: bool = True) -> list[str]:
    """Execute one full cycle: check SL/TP -> check F&O 15m graphs -> screen & trade best equities."""
    logs: list[str] = []
    live_prices = fetch_live_prices_for_positions()

    # 1. Check trailing stops & take-profit targets on all open positions
    stop_events = broker.check_stops_and_targets(live_prices)
    logs.extend(stop_events)

    # 2. Check all Near-Expiry F&O Indices (NIFTY, BANKNIFTY, SENSEX, FINNIFTY) using 15m + 1d graphs
    for idx_sym, spec in FNO_SPECS.items():
        md_1d = load_ohlcv(idx_sym, period="1y", interval="1d", cache_ttl_hours=1)
        md_15m = load_ohlcv(idx_sym, period="5d", interval="15m", cache_ttl_hours=0)
        fno_sig = generate_fno_signal(idx_sym, md_1d.df, intraday_df=md_15m.df, use_ml=True)

        if fno_sig.instrument_type in {"CE", "PE"}:
            live_prices[fno_sig.contract_symbol] = fno_sig.entry_premium
            ok, msg = broker.place_buy_order(
                symbol=fno_sig.contract_symbol,
                sector="Indices (F&O)",
                price=fno_sig.entry_premium,
                stop_loss=fno_sig.stop_loss_premium,
                take_profit=fno_sig.take_profit_premium,
                rationale=fno_sig.rationale,
                live_prices=live_prices,
                lot_size=fno_sig.lot_size,
                sleeve=spec["sleeve"],
            )
            logs.append(f"[{fno_sig.contract_symbol}] {msg}")
        else:
            logs.append(
                f"[{fno_sig.index_name} | {fno_sig.expiry_tag}] {fno_sig.intraday_trend} (Eff {fno_sig.efficiency_ratio:.2f}) — WAIT"
            )

    # 3. Stage-1 All-Sector Screener -> Stage-2 Deep AI + Balance Sheet Analysis
    if run_equity_screener:
        top_df = screen_all_sectors(universe_df, max_symbols_to_scan=scan_limit, top_n=35)
        if not top_df.empty:
            buy_candidates = []
            hold_count = 0
            for _, row in top_df.iterrows():
                sym = str(row["symbol"])
                sec = str(row["sector"])
                md = load_ohlcv(sym, period="1y", interval="1d")
                live_prices[sym] = float(md.df["Close"].iloc[-1])
                fund = analyze_fundamentals(sym)
                sig = generate_signal(
                    symbol=sym,
                    df=md.df,
                    fundamental_score=fund.health_score,
                    stop_loss_pct=risk_cfg.default_stop_loss_pct,
                    take_profit_pct=risk_cfg.take_profit_pct,
                    use_ml=True,
                )
                if sig.action == "BUY":
                    buy_candidates.append((sig.predicted_upside_pct * sig.confidence, sec, sig))
                elif sig.action == "SELL":
                    ok, msg = broker.place_sell_order(
                        symbol=sym,
                        price=sig.price,
                        reason="AI Signal Exit",
                        rationale=sig.rationale,
                        live_prices=live_prices,
                    )
                    if ok:
                        logs.append(f"[{sym}] {msg}")
                else:
                    hold_count += 1

            # Allocate equity reserve to highest predicted-upside & confidence stocks first
            buy_candidates.sort(key=lambda x: x[0], reverse=True)
            for _, sec, sig in buy_candidates:
                ok, msg = broker.place_buy_order(
                    symbol=sig.symbol,
                    sector=sec,
                    price=sig.price,
                    stop_loss=sig.suggested_stop_loss,
                    take_profit=sig.suggested_take_profit,
                    rationale=sig.rationale,
                    live_prices=live_prices,
                    sleeve="EQUITY_ALL",
                )
                logs.append(f"[{sig.symbol} | +{sig.predicted_upside_pct:.1f}% target] {msg}")

            logs.append(
                f"[Equity Screener Summary] Evaluated {len(top_df)} top-ranked stocks: "
                f"{len(buy_candidates)} BUY signals, {hold_count} HOLD (filtered by trend/RSI/confidence)."
            )

    return logs


live_prices = fetch_live_prices_for_positions()
summary = broker.get_account_summary(live_prices)

# Top KPI Bar
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Equity", f"₹{summary['total_equity']:,.2f}", f"{summary['total_return_pct']:+.2f}%")
k2.metric("Total P&L", f"₹{summary['total_pnl']:,.2f}")
k3.metric("Total Free Cash", f"₹{summary['cash']:,.2f}")
k4.metric("Open Positions", f"{summary['open_positions']} / {risk_cfg.max_open_positions}")
k5.metric(
    "Kill-Switch",
    "TRIGGERED" if summary["kill_switch_active"] else "ARMED (OK)",
    f"Daily DD: {summary['daily_drawdown_pct']:.2f}%",
)

tab_perf, tab_fno, tab_scan, tab_ml, tab_fund, tab_bt = st.tabs(
    [
        "💼 Investor Performance & Reserves",
        "⚡ F&O (Nifty / BankNifty / Sensex / FinNifty)",
        "🤖 All-Market Screener & Charts",
        "🧠 ML Predictions & Ranking",
        "📊 Balance Sheet Analyzer",
        "⏪ Historical Backtester",
    ]
)

# ---------------------------------------------------------
# TAB 1: Investor Performance, Separate Reserves & Continuous Auto-Monitor
# ---------------------------------------------------------
with tab_perf:
    st.subheader("💰 Separate Money Reserves by Trading Sleeve")
    res_df = broker.get_reserves_df(live_prices)
    st.dataframe(res_df, use_container_width=True)

    st.divider()
    col_m1, col_m2, col_m3 = st.columns([2, 1, 1])
    with col_m1:
        auto_monitor = st.toggle("🔴 Live Auto-Monitor (Continuous Price & Graph Check)", value=False)
    with col_m2:
        refresh_secs = st.selectbox("Check Interval", [15, 30, 60], index=1, format_func=lambda s: f"Every {s}s")
    with col_m3:
        if st.button("🚀 Run Full All-Market + F&O Scan Now", type="primary"):
            with st.spinner(f"Scanning up to {scan_limit} stocks across all sectors + 4 F&O indices..."):
                scan_logs = run_fno_and_equity_cycle(run_equity_screener=True)
            st.session_state["last_scan_logs"] = scan_logs
            st.session_state["last_scan_time"] = datetime.now().strftime("%H:%M:%S")
            st.rerun()

    if auto_monitor:
        @st.fragment(run_every=refresh_secs)
        def live_monitor_loop() -> None:
            cycle_logs = run_fno_and_equity_cycle(run_equity_screener=False)
            now_str = datetime.now().strftime("%H:%M:%S")
            st.success(f"🟢 Live Monitor Active — Last price & 15m graph check at **{now_str}** (next in {refresh_secs}s)")
            for line in cycle_logs:
                st.write(f"- {line}")

        live_monitor_loop()
    elif "last_scan_logs" in st.session_state:
        st.caption(f"Last full scan at {st.session_state.get('last_scan_time', '')}:")
        for line in st.session_state["last_scan_logs"]:
            st.write(f"- {line}")

    eq_df = broker.get_equity_df()
    if not eq_df.empty:
        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Scatter(
                x=eq_df["timestamp"],
                y=eq_df["total_equity"],
                mode="lines+markers",
                name="Paper Equity (₹)",
                line=dict(color="#00C896", width=2.5),
            )
        )
        fig_eq.update_layout(
            title="Total Paper Portfolio Equity Curve",
            xaxis_title="Time",
            yaxis_title="Equity (₹)",
            height=320,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_eq, use_container_width=True)

    c_left, c_right = st.columns([3, 2])
    pos_df = broker.get_positions_df(live_prices)
    with c_left:
        st.subheader("Open Paper Positions")
        if pos_df.empty:
            st.info("No open paper positions. Click 'Run Full All-Market + F&O Scan Now' or enable Live Auto-Monitor.")
        else:
            st.dataframe(
                pos_df[["symbol", "sleeve", "sector", "qty", "avg_price", "ltp", "stop_loss", "take_profit", "unrealized_pnl", "unrealized_pct"]],
                use_container_width=True,
            )

    with c_right:
        st.subheader("Allocation by Sleeve")
        if not pos_df.empty:
            slv_alloc = pos_df.groupby("sleeve")["market_value"].sum().reset_index()
            fig_pie = go.Figure(
                data=[go.Pie(labels=slv_alloc["sleeve"], values=slv_alloc["market_value"], hole=0.45)]
            )
            fig_pie.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.caption("100% Cash across all reserves")

    st.subheader("Executed Paper Trades & AI Audit Log")
    trades_df = broker.get_trades_df()
    if trades_df.empty:
        st.caption("No paper trades executed yet.")
    else:
        st.dataframe(
            trades_df[["timestamp", "symbol", "sleeve", "sector", "side", "qty", "price", "txn_cost", "realized_pnl", "reason"]],
            use_container_width=True,
        )
        with st.expander("🔍 Inspect Latest Trade AI Rationale"):
            latest_row = trades_df.iloc[0]
            st.write(f"**{latest_row['side']} {latest_row['symbol']}** ({latest_row['sleeve']}) @ ₹{latest_row['price']:,.2f}")
            try:
                reasons = json.loads(latest_row["rationale_json"])
                for r in reasons:
                    st.write(f"- {r}")
            except Exception:
                st.write(latest_row["rationale_json"])

# ---------------------------------------------------------
# TAB 2: Near-Expiry F&O (NIFTY 50, BANKNIFTY, SENSEX, FINNIFTY)
# ---------------------------------------------------------
with tab_fno:
    st.subheader("⚡ Near-Expiry F&O (NIFTY 50, BANKNIFTY, SENSEX, FINNIFTY) — Multi-Timeframe Graph")
    fno_col1, fno_col2 = st.columns([2, 1])
    with fno_col1:
        fno_idx = st.selectbox(
            "Select Index",
            options=list(FNO_SPECS.keys()),
            format_func=lambda k: f"{FNO_SPECS[k]['name']} ({k}) — Lot: {FNO_SPECS[k]['lot_size']} | Reserve: {FNO_SPECS[k]['sleeve']}",
        )
    idx_md = load_ohlcv(fno_idx, period="1y", interval="1d")
    intra_md = load_ohlcv(fno_idx, period="5d", interval="15m", cache_ttl_hours=0)
    fno_sig = generate_fno_signal(fno_idx, idx_md.df, intraday_df=intra_md.df, use_ml=True)
    spec_sel = FNO_SPECS[fno_idx]

    with fno_col2:
        st.info(
            f"**Nearest Expiry:** {fno_sig.expiry_date} ({fno_sig.days_to_expiry} DTE)\n\n"
            f"**Intraday 15m Graph:** {fno_sig.intraday_trend} (Eff: {fno_sig.efficiency_ratio:.2f})"
        )

    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric(f"{fno_sig.index_name} Spot", f"₹{fno_sig.spot_price:,.2f}", f"IV: {fno_sig.iv_annual*100:.1f}%")
    f2.metric("AI F&O View", fno_sig.direction, f"Conf: {fno_sig.confidence:.1f}%")
    f3.metric("Near-Expiry Contract", fno_sig.contract_symbol, f"Lot: {fno_sig.lot_size}")
    f4.metric("Entry Premium", f"₹{fno_sig.entry_premium:,.2f}" if fno_sig.entry_premium else "WAIT (CHOP/FLAT)")
    f5.metric("SL / Target", f"₹{fno_sig.stop_loss_premium:,.0f} / ₹{fno_sig.take_profit_premium:,.0f}" if fno_sig.entry_premium else "N/A")

    for r in fno_sig.rationale:
        st.write(f"- {r}")

    intra_plot = intra_md.df.tail(80).copy()
    intra_plot["EMA_9"] = intra_plot["Close"].ewm(span=9, adjust=False).mean()
    intra_plot["EMA_21"] = intra_plot["Close"].ewm(span=21, adjust=False).mean()
    fig_intra = go.Figure()
    fig_intra.add_trace(
        go.Candlestick(
            x=intra_plot.index,
            open=intra_plot["Open"],
            high=intra_plot["High"],
            low=intra_plot["Low"],
            close=intra_plot["Close"],
            name="15m Spot",
        )
    )
    fig_intra.add_trace(go.Scatter(x=intra_plot.index, y=intra_plot["EMA_9"], name="EMA 9 (15m)", line=dict(color="#00C896", width=1.4)))
    fig_intra.add_trace(go.Scatter(x=intra_plot.index, y=intra_plot["EMA_21"], name="EMA 21 (15m)", line=dict(color="#FFA726", width=1.4)))
    fig_intra.update_layout(
        title=f"{fno_sig.index_name} Live Intraday (15m) Graph — Fluctuation & Trend Check",
        height=360,
        xaxis_rangeslider_visible=False,
        margin=dict(l=15, r=15, t=40, b=15),
    )
    st.plotly_chart(fig_intra, use_container_width=True)

    if fno_sig.instrument_type in {"CE", "PE"}:
        if st.button(f"📥 Paper Trade {fno_sig.contract_symbol} from {spec_sel['sleeve']} Reserve", type="primary"):
            live_prices[fno_sig.contract_symbol] = fno_sig.entry_premium
            ok, msg = broker.place_buy_order(
                symbol=fno_sig.contract_symbol,
                sector="Indices (F&O)",
                price=fno_sig.entry_premium,
                stop_loss=fno_sig.stop_loss_premium,
                take_profit=fno_sig.take_profit_premium,
                rationale=fno_sig.rationale,
                live_prices=live_prices,
                lot_size=fno_sig.lot_size,
                sleeve=spec_sel["sleeve"],
            )
            if ok:
                st.success(msg)
            else:
                st.warning(msg)

    chain_df = build_option_chain(fno_idx, fno_sig.spot_price, fno_sig.iv_annual, days_to_expiry=fno_sig.days_to_expiry)
    c_chain, c_payoff = st.columns([3, 2])
    with c_chain:
        st.markdown("**Near-Expiry Black-Scholes Option Chain (ATM ± 5 Strikes)**")
        st.dataframe(chain_df, use_container_width=True)
    with c_payoff:
        st.markdown("**Expiry Payoff Diagram (1 Lot)**")
        opt_for_payoff = fno_sig.instrument_type if fno_sig.instrument_type in {"CE", "PE"} else "CE"
        prem_for_payoff = fno_sig.entry_premium if fno_sig.entry_premium > 0 else float(chain_df.iloc[len(chain_df) // 2]["CE LTP (₹)"])
        payoff_df = compute_payoff_curve(
            spot_price=fno_sig.spot_price,
            strike=fno_sig.strike,
            premium=prem_for_payoff,
            lot_size=fno_sig.lot_size,
            option_type=opt_for_payoff,
        )
        fig_pay = go.Figure()
        fig_pay.add_trace(go.Scatter(x=payoff_df["Spot at Expiry"], y=payoff_df["Payoff (INR)"], mode="lines", fill="tozeroy", name="Payoff"))
        fig_pay.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_pay.update_layout(height=360, xaxis_title="Index Spot at Expiry", yaxis_title="P&L (₹)", margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_pay, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: All-Market Screener & Candlestick Charts
# ---------------------------------------------------------
with tab_scan:
    st.subheader("🌐 Stage-1 All-Sector Stock Screener")
    if st.button("🔎 Screen Best Stocks Across All Sectors Now"):
        with st.spinner(f"Screening up to {scan_limit} stocks from {universe_src}..."):
            top_ranked = screen_all_sectors(universe_df, max_symbols_to_scan=scan_limit, top_n=15)
        st.session_state["top_screened_df"] = top_ranked

    if "top_screened_df" in st.session_state and not st.session_state["top_screened_df"].empty:
        st.dataframe(st.session_state["top_screened_df"], use_container_width=True)
        screened_syms = st.session_state["top_screened_df"]["symbol"].tolist()
    else:
        screened_syms = universe_df["symbol"].head(40).tolist()

    st.divider()
    st.subheader("🔍 Search Any Share & Get Instant AI Rating + Chart")
    q_col1, q_col2 = st.columns([2, 2])
    with q_col1:
        search_query = st.text_input(
            "Search Share by Symbol or Name (e.g., ZOMATO, SUZLON, TATAPOWER, RELIANCE)",
            value="",
            placeholder="Type any NSE/BSE symbol or company name...",
        ).strip()

    if search_query:
        q_upper = search_query.upper()
        mask = (
            universe_df["symbol"].astype(str).str.upper().str.contains(q_upper, na=False)
            | universe_df["name"].astype(str).str.upper().str.contains(q_upper, na=False)
        )
        matched = universe_df.loc[mask, "symbol"].tolist()[:25]
        direct_sym = q_upper if ("." in q_upper or q_upper.startswith("^")) else f"{q_upper}.NS"
        if direct_sym not in matched:
            matched.insert(0, direct_sym)
        inspect_options = matched
    else:
        inspect_options = screened_syms

    with q_col2:
        chosen_sym = st.selectbox("Select Share to Rate & Inspect", inspect_options)

    md = load_ohlcv(chosen_sym, period="1y", interval="1d")
    fund_rep = analyze_fundamentals(chosen_sym)
    sig = generate_signal(
        symbol=chosen_sym,
        df=md.df,
        fundamental_score=fund_rep.health_score,
        stop_loss_pct=risk_cfg.default_stop_loss_pct,
        take_profit_pct=risk_cfg.take_profit_pct,
        use_ml=True,
    )

    # Composite AI Rating (Technicals/ML + Balance Sheet Fundamentals)
    overall_rating = round(0.65 * sig.confidence + 0.35 * fund_rep.health_score, 1)
    if overall_rating >= 80:
        rating_grade = "A+ (Strong)"
    elif overall_rating >= 70:
        rating_grade = "A (Good)"
    elif overall_rating >= 58:
        rating_grade = "B (Moderate)"
    elif overall_rating >= 45:
        rating_grade = "C (Weak)"
    else:
        rating_grade = "D (Avoid)"

    st.markdown(f"### {fund_rep.company_name} (`{chosen_sym}`) — AI Rating: **{overall_rating}/100 ({rating_grade})**")

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("AI Signal", sig.action, f"Tech Conf: {sig.confidence:.1f}%")
    s2.metric("Balance Sheet", f"{fund_rep.grade} ({fund_rep.health_score:.0f}/100)", fund_rep.sector)
    s3.metric("Latest Price", f"₹{sig.price:,.2f}", f"Source: {md.source}")
    s4.metric("ML 5d Up-Prob", f"{sig.ml_up_prob*100:.1f}%", sig.regime)
    s5.metric("Suggested SL", f"₹{sig.suggested_stop_loss:,.2f}")
    s6.metric("Dynamic Target", f"₹{sig.suggested_take_profit:,.2f}", f"+{sig.predicted_upside_pct:.1f}% ML forecast")

    if st.button(f"📥 Paper Buy {chosen_sym} (EQUITY_ALL Reserve)", type="primary"):
        live_prices[chosen_sym] = sig.price
        ok, msg = broker.place_buy_order(
            symbol=chosen_sym,
            sector=fund_rep.sector or "All-Market",
            price=sig.price,
            stop_loss=sig.suggested_stop_loss,
            take_profit=sig.suggested_take_profit,
            rationale=sig.rationale,
            live_prices=live_prices,
            sleeve="EQUITY_ALL",
        )
        if ok:
            st.success(msg)
        else:
            st.warning(msg)

    st.write("**AI Rationale:**")
    for item in sig.rationale:
        st.write(f"- {item}")

    ind_df = add_indicators(md.df).tail(150)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
    )
    fig.add_trace(
        go.Candlestick(
            x=ind_df.index,
            open=ind_df["Open"],
            high=ind_df["High"],
            low=ind_df["Low"],
            close=ind_df["Close"],
            name="Price",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=ind_df.index, y=ind_df["EMA_20"], name="EMA 20", line=dict(width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ind_df.index, y=ind_df["EMA_50"], name="EMA 50", line=dict(width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ind_df.index, y=ind_df["RSI_14"], name="RSI (14)", line=dict(color="#FFA726")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    fig.update_layout(height=560, xaxis_rangeslider_visible=False, title=f"{chosen_sym} Technicals & RSI")
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# TAB 4: Balance Sheet & Fundamental Analyzer
# ---------------------------------------------------------
with tab_fund:
    eq_syms = [s for s in screened_syms if not s.startswith("^")] or ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
    f_sym = st.selectbox("Select Equity for Balance Sheet Analysis", eq_syms, key="fund_sym")
    rep = analyze_fundamentals(f_sym)

    st.subheader(f"{rep.company_name} ({rep.symbol}) — Grade: {rep.grade} ({rep.health_score:.1f}/100)")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Market Cap", f"₹{rep.market_cap_cr:,.0f} Cr" if rep.market_cap_cr else "N/A")
    m2.metric("P/E Ratio", f"{rep.pe_ratio:.1f}" if rep.pe_ratio else "N/A")
    m3.metric("ROE", f"{rep.roe_pct:.1f}%" if rep.roe_pct else "N/A")
    m4.metric("Debt/Equity", f"{rep.debt_to_equity:.1f}" if rep.debt_to_equity else "N/A")
    m5.metric("Net Margin", f"{rep.profit_margin_pct:.1f}%" if rep.profit_margin_pct else "N/A")
    m6.metric("Free Cash Flow", f"₹{rep.free_cashflow_cr:,.0f} Cr" if rep.free_cashflow_cr else "N/A")

    col_s, col_r = st.columns(2)
    with col_s:
        st.success("**Strengths**")
        for s in rep.strengths or ["No standout strengths detected"]:
            st.write(f"- {s}")
    with col_r:
        st.warning("**Red Flags / Watchlist**")
        for r in rep.red_flags or ["No major red flags detected"]:
            st.write(f"- {r}")

    if rep.balance_sheet_df is not None:
        st.subheader("Balance Sheet (₹ Crores)")
        st.dataframe(rep.balance_sheet_df.head(15), use_container_width=True)
    if rep.income_stmt_df is not None:
        st.subheader("Income Statement (₹ Crores)")
        st.dataframe(rep.income_stmt_df.head(12), use_container_width=True)

# ---------------------------------------------------------
# TAB 5: Historical Backtester
# ---------------------------------------------------------
with tab_bt:
    bt_col1, bt_col2, bt_col3 = st.columns([2, 1, 1])
    with bt_col1:
        bt_sym = st.selectbox("Backtest Symbol", screened_syms + list(FNO_SPECS.keys()), key="bt_sym")
    with bt_col2:
        bt_period = st.selectbox("Historical Window", ["1y", "2y", "5y"], index=1)
    with bt_col3:
        use_ml_bt = st.checkbox("Enable Walk-Forward ML", value=False, help="Slower, trains RF every 10 bars")

    if st.button("▶️ Run Historical Backtest", type="primary"):
        with st.spinner(f"Backtesting {bt_sym} over {bt_period}..."):
            bt_md = load_ohlcv(bt_sym, period=bt_period, interval="1d")
            res = run_backtest(
                symbol=bt_sym,
                df=bt_md.df,
                risk_cfg=risk_cfg,
                cost_cfg=CostConfig(),
                fundamental_score=None,  # Prevent leaking today's fundamentals into historical trades
                use_ml_in_backtest=use_ml_bt,
                execution_mode="next_open",
            )
        st.caption(
            f"Execution: **{res.execution_mode}** (T+1 Open) | "
            f"Historical Fundamentals: **{res.fundamentals_mode}** (no future ratio leakage)"
        )

        b1, b2, b3, b4, b5, b6 = st.columns(6)
        b1.metric("Final Capital", f"₹{res.final_capital:,.0f}", f"{res.total_return_pct:+.2f}%")
        b2.metric("CAGR", f"{res.cagr_pct:.2f}%")
        b3.metric("Sharpe Ratio", f"{res.sharpe_ratio:.2f}")
        b4.metric("Max Drawdown", f"{res.max_drawdown_pct:.2f}%")
        b5.metric("Win Rate", f"{res.win_rate_pct:.1f}%", f"{res.total_trades} trades")
        b6.metric("Profit Factor", f"{res.profit_factor:.2f}", f"Costs: ₹{res.total_costs_inr:,.0f}")

        eq = res.equity_curve.copy()
        bh_curve = (eq["Close"] / eq["Close"].iloc[0]) * res.initial_capital

        fig_bt = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06)
        fig_bt.add_trace(go.Scatter(x=eq.index, y=eq["Equity"], name="AI Strategy Equity", line=dict(color="#00C896", width=2.2)), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=eq.index, y=bh_curve, name="Buy & Hold Benchmark", line=dict(color="#888", dash="dot")), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=eq.index, y=eq["Drawdown (%)"], name="Drawdown (%)", fill="tozeroy", line=dict(color="#EF5350")), row=2, col=1)
        fig_bt.update_layout(height=520, title=f"Backtest Performance: {bt_sym} ({bt_period}) — Data Source: {bt_md.source}")
        st.plotly_chart(fig_bt, use_container_width=True)

        if not res.trades_df.empty:
            st.subheader("Backtest Trade Log")
            st.dataframe(res.trades_df, use_container_width=True)
        else:
            st.info("No trades were triggered in this period with current thresholds.")

# ---------------------------------------------------------
# TAB 6: Multi-Stock Multi-Horizon ML Predictions & Ranking
# ---------------------------------------------------------
with tab_ml:
    st.subheader("🧠 Multi-Stock Multi-Horizon ML Engine (Purged Walk-Forward + Calibrated)")
    st.caption(
        "Daily swing & positional models (1d–30d). Intraday predictions are kept strictly separate. "
        "Models load from saved versioned artifacts without retraining on page refresh."
    )

    ml_store = ModelStore()
    ml_predictor = MultiStockPredictor(store=ml_store)

    ml_c1, ml_c2, ml_c3 = st.columns([1, 1, 2])
    with ml_c1:
        selected_horizon = st.selectbox("Prediction Horizon (Trading Days)", HORIZONS, index=2)
    with ml_c2:
        ml_eval_count = st.selectbox("NSE Stocks to Evaluate", [15, 30, 50], index=1)
    with ml_c3:
        train_btn = st.button("🏋️ Train & Compare Models for Selected Horizon", type="secondary")

    ml_universe_syms = [s for s in universe_df["symbol"].tolist() if not s.startswith("^")][:ml_eval_count]
    ml_sector_map = dict(zip(universe_df["symbol"], universe_df["sector"]))

    if train_btn:
        with st.spinner(f"Training & running purged walk-forward comparison on {len(ml_universe_syms)} NSE stocks ({selected_horizon}d)..."):
            try:
                vers = ml_predictor.train_and_save_horizons(
                    horizons=[selected_horizon],
                    symbols=ml_universe_syms,
                    sector_map=ml_sector_map,
                    period="3y",
                    n_splits=4,
                )
                st.success(f"Saved model version `{vers[selected_horizon]}` for {selected_horizon}d horizon.")
            except Exception as exc:
                st.error(f"Training failed: {exc}")

    saved_horizons = ml_store.list_saved_horizons()
    if selected_horizon not in saved_horizons:
        st.info(
            f"No saved model found for **{selected_horizon}d** horizon yet. "
            "Click **🏋️ Train & Compare Models for Selected Horizon** above to train and save an artifact."
        )
    else:
        if st.button("🔮 Run Calibrated Stock Ranking (Loaded Model)", type="primary"):
            with st.spinner(f"Scoring {len(ml_universe_syms)} stocks with saved {selected_horizon}d model..."):
                try:
                    out = ml_predictor.predict_horizon(
                        horizon=selected_horizon,
                        symbols=ml_universe_syms,
                        sector_map=ml_sector_map,
                        period="1y",
                        ranking_cfg=RankingConfig(),
                    )
                    st.session_state[f"ml_out_{selected_horizon}"] = out
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

        out = st.session_state.get(f"ml_out_{selected_horizon}")
        _, meta = ml_store.load_latest(selected_horizon)
        if meta:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Selected Model", meta.get("best_model_name", "N/A"), meta.get("version", ""))
            m2.metric("Last Training Date", meta.get("trained_at", "N/A")[:10])
            m3.metric("Data Freshness", out.data_freshness if out else meta.get("data_max_timestamp", "N/A")[:10])
            m4.metric("Stocks Evaluated", out.stocks_evaluated if out else meta.get("n_stocks", 0))
            m5.metric("Model Reliability", f"{meta.get('reliability_score', 0.0):.1f} / 100")

            with st.expander("📊 Out-of-Sample Model Comparison (Purged Walk-Forward)"):
                rep_df = pd.DataFrame(meta.get("evaluation_reports", []))
                if not rep_df.empty:
                    show_cols = [
                        c for c in [
                            "model_name", "roc_auc", "pr_auc", "brier_score", "calibration_ece",
                            "precision", "recall", "f1", "precision_at_5", "precision_at_10",
                            "avg_selected_net_ret_pct", "win_rate_pct", "sharpe_ratio",
                            "max_drawdown_pct", "turnover", "buy_and_hold_ret_pct", "momentum_baseline_ret_pct",
                        ] if c in rep_df.columns
                    ]
                    st.dataframe(rep_df[show_cols], use_container_width=True)
                unavail = meta.get("unavailable_models", {})
                if unavail:
                    st.caption(f"Optional models not installed in environment: {unavail}")

        if out is not None:
            st.write(f"**Ranking Status:** {out.status}")
            if not out.ranked_df.empty:
                st.markdown("**Top-Ranked NSE Stocks**")
                st.dataframe(out.ranked_df, use_container_width=True)
            else:
                st.warning(out.status)

            if not out.all_predictions_df.empty:
                st.subheader("Inspect Individual Stock ML Prediction")
                insp_sym = st.selectbox(
                    "Select Evaluated Stock",
                    out.all_predictions_df["symbol"].tolist(),
                    key="ml_insp_sym",
                )
                row = out.all_predictions_df.loc[out.all_predictions_df["symbol"] == insp_sym].iloc[0]
                i1, i2, i3, i4, i5 = st.columns(5)
                i1.metric("Prob Up (Calibrated)", f"{row['prob_up']*100:.1f}%", row["confidence_label"])
                i2.metric("Expected Net Return", f"{row['expected_return_pct']:+.2f}%")
                i3.metric("Expected Downside", f"{row['expected_downside_pct']:.2f}%")
                i4.metric("Risk / Reward", f"{row['risk_reward']:.2f}")
                i5.metric("Model Reliability", f"{row['model_reliability']:.1f}/100", f"TS: {row['prediction_timestamp']}")
