"""Unit and integration tests for the AI Paper Trader core modules."""

from pathlib import Path
import tempfile

from config import CostConfig, RiskConfig
from core.backtester import run_backtest
from core.data_loader import generate_synthetic_ohlcv
from core.fno_engine import (
    analyze_intraday_chart,
    black_scholes_greeks,
    build_option_chain,
    generate_fno_signal,
    get_nearest_expiry,
)
from core.fundamentals import _score_fundamentals
from core.paper_broker import PaperBroker
from core.risk_manager import RiskManager
from core.strategy import generate_signal
from core.universe import _score_ohlcv_candidate, get_baseline_universe_df
from core.zerodha_adapter import ZerodhaKiteAdapter


def test_fundamental_scoring():
    score, grade, strengths, red_flags = _score_fundamentals(
        roe_pct=22.0,
        debt_to_equity=0.3,
        current_ratio=1.8,
        profit_margin_pct=18.0,
        operating_cashflow_cr=5000.0,
        free_cashflow_cr=3200.0,
        pe_ratio=24.0,
        revenue_growth_pct=15.0,
    )
    assert score >= 75
    assert grade == "A"
    assert len(strengths) > 0
    assert len(red_flags) == 0


def test_strategy_signal_generation():
    df = generate_synthetic_ohlcv("RELIANCE.NS", periods=300)
    sig = generate_signal("RELIANCE.NS", df, fundamental_score=72.0, use_ml=True)
    assert sig.action in {"BUY", "SELL", "HOLD"}
    assert 0.0 <= sig.confidence <= 100.0
    assert sig.predicted_upside_pct > 0.0
    assert sig.suggested_stop_loss < sig.price < sig.suggested_take_profit


def test_risk_manager_kill_switch_and_sizing():
    rm = RiskManager(RiskConfig(initial_capital=1_000_000, daily_max_drawdown_pct=0.03))
    triggered, dd = rm.check_kill_switch(1_000_000, 965_000)
    assert triggered is True
    assert dd == 3.5

    blocked = rm.size_position(500_000, 965_000, 1000.0, 970.0, 0, kill_switch_active=True)
    assert blocked.approved is False
    assert blocked.quantity == 0

    ok = rm.size_position(500_000, 1_000_000, 1000.0, 970.0, 0, kill_switch_active=False)
    assert ok.approved is True
    assert ok.quantity > 0


def test_backtester_runs_cleanly():
    df = generate_synthetic_ohlcv("TCS.NS", periods=320, annual_drift=0.18)
    res = run_backtest("TCS.NS", df, risk_cfg=RiskConfig(), cost_cfg=CostConfig())
    assert res.final_capital > 0
    assert not res.equity_curve.empty
    assert res.max_drawdown_pct <= 0.0


def test_paper_broker_lifecycle():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_paper.db"
        broker = PaperBroker(db_path=db_file, risk_cfg=RiskConfig(initial_capital=500_000))
        summary = broker.get_account_summary()
        assert summary["cash"] == 500_000

        ok, _ = broker.place_buy_order(
            symbol="INFY.NS",
            sector="IT",
            price=1500.0,
            stop_loss=1455.0,
            take_profit=1612.5,
            rationale=["Trend bullish", "Strong ROE"],
        )
        assert ok is True
        pos_df = broker.get_positions_df({"INFY.NS": 1550.0})
        assert len(pos_df) == 1

        # Trigger take profit
        events = broker.check_stops_and_targets({"INFY.NS": 1620.0})
        assert len(events) == 1
        assert broker.get_positions_df().empty
        assert len(broker.get_trades_df()) == 2


def test_zerodha_adapter_paper_default():
    adapter = ZerodhaKiteAdapter()
    status = adapter.status_summary()
    assert status["mode"] == "PAPER"
    payload = adapter.place_sl_order_payload("RELIANCE.NS", "NSE", "SELL", 10, 2800.0)
    assert payload["tradingsymbol"] == "RELIANCE"
    assert payload["order_type"] == "SL"


def test_fno_greeks_chain_and_paper_lot_execution():
    exp_date, dte, tag = get_nearest_expiry(expiry_weekday=3)
    assert 1 <= dte <= 7
    assert len(tag) == 7

    g_ce = black_scholes_greeks(spot=24500, strike=24500, t_years=dte / 365, rate=0.068, vol=0.16, option_type="CE")
    assert g_ce.price > 0
    assert 0.4 < g_ce.delta < 0.7

    chain = build_option_chain("^NSEI", spot_price=24500, iv_annual=0.16, days_to_expiry=dte)
    assert len(chain) == 11

    idx_df = generate_synthetic_ohlcv("^NSEI", periods=300, start_price=23000.0, annual_drift=0.15)
    intra_df = generate_synthetic_ohlcv("^NSEI_15m", periods=80, start_price=24400.0, annual_drift=0.25)
    intra_check = analyze_intraday_chart(intra_df)
    assert intra_check.trend in {"BULLISH", "BEARISH", "CHOPPY"}

    fno_sig = generate_fno_signal("^NSEI", idx_df, intraday_df=intra_df, use_ml=True)
    assert fno_sig.index_name == "NIFTY"
    assert fno_sig.lot_size == 75
    assert 1 <= fno_sig.days_to_expiry <= 7
    assert tag in fno_sig.contract_symbol

    with tempfile.TemporaryDirectory() as tmpdir:
        broker = PaperBroker(db_path=Path(tmpdir) / "fno_test.db", risk_cfg=RiskConfig(initial_capital=1_000_000))
        ok, _ = broker.place_buy_order(
            symbol=f"NIFTY-{tag}-24500CE",
            sector="Indices (F&O)",
            price=g_ce.price,
            stop_loss=round(g_ce.price * 0.7, 2),
            take_profit=round(g_ce.price * 1.65, 2),
            rationale=["Bullish Nifty daily + 15m trend"],
            lot_size=75,
        )
        assert ok is True
        pos = broker.get_positions_df({f"NIFTY-{tag}-24500CE": g_ce.price + 20})
        assert len(pos) == 1
        assert int(pos.iloc[0]["qty"]) % 75 == 0


def test_separate_reserves_sensex_and_universe_screener():
    # 1. Sensex near-expiry F&O signal
    sensex_df = generate_synthetic_ohlcv("^BSESN", periods=300, start_price=78000.0, annual_drift=0.14)
    sensex_sig = generate_fno_signal("^BSESN", sensex_df, use_ml=True)
    assert sensex_sig.index_name == "SENSEX"
    assert sensex_sig.lot_size == 20

    # 2. All-sector baseline & Stage-1 screener
    uni = get_baseline_universe_df()
    assert len(uni) >= 50
    cand = _score_ohlcv_candidate("TCS.NS", "IT", generate_synthetic_ohlcv("TCS.NS", periods=120))
    assert cand is not None and "stage1_score" in cand

    # 3. Separate capital reserves isolation
    with tempfile.TemporaryDirectory() as tmpdir:
        broker = PaperBroker(db_path=Path(tmpdir) / "reserves_test.db", risk_cfg=RiskConfig(initial_capital=1_000_000))
        res_before = broker.get_reserves_df()
        sensex_cash_before = float(res_before.loc[res_before["Sleeve"] == "FNO_SENSEX", "Free Cash (₹)"].iloc[0])
        nifty_cash_before = float(res_before.loc[res_before["Sleeve"] == "FNO_NIFTY", "Free Cash (₹)"].iloc[0])

        ok, _ = broker.place_buy_order(
            symbol="SENSEX-02DEC26-79000CE",
            sector="Indices (F&O)",
            price=250.0,
            stop_loss=180.0,
            take_profit=412.5,
            rationale=["Sensex bullish"],
            lot_size=20,
            sleeve="FNO_SENSEX",
        )
        assert ok is True
        res_after = broker.get_reserves_df()
        sensex_cash_after = float(res_after.loc[res_after["Sleeve"] == "FNO_SENSEX", "Free Cash (₹)"].iloc[0])
        nifty_cash_after = float(res_after.loc[res_after["Sleeve"] == "FNO_NIFTY", "Free Cash (₹)"].iloc[0])
        assert sensex_cash_after < sensex_cash_before
        assert nifty_cash_after == nifty_cash_before  # Nifty reserve untouched!
