"""SQLite-backed Paper Trading Engine with separate per-sleeve capital reserves."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import pandas as pd

from config import CostConfig, DB_PATH, DEFAULT_RESERVE_ALLOCATION, RiskConfig
from core.backtester import calculate_indian_txn_cost
from core.risk_manager import RiskManager


class PaperBroker:
    """Simulated Zerodha-like broker with isolated money reserves per sleeve & SQLite ledger."""

    def __init__(
        self,
        db_path: Path = DB_PATH,
        risk_cfg: RiskConfig = RiskConfig(),
        cost_cfg: CostConfig = CostConfig(),
        reserve_alloc: Optional[Dict[str, float]] = None,
    ):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.risk_cfg = risk_cfg
        self.cost_cfg = cost_cfg
        self.reserve_alloc = reserve_alloc or DEFAULT_RESERVE_ALLOCATION
        self.risk_manager = RiskManager(risk_cfg)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def _ensure_column(self, conn: sqlite3.Connection, table: str, col: str, col_def: str) -> None:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
        if col not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")

    def _seed_reserves(self, conn: sqlite3.Connection, total_cap: float) -> None:
        for sleeve, pct in self.reserve_alloc.items():
            alloc = round(total_cap * pct, 2)
            conn.execute(
                "INSERT OR REPLACE INTO reserves (sleeve, allocated_capital, cash) VALUES (?, ?, ?)",
                (sleeve, alloc, alloc),
            )

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_capital REAL NOT NULL,
                    cash REAL NOT NULL,
                    start_of_day_equity REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reserves (
                    sleeve TEXT PRIMARY KEY,
                    allocated_capital REAL NOT NULL,
                    cash REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    sector TEXT NOT NULL,
                    sleeve TEXT NOT NULL DEFAULT 'EQUITY_ALL',
                    qty INTEGER NOT NULL,
                    avg_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    highest_price REAL NOT NULL,
                    opened_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    sleeve TEXT NOT NULL DEFAULT 'EQUITY_ALL',
                    side TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    price REAL NOT NULL,
                    txn_cost REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    reason TEXT NOT NULL,
                    rationale_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    cash REAL NOT NULL,
                    holdings_value REAL NOT NULL,
                    total_equity REAL NOT NULL
                )
                """
            )
            self._ensure_column(conn, "positions", "sleeve", "TEXT NOT NULL DEFAULT 'EQUITY_ALL'")
            self._ensure_column(conn, "trades", "sleeve", "TEXT NOT NULL DEFAULT 'EQUITY_ALL'")

            cur = conn.execute("SELECT COUNT(*) FROM account")
            if cur.fetchone()[0] == 0:
                now = datetime.now().isoformat(timespec="seconds")
                cap = self.risk_cfg.initial_capital
                conn.execute(
                    "INSERT INTO account (id, initial_capital, cash, start_of_day_equity, updated_at) VALUES (1, ?, ?, ?, ?)",
                    (cap, cap, cap, now),
                )
                conn.execute(
                    "INSERT INTO equity_snapshots (timestamp, cash, holdings_value, total_equity) VALUES (?, ?, 0.0, ?)",
                    (now, cap, cap),
                )
                self._seed_reserves(conn, cap)
            else:
                res_cnt = conn.execute("SELECT COUNT(*) FROM reserves").fetchone()[0]
                if res_cnt == 0:
                    cap = conn.execute("SELECT cash FROM account WHERE id = 1").fetchone()[0]
                    self._seed_reserves(conn, cap)
            conn.commit()

    def reset_account(
        self,
        initial_capital: Optional[float] = None,
        reserve_alloc: Optional[Dict[str, float]] = None,
    ) -> None:
        if reserve_alloc is not None:
            self.reserve_alloc = reserve_alloc
        cap = initial_capital or self.risk_cfg.initial_capital
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute("DELETE FROM positions")
            conn.execute("DELETE FROM trades")
            conn.execute("DELETE FROM equity_snapshots")
            conn.execute("DELETE FROM reserves")
            conn.execute(
                "UPDATE account SET initial_capital = ?, cash = ?, start_of_day_equity = ?, updated_at = ? WHERE id = 1",
                (cap, cap, cap, now),
            )
            conn.execute(
                "INSERT INTO equity_snapshots (timestamp, cash, holdings_value, total_equity) VALUES (?, ?, 0.0, ?)",
                (now, cap, cap),
            )
            self._seed_reserves(conn, cap)
            conn.commit()

    def get_reserves_df(self, live_prices: Optional[Dict[str, float]] = None) -> pd.DataFrame:
        """Return per-sleeve reserve breakdown (allocated, cash, holdings, equity, P&L)."""
        live_prices = live_prices or {}
        with self._connect() as conn:
            res_rows = conn.execute("SELECT sleeve, allocated_capital, cash FROM reserves ORDER BY allocated_capital DESC").fetchall()
            pos_rows = conn.execute("SELECT symbol, sleeve, qty, avg_price FROM positions").fetchall()

        rows = []
        for sleeve, alloc, cash in res_rows:
            sleeve_pos = [(s, q, a) for s, slv, q, a in pos_rows if slv == sleeve]
            holdings = sum(q * live_prices.get(s, a) for s, q, a in sleeve_pos)
            equity = cash + holdings
            pnl = equity - alloc
            ret_pct = (pnl / alloc * 100.0) if alloc > 0 else 0.0
            rows.append(
                {
                    "Sleeve": sleeve,
                    "Allocated (₹)": round(alloc, 2),
                    "Free Cash (₹)": round(cash, 2),
                    "Holdings (₹)": round(holdings, 2),
                    "Total Equity (₹)": round(equity, 2),
                    "P&L (₹)": round(pnl, 2),
                    "Return (%)": round(ret_pct, 2),
                    "Open Pos": len(sleeve_pos),
                }
            )
        return pd.DataFrame(rows)

    def get_account_summary(self, live_prices: Optional[Dict[str, float]] = None) -> dict:
        live_prices = live_prices or {}
        with self._connect() as conn:
            acc = conn.execute(
                "SELECT initial_capital, cash, start_of_day_equity, updated_at FROM account WHERE id = 1"
            ).fetchone()
            pos_rows = conn.execute("SELECT symbol, qty, avg_price FROM positions").fetchall()

        initial_cap, cash, sod_equity, updated_at = acc
        holdings_val = sum(qty * live_prices.get(sym, avg_px) for sym, qty, avg_px in pos_rows)
        total_equity = cash + holdings_val
        total_pnl = total_equity - initial_cap
        total_ret_pct = (total_pnl / initial_cap * 100.0) if initial_cap > 0 else 0.0
        kill_active, daily_dd_pct = self.risk_manager.check_kill_switch(sod_equity, total_equity)

        return {
            "initial_capital": round(initial_cap, 2),
            "cash": round(cash, 2),
            "holdings_value": round(holdings_val, 2),
            "total_equity": round(total_equity, 2),
            "total_pnl": round(total_pnl, 2),
            "total_return_pct": round(total_ret_pct, 2),
            "open_positions": len(pos_rows),
            "kill_switch_active": kill_active,
            "daily_drawdown_pct": daily_dd_pct,
            "updated_at": updated_at,
        }

    def get_positions_df(self, live_prices: Optional[Dict[str, float]] = None) -> pd.DataFrame:
        live_prices = live_prices or {}
        with self._connect() as conn:
            df = pd.read_sql_query("SELECT * FROM positions", conn)
        if df.empty:
            return df
        df["ltp"] = df["symbol"].map(
            lambda s: round(live_prices.get(s, float(df.loc[df["symbol"] == s, "avg_price"].iloc[0])), 2)
        )
        df["market_value"] = (df["qty"] * df["ltp"]).round(2)
        df["unrealized_pnl"] = ((df["ltp"] - df["avg_price"]) * df["qty"]).round(2)
        df["unrealized_pct"] = (((df["ltp"] / df["avg_price"]) - 1.0) * 100.0).round(2)
        return df

    def get_trades_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM trades ORDER BY id DESC", conn)

    def get_equity_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query("SELECT * FROM equity_snapshots ORDER BY id ASC", conn)
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def place_buy_order(
        self,
        symbol: str,
        sector: str,
        price: float,
        stop_loss: float,
        take_profit: float,
        rationale: List[str],
        live_prices: Optional[Dict[str, float]] = None,
        lot_size: int = 1,
        sleeve: str = "EQUITY_ALL",
    ) -> tuple[bool, str]:
        summary = self.get_account_summary(live_prices)
        with self._connect() as conn:
            existing = conn.execute("SELECT qty FROM positions WHERE symbol = ?", (symbol,)).fetchone()
            res_row = conn.execute("SELECT allocated_capital, cash FROM reserves WHERE sleeve = ?", (sleeve,)).fetchone()
            sleeve_pos = conn.execute("SELECT symbol, qty, avg_price FROM positions WHERE sleeve = ?", (sleeve,)).fetchall()

        if existing:
            return False, f"Already holding {symbol} ({existing[0]} qty)."

        if res_row is None:
            return False, f"Unknown capital reserve sleeve: {sleeve}"

        sleeve_alloc, sleeve_cash = res_row
        sleeve_holdings = sum(q * (live_prices or {}).get(s, a) for s, q, a in sleeve_pos)
        sleeve_equity = sleeve_cash + sleeve_holdings

        # Size position strictly within this sleeve's isolated capital reserve!
        decision = self.risk_manager.size_position(
            available_cash=sleeve_cash,
            total_equity=max(sleeve_equity, sleeve_alloc),
            entry_price=price,
            stop_loss_price=stop_loss,
            open_positions_count=summary["open_positions"],
            kill_switch_active=summary["kill_switch_active"],
            lot_size=lot_size,
        )
        if not decision.approved:
            return False, f"[{sleeve}] {decision.reason}"

        exec_px = round(price * (1.0 + self.cost_cfg.slippage_pct), 2)
        qty = decision.quantity
        gross = qty * exec_px
        txn_cost = calculate_indian_txn_cost(gross, "BUY", self.cost_cfg)
        total_debit = gross + txn_cost

        if total_debit > sleeve_cash:
            return False, f"[{sleeve}] Insufficient reserve cash (₹{sleeve_cash:,.0f}) after costs."

        now = datetime.now().isoformat(timespec="seconds")
        new_sleeve_cash = round(sleeve_cash - total_debit, 2)
        new_cash = round(summary["cash"] - total_debit, 2)
        new_holdings = round(summary["holdings_value"] + gross, 2)
        new_equity = round(new_cash + new_holdings, 2)

        with self._connect() as conn:
            conn.execute("UPDATE account SET cash = ?, updated_at = ? WHERE id = 1", (new_cash, now))
            conn.execute("UPDATE reserves SET cash = ? WHERE sleeve = ?", (new_sleeve_cash, sleeve))
            conn.execute(
                """
                INSERT INTO positions (symbol, sector, sleeve, qty, avg_price, stop_loss, take_profit, highest_price, opened_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (symbol, sector, sleeve, qty, exec_px, stop_loss, take_profit, exec_px, now),
            )
            conn.execute(
                """
                INSERT INTO trades (timestamp, symbol, sector, sleeve, side, qty, price, txn_cost, realized_pnl, reason, rationale_json)
                VALUES (?, ?, ?, ?, 'BUY', ?, ?, ?, 0.0, ?, ?)
                """,
                (now, symbol, sector, sleeve, qty, exec_px, txn_cost, "AI Signal Entry", json.dumps(rationale)),
            )
            conn.execute(
                "INSERT INTO equity_snapshots (timestamp, cash, holdings_value, total_equity) VALUES (?, ?, ?, ?)",
                (now, new_cash, new_holdings, new_equity),
            )
            conn.commit()

        return True, f"PAPER BUY [{sleeve}]: {qty} x {symbol} @ ₹{exec_px:,.2f} (SL ₹{stop_loss:,.2f}, TP ₹{take_profit:,.2f})"

    def place_sell_order(
        self,
        symbol: str,
        price: float,
        reason: str = "Manual/AI Exit",
        rationale: Optional[List[str]] = None,
        live_prices: Optional[Dict[str, float]] = None,
    ) -> tuple[bool, str]:
        with self._connect() as conn:
            pos = conn.execute(
                "SELECT sector, sleeve, qty, avg_price FROM positions WHERE symbol = ?",
                (symbol,),
            ).fetchone()
            if not pos:
                return False, f"No open position in {symbol}."
            sector, sleeve, qty, avg_px = pos
            res_row = conn.execute("SELECT cash FROM reserves WHERE sleeve = ?", (sleeve,)).fetchone()
            sleeve_cash = res_row[0] if res_row else 0.0

        exec_px = round(price * (1.0 - self.cost_cfg.slippage_pct), 2)
        gross = qty * exec_px
        txn_cost = calculate_indian_txn_cost(gross, "SELL", self.cost_cfg)
        net_credit = gross - txn_cost
        realized_pnl = round((exec_px - avg_px) * qty - txn_cost, 2)

        summary = self.get_account_summary(live_prices)
        now = datetime.now().isoformat(timespec="seconds")
        new_sleeve_cash = round(sleeve_cash + net_credit, 2)
        new_cash = round(summary["cash"] + net_credit, 2)
        remaining_holdings = max(
            0.0, round(summary["holdings_value"] - (qty * (live_prices or {}).get(symbol, avg_px)), 2)
        )
        new_equity = round(new_cash + remaining_holdings, 2)

        with self._connect() as conn:
            conn.execute("UPDATE account SET cash = ?, updated_at = ? WHERE id = 1", (new_cash, now))
            if res_row is not None:
                conn.execute("UPDATE reserves SET cash = ? WHERE sleeve = ?", (new_sleeve_cash, sleeve))
            conn.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
            conn.execute(
                """
                INSERT INTO trades (timestamp, symbol, sector, sleeve, side, qty, price, txn_cost, realized_pnl, reason, rationale_json)
                VALUES (?, ?, ?, ?, 'SELL', ?, ?, ?, ?, ?, ?)
                """,
                (now, symbol, sector, sleeve, qty, exec_px, txn_cost, realized_pnl, reason, json.dumps(rationale or [])),
            )
            conn.execute(
                "INSERT INTO equity_snapshots (timestamp, cash, holdings_value, total_equity) VALUES (?, ?, ?, ?)",
                (now, new_cash, remaining_holdings, new_equity),
            )
            conn.commit()

        return True, f"PAPER SELL [{sleeve}]: {qty} x {symbol} @ ₹{exec_px:,.2f} | Realized PnL: ₹{realized_pnl:,.2f}"

    def check_stops_and_targets(self, live_prices: Dict[str, float]) -> List[str]:
        """Update trailing stops and auto-exit any positions hitting SL or TP."""
        events: List[str] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT symbol, qty, avg_price, stop_loss, take_profit, highest_price FROM positions"
            ).fetchall()

        for sym, qty, avg_px, sl, tp, high_px in rows:
            if sym not in live_prices:
                continue
            ltp = live_prices[sym]
            new_high = max(high_px, ltp)
            trailing_sl = round(new_high * (1.0 - self.risk_cfg.trailing_stop_pct), 2)
            effective_sl = max(sl, trailing_sl)

            if new_high > high_px or effective_sl > sl:
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE positions SET highest_price = ?, stop_loss = ? WHERE symbol = ?",
                        (new_high, effective_sl, sym),
                    )
                    conn.commit()

            if ltp <= effective_sl:
                ok, msg = self.place_sell_order(sym, ltp, reason="Trailing/Hard Stop-Loss", live_prices=live_prices)
                if ok:
                    events.append(msg)
            elif ltp >= tp:
                ok, msg = self.place_sell_order(sym, ltp, reason="Take-Profit Target", live_prices=live_prices)
                if ok:
                    events.append(msg)

        return events
