"""Deterministic risk manager — enforces hard limits outside the AI."""

from __future__ import annotations

from dataclasses import dataclass

from config import RiskConfig


@dataclass
class RiskDecision:
    approved: bool
    quantity: int
    reason: str


class RiskManager:
    """Enforces position sizing, max open positions, stop-loss, and daily drawdown kill-switch."""

    def __init__(self, config: RiskConfig = RiskConfig()):
        self.cfg = config

    def check_kill_switch(self, start_of_day_equity: float, current_equity: float) -> tuple[bool, float]:
        """Return (triggered, daily_drawdown_pct). Positive drawdown means loss."""
        if start_of_day_equity <= 0:
            return False, 0.0
        dd_pct = (start_of_day_equity - current_equity) / start_of_day_equity
        return dd_pct >= self.cfg.daily_max_drawdown_pct, round(dd_pct * 100.0, 2)

    def size_position(
        self,
        available_cash: float,
        total_equity: float,
        entry_price: float,
        stop_loss_price: float,
        open_positions_count: int,
        kill_switch_active: bool = False,
        lot_size: int = 1,
    ) -> RiskDecision:
        if kill_switch_active:
            return RiskDecision(False, 0, "Daily max drawdown kill-switch is active.")

        if open_positions_count >= self.cfg.max_open_positions:
            return RiskDecision(
                False,
                0,
                f"Max open positions limit reached ({self.cfg.max_open_positions}).",
            )

        lot_size = max(1, int(lot_size))
        if entry_price <= 0 or available_cash < entry_price * lot_size:
            return RiskDecision(False, 0, f"Insufficient cash for minimum 1 lot ({lot_size} qty).")

        risk_per_share = max(entry_price - stop_loss_price, entry_price * 0.01)
        max_risk_inr = total_equity * self.cfg.max_risk_per_trade_pct
        qty_by_risk = int(max_risk_inr / risk_per_share)
        qty_by_cap = int((total_equity * self.cfg.max_position_pct) / entry_price)
        qty_by_cash = int((available_cash * 0.98) / entry_price)

        raw_qty = min(qty_by_risk, qty_by_cap, qty_by_cash)
        # Round down to valid F&O lot multiple
        qty = (raw_qty // lot_size) * lot_size
        if qty <= 0:
            # If 1 lot fits within max_position_pct and cash, allow 1 lot for F&O
            if entry_price * lot_size <= total_equity * self.cfg.max_position_pct and entry_price * lot_size <= available_cash * 0.98:
                qty = lot_size
            else:
                return RiskDecision(False, 0, "Calculated position size is 0 lots under risk caps.")

        return RiskDecision(
            True,
            qty,
            f"Approved {qty} qty ({qty // lot_size} lot(s)) under risk caps.",
        )
