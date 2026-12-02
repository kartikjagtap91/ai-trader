"""Zerodha Kite Connect Adapter Interface (ready for future live/hybrid deployment).

Currently operates as a safe configuration & readiness bridge while the platform
runs in Paper Trading mode. To enable live execution later:
1. Install `kiteconnect` (`pip install kiteconnect`).
2. Provide KITE_API_KEY and KITE_ACCESS_TOKEN via environment variables.
3. Ensure static IP & SEBI retail algorithmic trading compliance before enabling live orders.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class KiteConfig:
    api_key: Optional[str] = os.getenv("KITE_API_KEY")
    access_token: Optional[str] = os.getenv("KITE_ACCESS_TOKEN")
    mode: str = "PAPER"  # "PAPER" | "LIVE"


class ZerodhaKiteAdapter:
    """Clean broker interface matching Zerodha Kite Connect semantics."""

    def __init__(self, config: Optional[KiteConfig] = None):
        self.config = config or KiteConfig()
        self._kite = None

    def is_configured(self) -> bool:
        return bool(self.config.api_key and self.config.access_token)

    def status_summary(self) -> dict:
        return {
            "mode": self.config.mode,
            "api_key_set": bool(self.config.api_key),
            "access_token_set": bool(self.config.access_token),
            "ready_for_live": self.is_configured() and self.config.mode == "LIVE",
        }

    def connect(self) -> tuple[bool, str]:
        if not self.is_configured():
            return (
                False,
                "Kite Connect credentials not set (KITE_API_KEY / KITE_ACCESS_TOKEN). Running in Paper Trading mode.",
            )
        try:
            from kiteconnect import KiteConnect  # type: ignore

            kite = KiteConnect(api_key=self.config.api_key)
            kite.set_access_token(self.config.access_token)
            profile = kite.profile()
            self._kite = kite
            return True, f"Connected to Zerodha Kite as {profile.get('user_name', 'User')}"
        except ImportError:
            return False, "`kiteconnect` package is not installed. Install it when ready for live API."
        except Exception as exc:
            return False, f"Kite Connect authentication failed: {exc}"

    def place_sl_order_payload(
        self,
        tradingsymbol: str,
        exchange: str,
        transaction_type: str,
        quantity: int,
        trigger_price: float,
        product: str = "CNC",
    ) -> dict:
        """Build a Kite Connect SL-M / SL order payload (for live or dry-run inspection)."""
        clean_sym = tradingsymbol.replace(".NS", "")
        return {
            "variety": "regular",
            "exchange": exchange,
            "tradingsymbol": clean_sym,
            "transaction_type": transaction_type,
            "quantity": quantity,
            "product": product,
            "order_type": "SL",
            "price": round(trigger_price * 0.998, 2) if transaction_type == "SELL" else round(trigger_price * 1.002, 2),
            "trigger_price": round(trigger_price, 2),
        }
