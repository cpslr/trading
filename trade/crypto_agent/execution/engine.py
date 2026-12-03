"""Order execution engine — place and manage trades via exchange API."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class OrderResult:
    success: bool
    order_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    status: str
    error: Optional[str] = None


class ExecutionEngine:
    """Handles placing, canceling, and tracking orders."""

    def __init__(self, config: dict, exchange_client):
        ec = config.get("execution", {})
        self.order_type = ec.get("order_type", "limit")
        self.slippage = ec.get("slippage_tolerance", 0.001)
        self.max_slippage_bps = ec.get("max_slippage_bps", 10)
        self.retry_count = ec.get("retry_count", 3)
        self.retry_delay = ec.get("retry_delay_sec", 2)
        self.post_only = ec.get("post_only", True)
        self.client = exchange_client

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
    ) -> OrderResult:
        """Place a spot order with retry logic."""
        last_error = None

        for attempt in range(1, self.retry_count + 1):
            try:
                order_params = {
                    "symbol": symbol,
                    "type": self.order_type,
                    "side": side.upper(),
                    "amount": quantity,
                }

                if price and self.order_type == "limit":
                    order_params["price"] = str(price)

                # Use 'quantity' for Binance CCXT compat
                result = self.client.create_order(
                    symbol=symbol,
                    type=self.order_type.upper(),
                    side=side.upper(),
                    amount=quantity,
                    price=str(price) if price else None,
                )

                logger.info(
                    "[Order] %s %s %.4f @ %.2f (id=%s, status=%s)",
                    symbol, side, quantity, price or 0,
                    result.get("id", "N/A"), result.get("status", "N/A"),
                )

                # Place OCO stop-loss and take-profit if requested
                if stop_loss:
                    self._place_stop(symbol, side, quantity, stop_loss)
                if take_profit:
                    self._place_take_profit(symbol, side, quantity, take_profit)

                return OrderResult(
                    success=True, order_id=str(result.get("id", "")),
                    symbol=symbol, side=side.upper(),
                    quantity=quantity, price=price or 0,
                    status=result.get("status", "FILLED"),
                )

            except Exception as e:
                last_error = str(e)
                logger.warning(
                    "[Order] Attempt %d/%d failed for %s %s: %s",
                    attempt, self.retry_count, symbol, side, last_error,
                )
                if attempt < self.retry_count:
                    time.sleep(self.retry_delay)

        return OrderResult(
            success=False, order_id="", symbol=symbol, side=side.upper(),
            quantity=quantity, price=price or 0, status="FAILED", error=last_error,
        )

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an existing open order."""
        try:
            self.client.cancel_order(order_id)
            logger.info("[Order] Cancelled %s", order_id)
            return True
        except Exception as e:
            logger.error("[Order] Cancel failed %s: %s", order_id, e)
            return False

    def _place_stop(self, symbol: str, side: str, qty: float, stop_price: float):
        """Place a stop-loss order."""
        try:
            close_side = "SELL" if side.upper() == "BUY" else "BUY"
            self.client.create_order(
                symbol=symbol, type="STOP_LOSS_LIMIT", side=close_side,
                amount=qty, price=str(stop_price * 0.998),
                params={"stopPrice": str(stop_price), "timeInForce": "GTC"},
            )
            logger.info("[Order] Stop-loss set at %.2f for %s", stop_price, symbol)
        except Exception as e:
            logger.error("[Order] Stop-loss placement failed: %s", e)

    def _place_take_profit(self, symbol: str, side: str, qty: float, tp_price: float):
        """Place a take-profit order."""
        try:
            close_side = "SELL" if side.upper() == "BUY" else "BUY"
            self.client.create_order(
                symbol=symbol, type="LIMIT", side=close_side,
                amount=qty, price=str(tp_price * 0.999),
                params={"timeInForce": "GTC"},
            )
            logger.info("[Order] Take-profit set at %.2f for %s", tp_price, symbol)
        except Exception as e:
            logger.error("[Order] Take-profit placement failed: %s", e)
