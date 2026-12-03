"""Risk management module — position sizing, drawdown checks, safety gates."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    allow: bool
    action: str           # "ENTRY", "EXIT", "REDUCE", "HOLD"
    position_size_pct: float  # of portfolio
    stop_loss: float | None
    take_profit: float | None
    reason: str


class RiskManager:
    """All pre-trade and intra-trade risk checks."""

    def __init__(self, config: dict):
        rc = config.get("risk", {})
        self.max_position_pct = rc.get("max_position_pct", 0.10)
        self.max_total_exposure = rc.get("max_total_exposure", 0.50)
        self.max_drawdown_pct = rc.get("max_drawdown_pct", 0.15)
        self.stop_loss_pct = rc.get("stop_loss_pct", 0.03)
        self.take_profit_pct = rc.get("take_profit_pct", 0.06)
        self.trailing_stop_pct = rc.get("trailing_stop_pct", 0.02)
        self.max_open_positions = rc.get("max_open_positions", 5)
        self.min_confidence = rc.get("min_confidence_for_entry", 0.65)
        self.risk_reward = rc.get("risk_reward_ratio", 2.0)
        self.sizing_method = rc.get("position_sizing", "Kelly")

        # Track state
        self._peak_equity: float = 0.0
        self._open_positions: int = 0
        self._current_drawdown: float = 0.0

    def check_entry(
        self,
        confidence: float,
        current_price: float,
        current_equity: float,
        peak_equity: float,
    ) -> RiskDecision:
        """Pre-trade entry gate."""
        if confidence < self.min_confidence:
            return RiskDecision(
                allow=False, action="HOLD", position_size_pct=0,
                stop_loss=None, take_profit=None,
                reason=f"Confidence {confidence:.2f} < threshold {self.min_confidence}",
            )

        if self._open_positions >= self.max_open_positions:
            return RiskDecision(
                allow=False, action="HOLD", position_size_pct=0,
                stop_loss=None, take_profit=None,
                reason=f"Max positions reached ({self.max_open_positions})",
            )

        # Drawdown gate
        if peak_equity > 0:
            drawdown = (peak_equity - current_equity) / peak_equity
            self._current_drawdown = drawdown
            if drawdown >= self.max_drawdown_pct:
                return RiskDecision(
                    allow=False, action="HOLD", position_size_pct=0,
                    stop_loss=None, take_profit=None,
                    reason=f"Drawdown {drawdown:.1%} exceeds limit {self.max_drawdown_pct:.1%}",
                )

        # Calculate size
        size = self._calculate_size(current_equity, current_price)
        sl = current_price * (1 - self.stop_loss_pct) if size > 0 else None
        tp = current_price * (1 + self.take_profit_pct) if size > 0 else None

        return RiskDecision(
            allow=True, action="ENTRY", position_size_pct=size,
            stop_loss=sl, take_profit=tp,
            reason=f"Risk check passed. Size={size:.2%}, SL={sl:.2f}, TP={tp:.2f}",
        )

    def check_trailing_stop(
        self, current_price: float, entry_price: float, high_watermark: float,
    ) -> RiskDecision:
        """Check if trailing stop has been hit."""
        if self.trailing_stop_pct <= 0:
            return RiskDecision(False, "HOLD", 0, None, None, "Trailing disabled")

        from_peak = (high_watermark - current_price) / high_watermark
        if from_peak >= self.trailing_stop_pct:
            return RiskDecision(
                allow=False, action="EXIT", position_size_pct=1.0,
                stop_loss=current_price, take_profit=None,
                reason=f"Trailing stop hit at {current_price:.2f} (drawdown {from_peak:.2%})",
            )
        return RiskDecision(False, "HOLD", 0, None, None, "Below trailing threshold")

    def _calculate_size(self, equity: float, price: float) -> float:
        """Position sizing based on configured method."""
        if self.sizing_method == "Kelly":
            # Approximate Kelly: f = p - (1-p)/R  where R = risk_reward_ratio
            p = 0.5 + 0.3  # biased estimate
            kelly = min((p / self.risk_reward) - ((1 - p) / self.risk_reward), 0.25)
            size = max(kelly * self.max_position_pct * 4, 0.01)
        else:
            size = self.max_position_pct

        return min(size, self.max_position_pct)
