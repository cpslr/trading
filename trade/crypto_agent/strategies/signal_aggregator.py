"""Multi-signal voting engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ..analysis.technical import Signal

logger = logging.getLogger(__name__)


@dataclass
class CompositeSignal:
    """Aggregated trading signal."""
    symbol: str
    direction: str          # BUY or SELL
    confidence: float       # 0-1
    signals: list[dict] = field(default_factory=list)

    @property
    def strength_label(self) -> str:
        if self.confidence >= 0.8:
            return "STRONG"
        elif self.confidence >= 0.6:
            return "MODERATE"
        return "WEAK"


class SignalAggregator:
    """Combine technical + ML signals into a composite decision."""

    def __init__(self, config: dict):
        sc = config.get("signals", {})
        self.min_confidence = sc.get("min_confidence", 0.6)
        self.vote_threshold = sc.get("vote_threshold", 3)
        self.weights = sc.get("signal_weights", {
            "rsi": 0.2, "macd": 0.2, "bollinger": 0.15,
            "ema_crossover": 0.15, "volume": 0.1, "ml_prediction": 0.2,
        })

    def aggregate(
        self,
        symbol: str,
        tech_signals: list[Signal],
        ml_pred: int,       # 1=bullish, 0=bearish
        ml_confidence: float,
    ) -> CompositeSignal:
        """Combine all signals."""
        weighted_sum = 0.0
        weight_total = 0.0
        signal_info = []

        for sig in tech_signals:
            key = sig.name.lower().replace("_", "").replace("crossover", "cross")
            w = self.weights.get(key, 0.1)
            weighted_sum += sig.normalized * w
            weight_total += w
            signal_info.append({
                "name": sig.name,
                "direction": sig.direction,
                "strength": round(sig.strength, 3),
                "normalized": round(sig.normalized, 3),
                "weight": w,
            })

        if ml_pred == 1:
            weighted_sum += ml_confidence * self.weights.get("ml_prediction", 0.2)
            weight_total += self.weights.get("ml_prediction", 0.2)
            signal_info.append({
                "name": "ML_Prediction",
                "direction": "BUY" if ml_pred == 1 else "SELL",
                "strength": round(ml_confidence, 3),
                "weight": self.weights.get("ml_prediction", 0.2),
            })

        # Normalize
        if weight_total > 0:
            composite = weighted_sum / weight_total
        else:
            composite = 0.0

        direction = "BUY" if composite >= 0 else "SELL"
        confidence = abs(composite)

        logger.info(
            "[Signal] %s -> %s (conf=%.2f, weighted=%+.4f)",
            symbol, direction, confidence, composite,
        )
        return CompositeSignal(
            symbol=symbol,
            direction=direction,
            confidence=confidence,
            signals=signal_info,
        )
