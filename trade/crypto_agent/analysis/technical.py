"""Technical analysis indicators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class Signal:
    """Single signal from one indicator."""
    name: str
    value: float        # raw indicator value
    normalized: float   # -1.0 ... 1.0 (bias)
    strength: float     # 0.0 ... 1.0 confidence
    direction: str      # "BUY", "SELL", or "NEUTRAL"


def sma(values: list[float], period: int) -> list[float]:
    result: list[float] = []
    for i in range(len(values)):
        if i < period - 1:
            result.append(float("nan"))
        else:
            result.append(sum(values[i - period + 1 : i + 1]) / period)
    return result


def ema(values: list[float], period: int) -> list[float]:
    result = [values[0]]
    k = 2 / (period + 1)
    for i in range(1, len(values)):
        result.append(values[i] * k + result[-1] * (1 - k))
    return result


def rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [d for d in deltas if d > 0] or [0]
    losses = [-d for d in deltas if d < 0] or [0]
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd(closes: list[float], fast: int = 12, slow: int = 26, signal_p: int = 9):
    if len(closes) < slow + signal_p:
        return (0, 0, 0)
    fast_ema = ema(closes[-slow - signal_p:], fast)
    slow_ema = ema(closes[-slow - signal_p:], slow)
    macd_line = [f - s for f, s in zip(fast_ema, slow_ema)]
    signal_line = ema(macd_line, signal_p)
    hist = [m - s for m, s in zip(macd_line, signal_line)]
    return macd_line[-1], signal_line[-1], hist[-1]


def bollinger_bands(closes: list[float], period: int = 20, std_dev: float = 2.0) -> dict[str, float]:
    if len(closes) < period:
        return {"upper": 0, "middle": 0, "lower": 0}
    window = closes[-period:]
    mid = sum(window) / period
    std = math.sqrt(sum((x - mid) ** 2 for x in window) / period)
    return {"upper": mid + std_dev * std, "middle": mid, "lower": mid - std_dev * std}


def atr(candles: list[dict], period: int = 14) -> float:
    if len(candles) < 2:
        return 0.0
    true_ranges: list[float] = []
    for i in range(1, min(len(candles), period + 1)):
        high = candles[i]["high"]
        low = candles[i]["low"]
        prev_close = candles[i - 1]["close"]
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        true_ranges.append(tr)
    return sum(true_ranges) / len(true_ranges) if true_ranges else 0.0


def normalize_rsi(rsi_val: float) -> tuple[float, str]:
    norm = (50 - rsi_val) / 50.0
    if rsi_val < 30:
        return min(norm * 1.5, 1.0), "BUY"
    elif rsi_val > 70:
        return max(norm * 1.5, -1.0), "SELL"
    return norm, "NEUTRAL"


def normalize_macd(histogram: float) -> tuple[float, str]:
    norm = max(-1, min(1, histogram * 5))
    direction = "BUY" if histogram > 0 else ("SELL" if histogram < 0 else "NEUTRAL")
    return norm, direction


def normalize_bollinger(close: float, bands: dict[str, float]) -> tuple[float, str]:
    spread = bands["upper"] - bands["lower"]
    if spread == 0:
        return 0.0, "NEUTRAL"
    pos = (close - bands["lower"]) / spread
    if pos < 0.1:
        return 0.8, "BUY"
    elif pos > 0.9:
        return -0.8, "SELL"
    return (pos - 0.5) * 2, "NEUTRAL"


def normalize_ema(efa: float, eslo: float) -> tuple[float, str]:
    diff_pct = (efa - eslo) / eslo if eslo != 0 else 0
    strength = min(abs(diff_pct) * 500, 1.0)
    direction = "BUY" if diff_pct > 0 else ("SELL" if diff_pct < 0 else "NEUTRAL")
    return diff_pct * 500 if abs(diff_pct) * 500 <= 1 else (strength if direction == "BUY" else -strength), direction


class TechnicalAnalysisEngine:
    """Compute technical indicators on an OHLCV DataFrame and return both
    structured Signal objects and a flat feature dict for the ML predictor.

    API contract (used by orchestrator.py line 124):
        tech_signals, features = engine.generate_features(df, symbol) -> (list[Signal], dict)
    """

    def __init__(
        self,
        rsi_period: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal_p: int = 9,
        bb_period: int = 20,
        bb_std: float = 2.0,
        atr_period: int = 14,
        ema_fast: int = 9,
        ema_slow: int = 21,
    ) -> None:
        self.cfg: dict[str, Any] = {
            "rsi_period": rsi_period,
            "macd_fast": macd_fast,
            "macd_slow": macd_slow,
            "macd_signal": macd_signal_p,
            "bb_period": bb_period,
            "bb_std": bb_std,
            "atr_period": atr_period,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
        }

    def generate_features(
        self,
        df: Any,
        symbol: str,
    ) -> tuple[list[Signal], dict[str, float]]:
        closes = df["close"].tolist() if hasattr(df, "to_numpy") else list(df.get("close", []))
        highs = df["high"].tolist() if hasattr(df, "to_numpy") else list(df.get("high", []))
        lows = df["low"].tolist() if hasattr(df, "to_numpy") else list(df.get("low", []))
        volumes = df["volume"].tolist() if hasattr(df, "to_numpy") else list(df.get("volume", []))

        candles: list[dict] = [{"high": highs[i], "low": lows[i], "close": closes[i]} for i in range(len(closes))]
        last_candles = candles[-35:]
        last_closes = closes[-20:]
        signals: list[Signal] = []
        features: dict[str, float] = {}

        # RSI
        rsi_val = rsi(closes, self.cfg["rsi_period"])
        rsi_norm, rsi_dir = normalize_rsi(rsi_val)
        signals.append(Signal(name="rsi", value=round(rsi_val, 4), normalized=round(rsi_norm, 4), strength=0.85, direction=rsi_dir))
        features[f"{symbol}.rsi"] = rsi_val
        features[f"{symbol}.rsi_norm"] = round(rsi_norm, 4)

        # MACD
        macd_line, sig_line, hist = macd(closes, self.cfg["macd_fast"], self.cfg["macd_slow"], self.cfg["macd_signal"])
        macd_norm, macd_dir = normalize_macd(hist)
        signals.append(Signal(name="macd", value=round(hist, 6), normalized=round(macd_norm, 4), strength=0.75, direction=macd_dir))
        features[f"{symbol}.macd_hist"] = round(hist, 6)
        features[f"{symbol}.macd_norm"] = round(macd_norm, 4)

        # Bollinger Bands
        bands = bollinger_bands(last_closes, self.cfg["bb_period"], self.cfg["bb_std"])
        bb_pos, bb_dir = normalize_bollinger(closes[-1], bands)
        signals.append(Signal(name="bollinger", value=bands["upper"], normalized=round(bb_pos, 4), strength=0.70, direction=bb_dir))
        features[f"{symbol}.bb_upper"] = round(bands["upper"], 4)
        features[f"{symbol}.bb_lower"] = round(bands["lower"], 4)
        features[f"{symbol}.bb_norm"] = round(bb_pos, 4)

        # ATR
        atr_val = atr(last_candles, self.cfg["atr_period"])
        signals.append(Signal(name="atr", value=round(atr_val, 4), normalized=0.0, strength=1.0, direction="NEUTRAL"))
        features[f"{symbol}.atr"] = round(atr_val, 4)

        # EMA crossover
        ema_fast_vals = ema(closes, self.cfg["ema_fast"])
        ema_slow_vals = ema(closes, self.cfg["ema_slow"])
        efa = ema_fast_vals[-1] if ema_fast_vals else closes[-1]
        eslo = ema_slow_vals[-1] if ema_slow_vals else closes[-1]
        ema_norm, ema_dir = normalize_ema(efa, eslo)
        signals.append(Signal(name="ema_crossover", value=round(efa - eslo, 4), normalized=round(ema_norm, 4), strength=0.80, direction=ema_dir))
        features[f"{symbol}.ema_fast"] = round(efa, 4)
        features[f"{symbol}.ema_slow"] = round(eslo, 4)
        features[f"{symbol}.ema_spread"] = round(efa - eslo, 4)

        # Volume factor
        avg_vol = sum(volumes[-20:]) / min(20, len(volumes)) if len(volumes) >= 10 else 0
        vol_factor = volumes[-1] / avg_vol if avg_vol > 0 else 1.0
        features[f"{symbol}.vol_factor"] = round(vol_factor, 4)

        return signals, features


def create_engine(**kwargs: Any) -> TechnicalAnalysisEngine:
    return TechnicalAnalysisEngine(**kwargs)
