"""Quick smoke test for TechnicalAnalysisEngine."""

from __future__ import annotations

import random, sys
from pathlib import Path

# Ensure package path (project root)
root = Path(__file__).resolve().parents[2]  # _validate_engine.py -> analysis -> crypto_agent -> project root
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from crypto_agent.analysis.technical import TechnicalAnalysisEngine, create_engine


def _sample_df(symbol: str = "BTCUSDT", n: int = 100):
    """Create a fake OHLCV DataFrame from pure Python lists."""
    close = [100 + sum(random.uniform(-2, 3) for _ in range(i)) for i in range(n)]
    return {
        "open": [c - random.uniform(0.5, 2) for c in close],
        "high": [c + random.uniform(0.5, 3) for c in close],
        "low": [c - random.uniform(0.5, 3) for c in close],
        "close": close,
        "volume": [random.uniform(1e6, 5e6) for _ in range(n)],
    }


def test_instantiate():
    engine = TechnicalAnalysisEngine()
    assert engine.cfg["rsi_period"] == 14
    print("[OK] instantiate")


def test_create_engine():
    engine = create_engine(rsi_period=21)
    assert engine.cfg["rsi_period"] == 21
    print("[OK] create_engine factory")


def test_generate_features_pandas_compat():
    engine = TechnicalAnalysisEngine()
    df = _sample_df("ETHUSDT", n=80)
    signals, features = engine.generate_features(df, "ETHUSDT")

    assert isinstance(signals, list) and len(signals) > 0
    assert all(hasattr(s, "name") for s in signals)
    names = {s.name for s in signals}
    assert {"rsi", "macd", "bollinger", "atr", "ema_crossover"} <= names

    assert isinstance(features, dict)
    expected_keys = {"ETHUSDT.rsi", "ETHUSDT.rsi_norm", "ETHUSDT.macd_hist",
                     "ETHUSDT.macd_norm", "ETHUSDT.bb_upper", "ETHUSDT.bb_lower",
                     "ETHUSDT.bb_norm", "ETHUSDT.atr", "ETHUSDT.ema_fast",
                     "ETHUSDT.ema_slow", "ETHUSDT.ema_spread", "ETHUSDT.vol_factor"}
    assert expected_keys <= set(features.keys())

    print("[OK] generate_features (pandas-compat)")


def test_signals_have_required_fields():
    engine = TechnicalAnalysisEngine()
    df = _sample_df("SOLUSDT")
    signals, _ = engine.generate_features(df, "SOLUSDT")
    for s in signals:
        assert s.name is not None
        assert isinstance(s.value, float)
        assert -1.0 <= s.normalized <= 1.0 + 1e-6  # small overflow ok
        assert 0.0 <= s.strength <= 1.0
        assert s.direction in ("BUY", "SELL", "NEUTRAL")
    print("[OK] signals validated")


if __name__ == "__main__":
    random.seed(42)
    test_instantiate()
    test_create_engine()
    test_generate_features_pandas_compat()
    test_signals_have_required_fields()
    print("\n=== All tests passed ===")
