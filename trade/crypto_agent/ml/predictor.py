"""Machine learning prediction module for crypto price direction."""

from __future__ import annotations

import logging
import time as _time
from typing import Any, Optional

logger = logging.getLogger(__name__)


class MLPredictor:
    """Feature engineering + light GBM/XGBoost-style predictor."""

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", True)
        self.model_type = config.get("model_type", "lgbm")
        self.lookback_days = config.get("lookback_days", 60)
        self.features_list = config.get("features", [])
        self.retrain_interval = config.get("retrain_interval_hours", 6)
        self.model: Any = None
        self.feature_names: list[str] = []
        self.last_train: Optional[float] = None

    def create_features(self, candles: list[dict]) -> "pandas.DataFrame":
        """Create features from candle data. Returns DataFrame."""
        import pandas as pd
        import numpy as np

        df = pd.DataFrame(candles)
        df["returns"] = df["close"].pct_change()
        df["log_returns"] = np.log(df["close"] / df["close"].shift(1))

        # Momentum features at multiple horizons (assuming 1m candles)
        for w in [1, 4, 12, 24]:
            col = f"momentum_{w}h"
            df[col] = df["close"] / df["close"].shift(w * 60) - 1

        # Volatility rolling window
        df["volatility_24h"] = df["returns"].rolling(24).std()

        # Volume ratio
        df["volume_sma20"] = df["volume"].rolling(20).mean()
        df["volume_ratio"] = df["volume"] / df["volume_sma20"].replace(0, 1e-9)

        # Distance from EMA
        for p in [9, 21, 50]:
            ema_col = f"ema_{p}"
            dist_col = f"dist_ema{p}"
            df[ema_col] = df["close"].ewm(span=p).mean()
            df[dist_col] = (df["close"] - df[ema_col]) / df[ema_col].replace(0, 1e-9)

        # RSI proxy
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, 1e-9)
        df["rsi_proxy"] = 100 - (100 / (1 + rs))

        # Target: next candle direction
        df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)

        df = df.dropna()
        exclude = {"timestamp", "dt", "open", "high", "low", "close", "volume", "target"}
        self.feature_names = [c for c in df.columns if c not in exclude]
        return df

    def predict(self, df: "pandas.DataFrame") -> tuple[float, float]:
        """Predict direction (0/1) and confidence. Returns (pred, confidence)."""
        if not self.enabled or self.model is None:
            return 0.5, 0.3

        try:
            X = df[self.feature_names]
            pred = self.model.predict_proba(X.iloc[-1:])
            proba = pred[0][1] if len(pred.shape) > 1 else pred[0]
            return int(proba >= 0.5), float(max(proba, 1 - proba))
        except Exception as e:
            logger.warning("Prediction failed: %s", e)
            return 0.5, 0.3

    def train(self, df: "pandas.DataFrame") -> None:
        """Train the model on historical features."""
        if not self.enabled or len(df) < 100:
            return

        try:
            X = df[self.feature_names]
            y = df["target"]

            if self.model_type == "lgbm":
                import lightgbm as lgb
                self.model = lgb.LGBMClassifier(
                    n_estimators=200, max_depth=6, learning_rate=0.05,
                    num_leaves=31, min_child_samples=10, random_state=42,
                )
            elif self.model_type == "xgboost":
                import xgboost as xgb
                self.model = xgb.XGBClassifier(
                    n_estimators=200, max_depth=6, learning_rate=0.05,
                    random_state=42, use_label_encoder=False, eval_metric="logloss",
                )
            else:
                from sklearn.linear_model import LogisticRegression
                self.model = LogisticRegression(random_state=42, max_iter=1000)

            self.model.fit(X, y)
            accuracy = self.model.score(X, y)
            logger.info("Model trained (%s), train accuracy: %.3f", self.model_type, accuracy)
            self.last_train = _time.time()

        except ImportError as e:
            logger.warning(
                "Training skipped (missing lib): %s. pip install lightgbm xgboost scikit-learn", e
            )
        except Exception as e:
            logger.error("Training error: %s", e)
