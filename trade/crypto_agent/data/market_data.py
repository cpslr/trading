"""Market data provider — unified interface for exchange data."""

from __future__ import annotations

import ccxt
import time
import logging
from datetime import datetime
from typing import Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Candle:
    """OHLCV candle data."""
    timestamp: int          # Unix ms
    dt: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketData:
    """Fetches market data from a CCXT exchange."""

    def __init__(self, config: dict):
        self.config = config
        self.exchange_config = config["exchange"]
        self.client = ccxt.binance({
            "apiKey": self.exchange_config.get("api_key", ""),
            "secret": self.exchange_config.get("secret", ""),
            "enableRateLimit": True,
            "options": {"defaultType": "spot"},
        })
        if self.exchange_config.get("sandbox", True):
            self.client.set_sandbox_mode(True)

    # ------------------------------------------------------------------
    # Public helpers (no auth needed)
    # ------------------------------------------------------------------

    def fetch_ohlcv(
        self, symbol: str, timeframe: str = "1h", limit: int = 200,
    ) -> list[Candle]:
        """Return recent OHLCV candles for *symbol*."""
        raw = self.client.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        return [
            Candle(
                timestamp=c[0],
                dt=datetime.fromtimestamp(c[0] / 1000),
                open=c[1], high=c[2], low=c[3], close=c[4], volume=c[5],
            )
            for c in raw
        ]

    def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        """Return ticker snapshot."""
        return self.client.fetch_ticker(symbol)

    def fetch_order_book(self, symbol: str, limit: int = 20) -> dict[str, list[float]]:
        """Return bid/ask book with price levels."""
        book = self.client.fetch_order_book(symbol, limit=limit)
        return {
            "bids": [b[0] for b in book["bids"]],
            "asks": [a[0] for a in book["asks"]],
        }

    def fetch_balances(self) -> dict[str, float]:
        """Return available balances per asset."""
        raw = self.client.fetch_balance()
        return {
            asset: bal["free"]
            for asset, bal in raw.items()
            if isinstance(bal, dict) and bal.get("free", 0) > 0
        }

    # ------------------------------------------------------------------
    # Symbol helpers
    # ------------------------------------------------------------------

    def get_markets(self) -> list[str]:
        """Return all supported market symbols."""
        self.client.load_markets()
        return [m for m in self.client.symbols if m.endswith("/USDT")]

    def candles_to_df(self, symbol: str, timeframe: str = "1h", limit: int = 200):
        """Convenience alias returning a list[Candle] — caller can convert to pandas."""
        return self.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
