"""Main trading orchestrator – wires core subsystems and drives the pipeline."""

from __future__ import annotations

import asyncio
import math
import time
from decimal import Decimal
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from crypto_agent.analysis.technical import TechnicalAnalysisEngine
from crypto_agent.config import config
from crypto_agent.data.market_data import MarketDataFetcher
from crypto_agent.execution.engine import ExecutionEngine
from crypto_agent.ml.predictor import MLPredictor
from crypto_agent.risk.manager import RiskManager
from crypto_agent.strategies.signal_aggregator import SignalAggregator

# ---------------------------------------------------------------------------
# Data transfer objects
# ---------------------------------------------------------------------------


@dataclass
class TradeSignal:
    """Unified signal emitted by the aggregation stage."""

    symbol: str
    direction: str  # "BUY" or "SELL"
    confidence: float
    strength: float
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BacktestResult:
    """Cumulative results for one backtesting run."""

    symbol: str
    initial_capital: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    sharpe_ratio: float
    trades_log: List[Dict[str, Any]] = field(default_factory=list)



# ---------------------------------------------------------------------------
# Orchestration engine
# ---------------------------------------------------------------------------


class Orchestrator:
    """Central pipeline coordinator.

    Data flow per tick::

        market_data fetch → technical features → ML prediction →
        signal aggregation → risk gating → order routing
    """

    def __init__(
        self,
        market: MarketDataFetcher,
        technical: TechnicalAnalysisEngine,
        predictor: MLPredictor,
        aggregator: SignalAggregator,
        risk: RiskManager,
        executor: ExecutionEngine,
    ) -> None:
        self.market = market
        self.technical = technical
        self.predictor = predictor
        self.aggregator = aggregator
        self.risk = risk
        self.executor = executor

        # Live trading state (mutable across calls)
        self._running: bool = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Initialise subsystems and open connections."""
        self._running = True
        self.market.connect()
        self.executor.start()
        self.predictor.load_models()

    def stop(self) -> None:
        """Gracefully shut down subsystems."""
        self._running = False
        self.market.disconnect()
        self.executor.stop()

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    async def run_pipeline(self, symbol: str) -> Optional[TradeSignal]:
        """Execute the full analysis → decision pipeline for one symbol."""
        if not self._running:
            raise RuntimeError("Orchestrator is not running. Call start() first.")

        # 1. Fetch market data
        df = await self.market.fetch_ohlcv(symbol)
        if df is None or len(df) < 200:
            return None

        # 2. Generate technical features
        tech_signals, features = self.technical.generate_features(df, symbol)
        if not features:
            return None

        # 3. ML prediction
        ml_pred = await self.predictor.predict(features)

        # 4. Aggregate signals (weighted voting)
        signal = self.aggregator.aggregate(tech_signals, ml_pred)
        if signal is None:
            return None

        # 5. Risk gate
        risk_check = await self.risk.check_entry(signal, df)
        if not risk_check.approved:
            self._log("RISK_GATE", symbol, {"reason": risk_check.reason})
            return None

        # 6. Route order
        order_result = await self.executor.submit_order(risk_check, signal)
        self._log("ORDER", symbol, order_result.summary())
        return signal

    def _log(self, tag: str, symbol: str, data: Any) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        print(f"[{ts}] [{tag}] {symbol}: {data}")

@dataclass
class BacktestTradeLog:
    symbol: str
    entry_price: float
    exit_price: float = 0.0
    direction: str = "LONG"
    quantity: float = 0.0
    pnl: float = 0.0
    fee: float = 0.0
    return_pct: float = 0.0
    entry_ts: float = 0.0
    exit_ts: float = 0.0


class TradingOrchestrator:
    """Backtesting-capable orchestrator — simulates realistic friction."""

    def __init__(
        self,
        engine: MarketDataEngine | None = None,
        feature_engine: FeatureEngine | None = None,
        signal_aggregator: SignalAggregator | None = None,
        risk_manager: RiskManager | None = None,
        executor: ExecutionEngine | None = None,
    ) -> None:
        self.engine = engine or MarketDataEngine()
        self.feature_engine = feature_engine or FeatureEngine()
        self.signal_aggregator = signal_aggregator or SignalAggregator()
        self.risk_manager = risk_manager or RiskManager()
        self.executor = executor or ExecutionEngine()

    # ------------------------------------------------------------------
    # Simulation helpers
    # ------------------------------------------------------------------

    def _calc_qty(self, price: float, confidence: float) -> float:
        if not price:
            return 0.0
        risk_capital = self.equity * 0.01 * max(confidence, 0.2)
        return risk_capital / price

    def _simulate_entry(self, symbol: str, df: pd.DataFrame, ts: float,
                        direction: str, confidence: float) -> dict | None:
        if len(df) < 2:
            return None
        close = float(df["close"].iloc[-1])
        atr = self.feature_engine._atr_safe(df) if hasattr(self.feature_engine, "_atr_safe") else close * 0.02
        sl_dist = max(atr * 1.5, close * 0.01)

        if direction == "LONG":
            stop_loss = close - sl_dist
            take_profit = close + sl_dist * 1.5
        else:
            stop_loss = close + sl_dist
            take_profit = close - sl_dist * 1.5

        qty = self._calc_qty(close, confidence)
        if qty <= 0:
            return None

        return {
            "symbol": symbol,
            "entry_price": close,
            "quantity": qty,
            "direction": direction,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "confidence": confidence,
            "timestamp": ts,
        }

    def _simulate_exit(self, entry: dict, df: pd.DataFrame, ts: float) -> dict | None:
        if len(df) < 2 or not entry.get("entry_price") or entry["quantity"] <= 0:
            return None

        close = float(df["close"].iloc[-1])
        qty = entry["quantity"]
        direction = entry.get("direction", "LONG")
        sl = entry.get("stop_loss")
        tp = entry.get("take_profit")

        hit_sl = False
        hit_tp = False
        hit_trailing = False

        if direction == "LONG":
            if sl and close <= sl:
                exit_price = sl
                hit_sl = True
            elif tp and close >= tp:
                exit_price = tp
                hit_tp = True
            else:
                entry_price = entry["entry_price"]
                trailing_pct = 0.5 * (1 - max(entry.get("confidence", 0.5), 0.5))
                trail_stop = entry_price * (1 + trailing_pct)
                if close <= trail_stop:
                    exit_price = close
                    hit_trailing = True
                else:
                    return None
        else:
            if sl and close >= sl:
                exit_price = sl
                hit_sl = True
            elif tp and close <= tp:
                exit_price = tp
                hit_tp = True
            else:
                entry_price = entry["entry_price"]
                trailing_pct = 0.5 * (1 - max(entry.get("confidence", 0.5), 0.5))
                trail_stop = entry_price * (1 - trailing_pct)
                if close >= trail_stop:
                    exit_price = close
                    hit_trailing = True
                else:
                    return None

        if direction == "LONG":
            pnl = qty * (exit_price - entry["entry_price"])
        else:
            pnl = qty * (entry["entry_price"] - exit_price)

        fee_rate = 0.001 if pnl < 0 else 0.00075
        fee = abs(pnl) * fee_rate
        pnl_after = pnl - fee
        total_return = pnl_after / entry["equity"] if entry.get("equity") else 0.0

        return {
            "symbol": entry["symbol"],
            "entry_price": entry["entry_price"],
            "exit_price": exit_price,
            "quantity": qty,
            "direction": direction,
            "pnl": pnl_after,
            "fee": fee,
            "return_pct": total_return,
            "timestamp": ts,
            "equity_after": entry.get("equity", self.equity),
            "trigger_reason": ("SL" if hit_sl else ("TP" if hit_tp else "Trailing")) if (hit_sl or hit_tp or hit_trailing) else "Manual",
        }


    # ------------------------------------------------------------------
    # Backtesting entry point
    # ------------------------------------------------------------------

    def run_backtest(
        self,
        config: _BacktestConfig,
        equity: float = 100_000.0,
    ) -> dict:
        """Walk the OHLCV DataFrame bar-by-bar and simulate positions."""
        eq = equity
        trades: list[dict] = []
        entry_map: dict[str, dict | None] = {sym: None for sym in config.symbols}

        # Pre-compute features once if possible
        feat_df = self.feature_engine.compute(config.symbols[0], config.df) if hasattr(self, "_feat_cache") and self._feat_cache is not None else None

        for i in range(60, len(config.df)):
            window = config.df[max(0, i - 200):i].copy()
            window = window.reset_index(drop=True)
            ts = float(window.index[-1]) if hasattr(window.index[-1], "timestamp") else float(i)

            # --- Feature refresh ---
            for sym in config.symbols:
                f = self.feature_engine.compute(sym, window)
                feat_df = f

            # --- Signal aggregation (pass cached df directly) ---
            signals = {}
            for sym in config.symbols:
                sa = self.signal_aggregator.aggregate(window, feat_df, "ALL")
                agg_score = sa.get("weighted_score", 0.0) if isinstance(sa, dict) else 0.0
                if agg_score is None or pd.isna(agg_score):
                    continue
                risk_ok = self.risk_manager.check_entry(sym, window, eq)
                if not risk_ok:
                    continue

                confidence = abs(agg_score)
                if confidence < 0.3:
                    continue

                direction = "LONG" if agg_score > 0 else "SHORT"

                if entry_map[sym] is None:
                    entry = self._simulate_entry(sym, window, ts, direction, confidence)
                    if entry:
                        eq -= abs(entry.get("entry_price", 0)) * entry["quantity"] * 0.001  # fee
                        entry["equity"] = eq
                        entry_map[sym] = entry
                else:
                    exit_result = self._simulate_exit(entry_map[sym], window, ts)
                    if exit_result:
                        trades.append(exit_result)
                        eq += exit_result.get("equity_after", eq) * exit_result["return_pct"] + exit_result["pnl"]
                        entry_map[sym] = None

        # Close remaining open entries
        for sym, ent in entry_map.items():
            if ent:
                last_bar = config.df.iloc[-1:]
                x = self._simulate_exit(ent, last_bar, float(config.df.index[-1]) if hasattr(config.df.index[-1], "timestamp") else 0.0)
                if x:
                    trades.append(x)

        return self._build_result(trades, eq, config.equity)


    def _build_result(self, trades: list[dict], final_eq: float, initial_eq: float) -> dict:
        pnl = [t.get("pnl", 0) for t in trades]
        returns = [t.get("return_pct", 0) for t in trades]

        equity_curve = []
        eq = initial_eq
        for t in trades:
            eq += t.get("pnl", 0) - abs(t.get("fee", 0))
            equity_curve.append(eq)

        peak = [max(equity_curve[:i + 1]) for i in range(len(equity_curve))] if equity_curve else []
        drawdowns = [(pe - eq) / pe for pe, eq in zip(peak, equity_curve)] if peak and equity_curve else [0.0]
        max_dd = abs(min(drawdowns)) if drawdowns else 0.0

        trading_days = 252 * (len(equity_curve) / max(len(config.symbols), 1)) if "config" in dir() and hasattr(config, "symbols") else len(trades)
        ann_factor = 252 ** 0.5

        daily_returns = []
        for i in range(1, len(equity_curve)):
            r = (equity_curve[i] - equity_curve[i - 1]) / equity_curve[i - 1] if equity_curve[i - 1] else 0.0
            daily_returns.append(r)

        mean_ret = float(np.mean(daily_returns)) if daily_returns else 0.0
        std_ret = float(np.std(daily_returns, ddof=1)) if len(daily_returns) > 1 else 1.0
        sharpe = (mean_ret / std_ret * ann_factor) if std_ret else 0.0

        win_trades = [t for t in trades if t.get("pnl", 0) > 0]
        loss_trades = [t for t in trades if t.get("pnl", 0) <= 0]
        avg_win = float(np.mean([t["pnl"] for t in win_trades])) if win_trades else 0.0
        avg_loss = float(np.mean([abs(t["pnl"]) for t in loss_trades])) if loss_trades else 1e-9

        return {
            "summary": {
                "total_trades": len(trades),
                "win_rate": len(win_trades) / max(len(trades), 1),
                "avg_win": avg_win,
                "avg_loss": avg_loss,
                "profit_factor": (sum(t["pnl"] for t in win_trades) if win_trades else 0) / abs(sum(t.get("pnl", 0) for t in loss_trades)) if loss_trades and sum(t.get("pnl", 0) for t in loss_trades) != 0 else float("inf") if win_trades else 0.0,
                "max_drawdown": max_dd,
                "sharpe_ratio": sharpe,
                "annualized_sharpe": sharpe,
                "initial_equity": initial_eq,
                "final_equity": final_eq,
            },
            "trades": trades,
            "equity_curve": equity_curve,
        }


    def _log(self, level: str, msg: str) -> None:
        """Route logs to stdout (use in production)."""
        print(f"[{level}] {msg}")


# ---------------------------------------------------------------------------
# Backtest Engine
# ---------------------------------------------------------------------------


@dataclass
class BacktestResult:
    """Aggregated backtest outcome."""
    symbol: str
    initial_capital: float
    final_equity: float
    total_return_pct: float
    sharpe_ratio_annualized: float
    max_drawdown_pct: float
    total_trades: int
    win_trades: int
    loss_trades: int
    total_fees_paid: float
    per_trade_log: list[dict[str, typing.Any]] = field(default_factory=list)


class SymbolConfig(BaseModel):
    symbol: str
    weight: float = 1.0


class BacktestConfig(BaseModel):
    symbols: list[str]
    df: Any | None = None  # populated externally
    initial_capital: float = 100_000.0
    risk_per_trade: float = 0.01
    min_confidence: float = 0.3
    lookback_days: int = 30


class ProductionConfig(BaseModel):
    api_key: str
    api_secret: str
    symbol: str
    allocation_pct: float = 0.05
    risk_per_trade: float = 0.01
    stop_loss_pct: float = 0.02
    take_profit_multiplier: float = 1.5


class AppConfig(BaseModel):
    backtest: BacktestConfig
    production: ProductionConfig
    logging: dict[str, Any] = {
        "level": "INFO",
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    }


# ===== Factory =====

def create_orchestrator(
    config_path: str | None = None,
    symbols: list[str] | None = None,
    backtest: bool = True,
) -> TradingOrchestrator:
    """Build orchestrator from YAML or keyword args."""
    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            raw = yaml.safe_load(f)
        cfg = AppConfig(**raw)

        engine = MarketDataEngine(
            api_key=cfg.production.api_key,
            api_secret=cfg.production.api_secret,
        )
        feature_engine = FeatureEngine()
        aggregator_kwargs = {"weights": {s: s.get("weight", 1.0) for s in symbols or []}} if symbols else {}
        signal_agg = SignalAggregator(**aggregator_kwargs)
        risk_mgr = RiskManager(
            initial_capital=cfg.backtest.initial_capital,
            max_open_positions=3,
            kelly_fraction=0.25,
            daily_loss_limit_pct=cfg.production.risk_per_trade,
        )
    else:
        symbols = symbols or ["BTCUSDT"]
        engine = MarketDataEngine()
        feature_engine = FeatureEngine()
        signal_agg = SignalAggregator(weights={s: 1.0 for s in symbols})
        risk_cfg = BacktestConfig(symbols=symbols) if not backtest else None
        risk_mgr = RiskManager(
            initial_capital=risk_cfg.initial_capital if risk_cfg else 100_000.0,
            max_open_positions=3,
            kelly_fraction=0.25,
            daily_loss_limit_pct=cfg.production.risk_per_trade if config_path and Path(config_path).exists() else 0.01,
        )

    executor = ExecutionEngine(
        api_key=engine.api_key if hasattr(engine, "api_key") else "",
        api_secret=engine.api_secret if hasattr(engine, "api_secret") else "",
    )

    return TradingOrchestrator(
        engine=engine,
        feature_engine=feature_engine,
        signal_aggregator=signal_agg,
        risk_manager=risk_mgr,
        executor=executor,
    )

    def profit_factor(self) -> float:
        gross_profit = sum(
            t["pnl"] for t in self.per_trade_log if t["pnl"] > 0
        )
        gross_loss = abs(
            sum(t["pnl"] for t in self.per_trade_log if t["pnl"] < 0)
        )
        return gross_profit / gross_loss if gross_loss else float("inf")


class BacktestEngine:
    """Walk-forward backtest engine modelling realistic friction."""

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        maker_fee: float = 0.001,
        taker_fee: float = 0.002,
        slippage_pct: float = 0.001,
        trail_pct: float = 0.02,
    ):
        self.initial_capital = initial_capital
        self.equity = initial_capital
        self.high_watermark = initial_capital
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.slippage_pct = slippage_pct
        self.trail_pct = trail_pct
        self.per_trade_log: List[Dict[str, Any]] = []
        self.current_position: Dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        symbol: str,
        candles: list[Any],
        signals: list[Any],
    ) -> BacktestResult:
        """Walk forward over *candles*, executing on matching *signals*."""
        self.equity = float(self.initial_capital)
        self.high_watermark = self.initial_capital
        self.per_trade_log.clear()
        self.current_position = None

        for i, candle in enumerate(candles):
            if i >= len(signals):
                break

            sig = signals[i]
            price = candle.close

            # Trailing-stop check for open position
            if self.current_position is not None:
                pnl_pct = (price - self.current_position["entry"]) / self.current_position["entry"]
                if self.current_position["side"] == "LONG" and pnl_pct <= -self.trail_pct:
                    filled = self._simulate_exit(price, sig)
                    self.current_position = None

            # New entry signals
            if self.current_position is None and sig and sig.get("approved"):
                self._simulate_entry(symbol, candle, sig)

    # ------------------------------------------------------------------
    # Internal simulation helpers
    # ------------------------------------------------------------------

    def _simulate_entry(self, symbol: str, candle: Any, signal: Any) -> None:
        qty = self._calc_qty(candle.close, signal.get("confidence", 0.5))
        slippage_mult = 1 + self.slippage_pct if signal["side"] == "BUY" else 1 - self.slippage_pct
        entry_price = candle.close * slippage_mult

        risk_info = signal.get("risk", {})
        stop_loss = risk_info.get("stop_loss") or (entry_price * (1 - 0.02))
        take_profit = risk_info.get("take_profit") or (entry_price * (1 + 0.04))

        self.current_position = {
            "symbol": symbol,
            "side": signal["side"],
            "entry": entry_price,
            "qty": qty,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "timestamp": candle.timestamp,
            "fee_paid": 0.0,
        }

    def _simulate_exit(self, price: float, signal: Any) -> Dict[str, Any]:
        if self.current_position is None:
            return {}
        pos = self.current_position
        pnl = (price - pos["entry"]) * pos["qty"]

        fee_rate = self.maker_fee if signal.get("confidence", 0) > 0.7 else self.taker_fee
        exit_fee = price * pos["qty"] * fee_rate
        self.current_position["fee_paid"] += exit_fee
        self.equity -= exit_fee

        net_pnl = pnl - exit_fee
        self.equity += pnl

        log_entry = {
            "entry": pos["entry"],
            "exit": price,
            "qty": pos["qty"],
            "side": pos["side"],
            "pnl": net_pnl,
            "fee": exit_fee,
            "return_pct": (price - pos["entry"]) / pos["entry"] if pos["entry"] else 0,
        }
        self.per_trade_log.append(log_entry)
        return log_entry

    def _calc_qty(self, price: float, confidence: float) -> float:
        risk_capital = self.equity * 0.01 * max(confidence, 0.2)
        return risk_capital / price if price else 0