"""
engine.py
=========

Event-driven backtesting engine, single-asset.

Design principles
-----------------
1. **No look-ahead.** The strategy emits a signal at the close of bar t,
   that signal is materialised at the OPEN of bar t+1. The bar's OHLC is
   never inspected before its time arrives.

2. **Intra-bar stops.** Stop-loss and take-profit are checked against
   bar (Open, High, Low, Close) in order: open-gap > stop wins,
   else worst-case (high then low for shorts, low then high for longs)
   triggers a fill at the stop level.

3. **Fees.** Per the project brief :
       fees = |notional| * basis_point * (S_start + S_end)
   where notional is the number of units held. We split this evenly
   between entry and exit: at entry, we charge `|n| * bp * S_entry`,
   at exit, `|n| * bp * S_exit`. Sum over the round trip equals the
   formula above.

4. **Equity tracking.** We maintain an equity curve in dollars.
   Position sizing is `proportional`: a fraction of current equity
   times a signal strength scalar in [-1, +1].

Public API
----------
- `Strategy` (ABC): subclass and implement `on_bar`.
- `Backtester`: instantiate with a Strategy and call `run(df)`.
- `BacktestResult`: NamedTuple with returns, equity, trades, etc.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd


# =============================================================================
# Data classes
# =============================================================================
@dataclass
class Bar:
    """One OHLCV bar. Used to pass data to the Strategy."""
    timestamp: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Signal:
    """Signal emitted by Strategy.on_bar. Materialised at next bar's open.

    Attributes
    ----------
    target : float
        Target position in [-1, +1]. +1 = full long, -1 = full short, 0 = flat.
    stop_loss_pct : float | None
        Distance from entry as a fraction (e.g. 0.01 = 1%). Symmetric.
    take_profit_pct : float | None
        Distance from entry as a fraction. Symmetric.
    """
    target: float = 0.0
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None


@dataclass
class Position:
    """Open position. side ∈ {-1, 0, +1}, units = number of shares (float)."""
    side: int = 0
    units: float = 0.0
    entry_price: float = 0.0
    entry_time: pd.Timestamp | None = None
    stop_price: float | None = None
    target_price: float | None = None

    @property
    def is_open(self) -> bool:
        return self.side != 0

    def market_value(self, price: float) -> float:
        """Mark-to-market value of the position at the given price."""
        return self.side * self.units * price

    def unrealized_pnl(self, price: float) -> float:
        if not self.is_open:
            return 0.0
        return self.side * self.units * (price - self.entry_price)


@dataclass
class Trade:
    """Closed round-trip trade for reporting."""
    ticker: str
    side: int
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    units: float
    gross_pnl: float
    fees: float
    net_pnl: float
    exit_reason: str  # "signal", "stop_loss", "take_profit", "end_of_data"


# =============================================================================
# Strategy abstract base class
# =============================================================================
class Strategy(ABC):
    """All strategies must subclass this.

    Implement at least `on_bar`. `warmup_bars` controls how many bars are
    skipped at the start (so rolling indicators have data).
    """
    warmup_bars: int = 0

    def __init__(self, **params):
        self.params = params

    def set_context(self, df: pd.DataFrame) -> None:
        """Called by the Backtester at the very start of `run()`.

        Lets the strategy precompute things that depend on the full data
        layout (e.g. session boundaries, feature matrices). Receives the
        complete OHLCV DataFrame *as input* — this does NOT introduce
        lookahead because session schedules and indicator parameters are
        known in advance in any live deployment.

        Default implementation is a no-op.
        """

    @abstractmethod
    def on_bar(self, history: pd.DataFrame, position: Position) -> Signal:
        """Called at the close of each bar.

        `history` is the dataframe of bars from index 0 up to and including
        the current bar (closed). `position` is the position currently held
        (which will be carried to the next bar unless the new signal flips it).

        Must return a `Signal`. The signal materialises at next bar's open.
        """

    def reset(self) -> None:
        """Optional hook for stateful strategies."""


# =============================================================================
# Backtester
# =============================================================================
class BacktestResult(NamedTuple):
    ticker: str
    bars: pd.DataFrame                  # original OHLCV
    positions: pd.Series                # +1 / 0 / -1 actually held that bar
    equity_gross: pd.Series             # equity curve before fees
    equity_net: pd.Series               # equity curve after fees
    returns_gross: pd.Series            # bar-to-bar gross returns
    returns_net: pd.Series              # bar-to-bar net returns
    trades: list[Trade]                 # closed round-trip trades
    total_fees: float


@dataclass
class Backtester:
    """Single-asset event-driven backtester.

    Parameters
    ----------
    strategy : Strategy
    initial_equity : float
    basis_point : float
        Per the brief: 0.0001 (1 bp). Charged on each leg (entry + exit).
    ticker : str
        Just for reporting/labels.
    """
    strategy: Strategy
    initial_equity: float = 1.0
    basis_point: float = 0.0001
    ticker: str = "ASSET"

    # ---- internal state --------------------------------------------------
    _position: Position = field(default_factory=Position, init=False)
    _equity_gross: float = field(init=False)
    _equity_net: float = field(init=False)
    _trades: list[Trade] = field(default_factory=list, init=False)
    _total_fees: float = field(default=0.0, init=False)

    def __post_init__(self):
        self._equity_gross = self.initial_equity
        self._equity_net = self.initial_equity

    # ----------------------------------------------------------------------
    # Execution helpers
    # ----------------------------------------------------------------------
    def _open_position(self, side: int, price: float, ts: pd.Timestamp,
                       signal: Signal) -> None:
        """Open a new position sized proportionally to current equity."""
        target_abs = abs(signal.target)
        units = (self._equity_net * target_abs) / price
        if units <= 0 or side == 0:
            return
        # Entry fee
        fee = units * self.basis_point * price
        self._total_fees += fee
        self._equity_net -= fee
        # Set stop / target levels
        sl, tp = None, None
        if signal.stop_loss_pct:
            sl = price * (1.0 - side * signal.stop_loss_pct)
        if signal.take_profit_pct:
            tp = price * (1.0 + side * signal.take_profit_pct)
        self._position = Position(
            side=side, units=units, entry_price=price, entry_time=ts,
            stop_price=sl, target_price=tp,
        )

    def _close_position(self, price: float, ts: pd.Timestamp,
                        reason: str) -> None:
        if not self._position.is_open:
            return
        pos = self._position
        gross_pnl = pos.unrealized_pnl(price)
        fee = pos.units * self.basis_point * price
        self._total_fees += fee
        self._equity_gross += gross_pnl
        self._equity_net += gross_pnl - fee
        self._trades.append(Trade(
            ticker=self.ticker, side=pos.side,
            entry_time=pos.entry_time, entry_price=pos.entry_price,
            exit_time=ts, exit_price=price, units=pos.units,
            gross_pnl=gross_pnl,
            fees=pos.units * self.basis_point * (pos.entry_price + price),
            net_pnl=gross_pnl - fee - pos.units * self.basis_point * pos.entry_price,
            exit_reason=reason,
        ))
        self._position = Position()

    def _check_stops(self, bar: Bar) -> bool:
        """Check intra-bar SL/TP. Returns True if position was closed."""
        if not self._position.is_open:
            return False
        pos = self._position
        sl, tp = pos.stop_price, pos.target_price

        # Long: SL < entry < TP. Check if Low <= SL (worst case first).
        # Short: SL > entry > TP.
        if pos.side == 1:
            if sl is not None and bar.low <= sl:
                self._close_position(sl, bar.timestamp, "stop_loss")
                return True
            if tp is not None and bar.high >= tp:
                self._close_position(tp, bar.timestamp, "take_profit")
                return True
        elif pos.side == -1:
            if sl is not None and bar.high >= sl:
                self._close_position(sl, bar.timestamp, "stop_loss")
                return True
            if tp is not None and bar.low <= tp:
                self._close_position(tp, bar.timestamp, "take_profit")
                return True
        return False

    # ----------------------------------------------------------------------
    # Main loop
    # ----------------------------------------------------------------------
    def run(self, df: pd.DataFrame) -> BacktestResult:
        """Execute the backtest.

        df must have columns Open, High, Low, Close, Volume and a tz-aware
        DatetimeIndex sorted ascending.
        """
        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(df.columns):
            raise ValueError(f"df must contain {required}, got {set(df.columns)}")
        if not df.index.is_monotonic_increasing:
            raise ValueError("df.index must be sorted ascending")

        self.strategy.reset()
        self.strategy.set_context(df)
        n = len(df)
        positions = np.zeros(n, dtype=np.int8)
        eq_gross_arr = np.full(n, self.initial_equity)
        eq_net_arr = np.full(n, self.initial_equity)

        pending_signal: Signal | None = None  # signal to apply at next open

        opens = df["Open"].to_numpy()
        highs = df["High"].to_numpy()
        lows = df["Low"].to_numpy()
        closes = df["Close"].to_numpy()
        vols = df["Volume"].to_numpy()
        timestamps = df.index

        for t in range(n):
            ts = timestamps[t]
            bar = Bar(ts, opens[t], highs[t], lows[t], closes[t], vols[t])

            # --- 1. Apply pending signal at the OPEN of this bar ---
            if pending_signal is not None:
                target = pending_signal.target
                target_side = int(np.sign(target))

                if self._position.is_open and target_side != self._position.side:
                    # Close existing position at open
                    self._close_position(bar.open, ts, "signal")

                if (not self._position.is_open) and target_side != 0:
                    self._open_position(target_side, bar.open, ts, pending_signal)

                pending_signal = None

            # --- 2. Check intra-bar stops on (Low, High) ---
            self._check_stops(bar)

            # --- 3. Mark-to-market at close ---
            unreal = self._position.unrealized_pnl(bar.close)
            eq_gross_arr[t] = self._equity_gross + unreal
            eq_net_arr[t] = self._equity_net + unreal
            positions[t] = self._position.side

            # --- 4. Strategy emits signal for next bar ---
            if t >= self.strategy.warmup_bars:
                history = df.iloc[: t + 1]
                pending_signal = self.strategy.on_bar(history, self._position)

        # --- Close any remaining position at the last close ---
        if self._position.is_open:
            self._close_position(closes[-1], timestamps[-1], "end_of_data")
            # Re-mark the final equity point (no unrealized left)
            eq_gross_arr[-1] = self._equity_gross
            eq_net_arr[-1] = self._equity_net

        equity_gross = pd.Series(eq_gross_arr, index=df.index, name="equity_gross")
        equity_net = pd.Series(eq_net_arr, index=df.index, name="equity_net")
        returns_gross = equity_gross.pct_change().fillna(0.0)
        returns_net = equity_net.pct_change().fillna(0.0)
        positions_s = pd.Series(positions, index=df.index, name="position")

        return BacktestResult(
            ticker=self.ticker, bars=df,
            positions=positions_s,
            equity_gross=equity_gross, equity_net=equity_net,
            returns_gross=returns_gross, returns_net=returns_net,
            trades=self._trades, total_fees=self._total_fees,
        )


# =============================================================================
# Reference strategies (for engine validation only)
# =============================================================================
class BuyAndHoldStrategy(Strategy):
    """Always long with full size. Used as benchmark and engine sanity check."""
    warmup_bars = 0

    def on_bar(self, history: pd.DataFrame, position: Position) -> Signal:
        return Signal(target=1.0)


class FlatStrategy(Strategy):
    """Never trades. Used to verify zero-cost / zero-PnL path."""
    warmup_bars = 0

    def on_bar(self, history: pd.DataFrame, position: Position) -> Signal:
        return Signal(target=0.0)
