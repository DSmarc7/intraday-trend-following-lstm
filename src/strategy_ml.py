"""
strategy_ml.py
==============

Stratégie pilotée par les prédictions d'un modèle ML.

Hypothèse fondatrice (E-TRENDS) :
    Le modèle prédit Δ_{t+1} = signal_{t+1} - signal_t.
    On peut donc reconstruire un proxy du signal futur :
        signal_predicted_{t+1} = signal_t + Δ̂_{t+1}
    et l'utiliser comme target pour la position à ouvrir à t+1.

Le composant ML est *external* à la stratégie : on lui passe directement
la série `predictions` indexée par timestamp. Cela découple le pipeline
d'entraînement du moteur de backtest et permet de comparer plusieurs
modèles en relançant juste le backtest avec une autre série de
prédictions.

Le force-flat de session, les stops adaptatifs σ et le filtrage min_signal
sont conservés à l'identique de la baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.engine import Position, Signal, Strategy
from src.features import (
    rolling_std_returns,
    tanh_squashed_signal,
    trend_t_statistic,
)


class MLPredictionStrategy(Strategy):
    """Strategy that uses external ML predictions of Δ_{t+1}.

    Parameters
    ----------
    predictions : pd.Series
        Δ̂_{t+1} indexed by the timestamp at which the prediction is *made*.
        I.e. predictions[t] = forecast of Δ for the next bar, conditional
        on info up to bar t (closed). Must align with the OHLCV index.
    lookback : int
        Used for the σ scaling of stops and for the base signal_t.
    alpha : float
        tanh saturation coefficient (applied to base t-stat AND to the
        composite predicted signal).
    pred_weight : float
        Mixing weight in [0, 1] between baseline t-stat signal and ML.
        Final signal_target = (1 - pred_weight) * base + pred_weight * pred_signal.
        1.0 = pure ML, 0.0 = pure baseline.
    sl_sigma, tp_sigma : floats
        Adaptive stops in σ units (same convention as TrendFollowingStrategy).
    flat_n_bars_before_close : int
    min_signal : float
    """

    def __init__(
        self,
        predictions: pd.Series,
        lookback: int = 78,
        alpha: float = 1.0,
        pred_weight: float = 1.0,
        sl_sigma: float = 2.0,
        tp_sigma: float = 3.0,
        flat_n_bars_before_close: int = 2,
        min_signal: float = 0.05,
    ):
        super().__init__()
        self.predictions = predictions
        self.lookback = int(lookback)
        self.alpha = float(alpha)
        self.pred_weight = float(np.clip(pred_weight, 0.0, 1.0))
        self.sl_sigma = float(sl_sigma)
        self.tp_sigma = float(tp_sigma)
        self.flat_n_bars_before_close = int(flat_n_bars_before_close)
        self.min_signal = float(min_signal)
        self.warmup_bars = self.lookback + 1

        # Précalculés
        self._composite: pd.Series | None = None
        self._vol: pd.Series | None = None
        self._is_session_end: np.ndarray | None = None
        self._t_index: dict[pd.Timestamp, int] | None = None

    # ------------------------------------------------------------------
    def set_context(self, df: pd.DataFrame) -> None:
        close = df["Close"]
        # Signal baseline : tanh(alpha * t-stat)
        t_stat = trend_t_statistic(close, self.lookback)
        base_signal = tanh_squashed_signal(t_stat, self.alpha)

        # Signal predit : signal_t + Δ̂_{t+1}, puis tanh
        pred = self.predictions.reindex(df.index).fillna(0.0)
        pred_signal = tanh_squashed_signal(base_signal + pred, self.alpha)

        # Mixing
        composite = ((1.0 - self.pred_weight) * base_signal
                     + self.pred_weight * pred_signal)
        self._composite = composite.clip(lower=-1.0, upper=1.0)

        self._vol = rolling_std_returns(close, self.lookback)

        # is_session_end mask
        n = len(df)
        ts = df.index
        is_end = np.zeros(n, dtype=bool)
        local_dates = ts.normalize()
        for t in range(n - 1):
            if local_dates[t + 1] != local_dates[t]:
                start = max(0, t - self.flat_n_bars_before_close)
                is_end[start : t + 1] = True
        start = max(0, n - 1 - self.flat_n_bars_before_close)
        is_end[start:] = True
        self._is_session_end = is_end
        self._t_index = {ts[i]: i for i in range(n)}

    # ------------------------------------------------------------------
    def on_bar(self, history: pd.DataFrame, position: Position) -> Signal:
        ts = history.index[-1]
        t = self._t_index[ts]

        if self._is_session_end[t]:
            return Signal(target=0.0)

        s = self._composite.iloc[t]
        if pd.isna(s):
            return Signal(target=0.0)

        if abs(s) < self.min_signal:
            return Signal(target=0.0)

        sigma = self._vol.iloc[t]
        if pd.isna(sigma) or sigma <= 0.0:
            return Signal(target=float(np.clip(s, -1.0, 1.0)))

        return Signal(
            target=float(np.clip(s, -1.0, 1.0)),
            stop_loss_pct=self.sl_sigma * float(sigma),
            take_profit_pct=self.tp_sigma * float(sigma),
        )

    def reset(self) -> None:
        pass
