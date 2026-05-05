"""
strategy_baseline.py
====================

Implémentation de la stratégie de trend-following baseline.

Logique
-------
À la fermeture de chaque barre t, on calcule la t-statistique normalisée
sur une fenêtre `lookback` :

    T_t = (P_t - SMA_ell(P)_t) / (sigma_ell(P)_t * P_t / sqrt(ell))

Le signal target est :

    s_t = tanh(alpha * T_t) ∈ [-1, +1]

Avec :
    - sl_sigma  : SL = -2σ (par défaut), où σ = vol des log-returns sur ℓ
    - tp_sigma  : TP = +3σ
    - flat_n_bars_before_close : à N barres de la fermeture de session,
                                 force le retour à zéro pour une vraie
                                 stratégie intraday (pas de risque overnight).

Aucune décision n'utilise de l'information future : l'historique passé à
`on_bar` est strictement [0..t]. Le mask `is_session_end` est précalculé
dans `set_context` à partir des timestamps publics (heures de session),
ce qui n'introduit pas de lookahead car ces horaires sont connus en live.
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


class TrendFollowingStrategy(Strategy):
    """Trend-following intraday avec t-stat normalisée.

    Parameters
    ----------
    lookback : int
        Fenêtre ℓ pour SMA, vol et t-stat.
    alpha : float
        Coefficient de saturation dans tanh(alpha * t_stat).
    sl_sigma : float
        Multiplicateur σ pour le stop-loss (en log-return). Ex 2.0 => SL ≈ -2σ.
    tp_sigma : float
        Multiplicateur σ pour le take-profit. Ex 3.0 => TP ≈ +3σ.
    flat_n_bars_before_close : int
        Nombre de barres avant la fin de session où on force le flat.
        0 = on flatten exactement à la dernière barre.
    min_signal : float
        En valeur absolue, en dessous de ce seuil on reste flat (filtre bruit).
    """

    def __init__(
        self,
        lookback: int = 78,
        alpha: float = 1.0,
        sl_sigma: float = 2.0,
        tp_sigma: float = 3.0,
        flat_n_bars_before_close: int = 0,
        min_signal: float = 0.05,
    ):
        super().__init__()
        self.lookback = int(lookback)
        self.alpha = float(alpha)
        self.sl_sigma = float(sl_sigma)
        self.tp_sigma = float(tp_sigma)
        self.flat_n_bars_before_close = int(flat_n_bars_before_close)
        self.min_signal = float(min_signal)
        self.warmup_bars = self.lookback + 1

        # Précalculés dans set_context
        self._signal: pd.Series | None = None
        self._vol: pd.Series | None = None
        self._is_session_end: np.ndarray | None = None
        self._t_index: dict[pd.Timestamp, int] | None = None

    # ------------------------------------------------------------------
    def set_context(self, df: pd.DataFrame) -> None:
        """Précalcule la t-stat, le signal tanh, la vol roulante, et les
        indices de fin de session. Pas de lookahead : on sait juste *quand*
        chaque barre se produit (heures de session publiques)."""
        close = df["Close"]
        t_stat = trend_t_statistic(close, self.lookback)
        self._signal = tanh_squashed_signal(t_stat, self.alpha)
        self._vol = rolling_std_returns(close, self.lookback)

        # is_session_end[t] = True si la barre t est dans la fenêtre des
        # `flat_n_bars_before_close` dernières barres de sa session.
        n = len(df)
        ts = df.index
        is_end = np.zeros(n, dtype=bool)
        # Une barre est "dernière de session" si t == n-1 OU si la barre t+1
        # tombe sur un autre jour calendaire local.
        local_dates = ts.normalize()
        for t in range(n - 1):
            if local_dates[t + 1] != local_dates[t]:
                # t est la dernière barre de sa session
                start = max(0, t - self.flat_n_bars_before_close)
                is_end[start : t + 1] = True
        # Toujours marquer la toute dernière barre du dataset
        start = max(0, n - 1 - self.flat_n_bars_before_close)
        is_end[start:] = True
        self._is_session_end = is_end
        self._t_index = {ts[i]: i for i in range(n)}

    # ------------------------------------------------------------------
    def on_bar(self, history: pd.DataFrame, position: Position) -> Signal:
        ts = history.index[-1]
        t = self._t_index[ts]

        # Force flat à l'approche de la clôture de session
        if self._is_session_end[t]:
            return Signal(target=0.0)

        s = self._signal.iloc[t]
        if pd.isna(s):
            return Signal(target=0.0)

        # Filtre bruit : on neutralise les signaux trop faibles
        if abs(s) < self.min_signal:
            return Signal(target=0.0)

        # Stops adaptatifs en σ (vol roulante des log-returns sur ℓ)
        sigma = self._vol.iloc[t]
        if pd.isna(sigma) or sigma <= 0.0:
            return Signal(target=float(np.clip(s, -1.0, 1.0)))

        return Signal(
            target=float(np.clip(s, -1.0, 1.0)),
            stop_loss_pct=self.sl_sigma * float(sigma),
            take_profit_pct=self.tp_sigma * float(sigma),
        )

    def reset(self) -> None:
        # Les buffers sont reconstruits dans set_context
        pass
