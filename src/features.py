"""
features.py
===========

Feature engineering pipeline pour la stratégie de trend-following.

Toutes les fonctions retournent une `pd.Series` ou `pd.DataFrame` indexée
sur le même `DatetimeIndex` que le DataFrame d'entrée. Aucune fonction
n'introduit de lookahead : seules `t-1, t-2, ..., t-ℓ` sont utilisées
pour calculer la valeur à `t`.

Convention : on travaille toujours sur les **log-returns** pour la
volatilité, et sur les prix bruts pour les SMA / RSI / MACD.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# =============================================================================
# Returns
# =============================================================================
def log_returns(prices: pd.Series) -> pd.Series:
    """Log-returns r_t = ln(P_t / P_{t-1})."""
    return np.log(prices).diff()


# =============================================================================
# Rolling moments
# =============================================================================
def rolling_sma(prices: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average sur `window` barres."""
    return prices.rolling(window=window, min_periods=window).mean()


def rolling_std_returns(prices: pd.Series, window: int) -> pd.Series:
    """Volatilité (écart-type des log-rendements) sur `window` barres."""
    r = log_returns(prices)
    return r.rolling(window=window, min_periods=window).std(ddof=1)


# =============================================================================
# Trend signal (E-TRENDS section 6.1.2)
# =============================================================================
def trend_t_statistic(prices: pd.Series, window: int) -> pd.Series:
    """
    t-statistique normalisée :
        T_t = (P_t - SMA_ell(P)_t) / (sigma_ell(P)_t / sqrt(ell))

    Avec sigma_ell la vol des log-returns sur la même fenêtre.
    Adimensionnel et borné en distribution.
    """
    sma = rolling_sma(prices, window)
    sigma = rolling_std_returns(prices, window)
    standard_error = sigma * prices / np.sqrt(window)  # sigma rendement → écart-type prix
    t_stat = (prices - sma) / standard_error.replace(0.0, np.nan)
    return t_stat


def tanh_squashed_signal(t_stat: pd.Series, alpha: float = 1.0) -> pd.Series:
    """Compresse la t-stat dans [-1, +1] via tanh.

    Plus alpha est grand, plus le signal sature vite (réactif aux petits
    écarts à la moyenne). E-TRENDS recommande tuning par CV.
    """
    return np.tanh(alpha * t_stat)


# =============================================================================
# Technical indicators (E-TRENDS section 6.1.3)
# =============================================================================
def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index version Wilder.

    RSI_t = 100 - 100 / (1 + g_n / l_n)
    où g_n et l_n sont les EMA des gains/pertes sur `window` barres.
    """
    delta = prices.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    avg_gain = gains.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = losses.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def macd(
    prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9,
) -> pd.DataFrame:
    """MACD, MACD-signal, et histogramme.

    Returns DataFrame with columns ['macd', 'signal', 'hist'].
    """
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - sig_line
    return pd.DataFrame({"macd": macd_line, "signal": sig_line, "hist": hist})


# =============================================================================
# Full feature pipeline
# =============================================================================
def build_feature_matrix(
    df: pd.DataFrame,
    lookbacks: list[int] = (20, 78, 390),
    alpha: float = 1.0,
    rsi_window: int = 14,
    macd_params: tuple[int, int, int] = (12, 26, 9),
) -> pd.DataFrame:
    """Construit la matrice de features pour les modèles ML downstream.

    Colonnes générées :
        - r_log               : log-return
        - sma_{ell}           : SMA prix sur ℓ barres
        - vol_{ell}           : vol des returns sur ℓ barres
        - tstat_{ell}         : t-statistique
        - signal_{ell}        : tanh(alpha * tstat) ∈ [-1, +1]
        - rsi                 : RSI(rsi_window)
        - macd, macd_signal, macd_hist
        - delta_t             : Δ_t := signal_short_t - signal_short_{t-1}
                                (cible E-TRENDS, calculée sur le 1er lookback)

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV indexé par timestamp.
    lookbacks : list[int]
        Fenêtres SMA / vol / t-stat (en barres).
    alpha : float
        Coefficient dans tanh(alpha * t-stat).
    """
    if "Close" not in df.columns:
        raise ValueError("df must contain a 'Close' column")
    out = pd.DataFrame(index=df.index)
    close = df["Close"]
    out["r_log"] = log_returns(close)

    for ell in lookbacks:
        out[f"sma_{ell}"] = rolling_sma(close, ell)
        out[f"vol_{ell}"] = rolling_std_returns(close, ell)
        out[f"tstat_{ell}"] = trend_t_statistic(close, ell)
        out[f"signal_{ell}"] = tanh_squashed_signal(out[f"tstat_{ell}"], alpha)

    out["rsi"] = rsi(close, rsi_window)
    macd_df = macd(close, *macd_params)
    out["macd"] = macd_df["macd"]
    out["macd_signal"] = macd_df["signal"]
    out["macd_hist"] = macd_df["hist"]

    # Cible E-TRENDS : différence du signal le plus court d'une barre à l'autre.
    short = lookbacks[0]
    out["delta_t"] = out[f"signal_{short}"].diff()

    return out
