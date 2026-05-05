"""
metrics.py
==========

Performance metrics pour le reporting OOS.

Toutes les métriques opèrent sur une série de rendements simples (pas de
log-returns), à fréquence quelconque. Le facteur d'annualisation est
explicite via `bars_per_year` pour rester correct quel que soit le pas
temporel (5-min, daily, etc.).

Convention :
    bars_per_year = 252 * bars_per_trading_day
    pour 5-min sur sessions US 6h30 = 252 * 78 = 19 656
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def annualization_factor(bars_per_year: int) -> float:
    """Facteur √(bars_per_year) pour annualiser une vol par-bar."""
    return float(np.sqrt(bars_per_year))


def total_return(returns: pd.Series) -> float:
    """Rendement cumulé sur la période."""
    return float((1.0 + returns).prod() - 1.0)


def annualized_return(returns: pd.Series, bars_per_year: int) -> float:
    """Rendement géométrique annualisé."""
    n = len(returns)
    if n == 0:
        return 0.0
    cumulative = (1.0 + returns).prod()
    return float(cumulative ** (bars_per_year / n) - 1.0)


def annualized_volatility(returns: pd.Series, bars_per_year: int) -> float:
    return float(returns.std(ddof=1) * np.sqrt(bars_per_year))


def sharpe_ratio(returns: pd.Series, bars_per_year: int, rf: float = 0.0,
                 vol_floor: float = 1e-12) -> float:
    """Sharpe annualisé. `rf` est le taux sans risque annualisé.
    Retourne 0 si la volatilité est sous `vol_floor` (série quasi-constante)."""
    if returns.empty:
        return 0.0
    std = returns.std(ddof=1)
    if std is None or not np.isfinite(std) or std < vol_floor:
        return 0.0
    excess = returns - rf / bars_per_year
    return float(excess.mean() / excess.std(ddof=1) * np.sqrt(bars_per_year))


def sortino_ratio(returns: pd.Series, bars_per_year: int, rf: float = 0.0,
                  vol_floor: float = 1e-12) -> float:
    """Sortino : ne pénalise que la vol des rendements négatifs."""
    excess = returns - rf / bars_per_year
    downside = excess[excess < 0]
    if downside.empty:
        return 0.0
    dstd = downside.std(ddof=1)
    if dstd is None or not np.isfinite(dstd) or dstd < vol_floor:
        return 0.0
    return float(excess.mean() / dstd * np.sqrt(bars_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Max drawdown (négatif). Calculé sur la equity curve cumulée."""
    if returns.empty:
        return 0.0
    equity = (1.0 + returns).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def calmar_ratio(returns: pd.Series, bars_per_year: int) -> float:
    """Rendement annualisé / |Max DD|."""
    mdd = max_drawdown(returns)
    if mdd == 0:
        return 0.0
    return float(annualized_return(returns, bars_per_year) / abs(mdd))


def hit_ratio(returns: pd.Series) -> float:
    """% de barres avec rendement strictement positif."""
    nonzero = returns[returns != 0]
    if nonzero.empty:
        return 0.0
    return float((nonzero > 0).mean())


def avg_daily_trades(trade_timestamps: pd.DatetimeIndex,
                     n_trading_days: int) -> float:
    if n_trading_days == 0:
        return 0.0
    return float(len(trade_timestamps) / n_trading_days)


def performance_summary(
    returns: pd.Series,
    bars_per_year: int,
    n_trades: int = 0,
    n_trading_days: int = 0,
) -> dict[str, float]:
    """Construit le dict utilisé dans la matrice de perf du brief."""
    return {
        "Total Return": total_return(returns),
        "Ann. Return": annualized_return(returns, bars_per_year),
        "Ann. Vol": annualized_volatility(returns, bars_per_year),
        "Sharpe": sharpe_ratio(returns, bars_per_year),
        "Sortino": sortino_ratio(returns, bars_per_year),
        "Max DD": max_drawdown(returns),
        "Calmar": calmar_ratio(returns, bars_per_year),
        "Hit Ratio": hit_ratio(returns),
        "N Trades": float(n_trades),
        "Avg Daily Trades": (n_trades / n_trading_days) if n_trading_days else 0.0,
    }
