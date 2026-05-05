"""
portfolio.py
============

Aggregation des backtests par actif en un portefeuille pondéré.

Conformément au brief :
> Compute daily returns per underlying, then apply weights to derive the
> total daily portfolio return.

Implémentation : on construit la matrice (T, N) des rendements net par
actif, on calcule  r_p = R @ w  (rebalancement chaque barre).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.engine import BacktestResult


# =============================================================================
# Weighting schemes
# =============================================================================
def equal_weights(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def linear_decreasing_weights(n: int) -> np.ndarray:
    raw = np.arange(n, 0, -1, dtype=float)
    return raw / raw.sum()


def exponential_decreasing_weights(n: int, alpha: float = 0.5) -> np.ndarray:
    raw = np.exp(-alpha * np.arange(n))
    return raw / raw.sum()


WEIGHT_METHODS = {
    "uniform": equal_weights,
    "linear": linear_decreasing_weights,
    "exponential": exponential_decreasing_weights,
}


def make_weights(tickers: list[str], method: str = "uniform") -> dict[str, float]:
    if method not in WEIGHT_METHODS:
        raise KeyError(f"Unknown weighting method '{method}'. "
                       f"Available: {list(WEIGHT_METHODS)}")
    w = WEIGHT_METHODS[method](len(tickers))
    return dict(zip(tickers, w))


# =============================================================================
# Aggregation
# =============================================================================
@dataclass
class PortfolioResult:
    weights: dict[str, float]
    returns_gross: pd.Series                  # bar-level
    returns_net: pd.Series
    equity_gross: pd.Series
    equity_net: pd.Series
    daily_returns_net: pd.Series              # daily aggregation per brief
    per_asset: dict[str, BacktestResult]


def _align_index(series_dict: dict[str, pd.Series]) -> pd.DataFrame:
    """Construit un DataFrame (T, N) par concat outer puis ffill puis fill 0
    pour les jours hors-session d'un actif (rendement nul ces barres-là)."""
    df = pd.concat(series_dict, axis=1)
    # On normalise tous les indices en UTC pour pouvoir aligner au pas commun
    df.index = df.index.tz_convert("UTC") if df.index.tz else df.index
    return df.fillna(0.0)


def aggregate(
    results: dict[str, BacktestResult],
    weights: dict[str, float] | None = None,
    method: str = "uniform",
) -> PortfolioResult:
    """Agrège les résultats individuels en un portefeuille pondéré.

    Parameters
    ----------
    results : dict[ticker, BacktestResult]
    weights : dict[ticker, float] or None
        Si None, on utilise `method`.
    method : str
        "uniform", "linear", "exponential".
    """
    tickers = list(results.keys())
    if weights is None:
        weights = make_weights(tickers, method=method)
    if not np.isclose(sum(weights.values()), 1.0):
        raise ValueError(f"weights must sum to 1, got {sum(weights.values())}")

    gross_dict = {tk: r.returns_gross.tz_convert("UTC")
                  if r.returns_gross.index.tz else r.returns_gross
                  for tk, r in results.items()}
    net_dict = {tk: r.returns_net.tz_convert("UTC")
                if r.returns_net.index.tz else r.returns_net
                for tk, r in results.items()}

    R_gross = _align_index(gross_dict)
    R_net = _align_index(net_dict)
    w = pd.Series(weights).reindex(R_net.columns).fillna(0.0)

    rp_gross = R_gross @ w.values
    rp_net = R_net @ w.values

    eq_gross = (1.0 + rp_gross).cumprod()
    eq_net = (1.0 + rp_net).cumprod()

    # Daily aggregation : (1 + r1)(1 + r2)... - 1 par jour calendaire
    daily_net = (1.0 + rp_net).groupby(rp_net.index.normalize()).prod() - 1.0
    daily_net.index = daily_net.index.tz_localize(None)
    daily_net.name = "daily_return_net"

    return PortfolioResult(
        weights=weights,
        returns_gross=rp_gross,
        returns_net=rp_net,
        equity_gross=eq_gross,
        equity_net=eq_net,
        daily_returns_net=daily_net,
        per_asset=results,
    )
