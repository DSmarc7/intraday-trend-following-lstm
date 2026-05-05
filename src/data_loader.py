"""
data_loader.py
==============

Module d'ingestion des données intraday (5-minute) pour le projet de
backtesting systématique.

Deux modes :
    - "yfinance" (production)    : télécharge la donnée réelle Yahoo Finance.
    - "synthetic" (sandbox/CI)   : génère un dataset OHLCV réaliste calibré
                                   sur les faits stylisés des indices boursiers
                                   intraday (clustering de volatilité, U-shape
                                   volume, gaps overnight, leptokurticité).

Le format de sortie est strictement identique dans les deux modes : un
DataFrame indexé par timestamp tz-aware, avec colonnes
['Open', 'High', 'Low', 'Close', 'Volume'].

Exécution :
    python -m src.data_loader            # par défaut, mode synthetic
    python -m src.data_loader --mode yfinance
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Univers et metadata
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class IndexSpec:
    """Specification d'un indice : ticker yfinance, nom, fuseau de marché,
    horaires de session et caractéristiques pour le générateur synthétique."""

    ticker: str
    name: str
    tz: str
    session_open: str          # "HH:MM" en heure locale du marché
    session_close: str         # "HH:MM"
    annual_return: float       # drift annualisé pour le synthétique
    annual_vol: float          # volatilité annualisée
    avg_volume: float          # volume 5-min moyen
    seed_offset: int           # décalage du seed pour reproductibilité par indice


UNIVERSE: dict[str, IndexSpec] = {
    "^GSPC": IndexSpec(
        ticker="^GSPC", name="S&P 500", tz="America/New_York",
        session_open="09:30", session_close="16:00",
        annual_return=0.08, annual_vol=0.16, avg_volume=2.5e6, seed_offset=1,
    ),
    "^DJI": IndexSpec(
        ticker="^DJI", name="Dow Jones", tz="America/New_York",
        session_open="09:30", session_close="16:00",
        annual_return=0.07, annual_vol=0.15, avg_volume=1.8e6, seed_offset=2,
    ),
    "^FTSE": IndexSpec(
        ticker="^FTSE", name="FTSE 100", tz="Europe/London",
        session_open="08:00", session_close="16:30",
        annual_return=0.04, annual_vol=0.14, avg_volume=1.2e6, seed_offset=3,
    ),
    "^STOXX50E": IndexSpec(
        ticker="^STOXX50E", name="EuroStoxx 50", tz="Europe/Paris",
        session_open="09:00", session_close="17:30",
        annual_return=0.05, annual_vol=0.18, avg_volume=1.5e6, seed_offset=4,
    ),
    "^N225": IndexSpec(
        ticker="^N225", name="Nikkei 225", tz="Asia/Tokyo",
        session_open="09:00", session_close="15:00",
        annual_return=0.06, annual_vol=0.20, avg_volume=1.0e6, seed_offset=5,
    ),
}

# -----------------------------------------------------------------------------
# Loader yfinance (production)
# -----------------------------------------------------------------------------
def download_yfinance(
    ticker: str,
    period: str = "60d",
    interval: str = "5m",
) -> pd.DataFrame:
    """Télécharge OHLCV via yfinance. Limites Yahoo : 5m -> 60j max."""
    import yfinance as yf  # import local pour éviter le coût en mode synthétique

    logger.info("Downloading %s | period=%s | interval=%s", ticker, period, interval)
    df = yf.download(
        ticker, period=period, interval=interval,
        progress=False, auto_adjust=True, group_by="column",
    )
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}")

    # yfinance renvoie parfois un MultiIndex sur les colonnes ; on l'aplatit.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "timestamp"
    return df

# -----------------------------------------------------------------------------
# Générateur synthétique (sandbox / tests)
# -----------------------------------------------------------------------------
def _build_session_index(
    spec: IndexSpec, start_date: pd.Timestamp, end_date: pd.Timestamp,
    interval_minutes: int = 5,
) -> pd.DatetimeIndex:
    """Construit l'index intraday tz-aware en respectant les horaires de session
    et en excluant week-ends (les jours fériés sont approximés)."""
    days = pd.bdate_range(start_date, end_date, tz=spec.tz)
    open_h, open_m = map(int, spec.session_open.split(":"))
    close_h, close_m = map(int, spec.session_close.split(":"))
    session_minutes = (close_h * 60 + close_m) - (open_h * 60 + open_m)
    n_bars = session_minutes // interval_minutes

    timestamps: list[pd.Timestamp] = []
    for d in days:
        start = d.replace(hour=open_h, minute=open_m, second=0, microsecond=0)
        for i in range(n_bars):
            timestamps.append(start + pd.Timedelta(minutes=i * interval_minutes))
    return pd.DatetimeIndex(timestamps, tz=spec.tz)

def _u_shape_volume(n_bars_per_day: int) -> np.ndarray:
    """Profil U-shape typique du volume intraday (élevé à l'ouverture et la
    clôture, plus calme au milieu)."""
    x = np.linspace(-1, 1, n_bars_per_day)
    profile = 0.6 + 0.7 * x ** 2 + 0.2 * np.exp(-((x + 1) ** 2) / 0.1) \
        + 0.3 * np.exp(-((x - 1) ** 2) / 0.05)
    return profile / profile.mean()

def generate_synthetic(
    spec: IndexSpec, start_date: pd.Timestamp, end_date: pd.Timestamp,
    interval_minutes: int = 5, seed: int = 42,
) -> pd.DataFrame:
    """Génère un DataFrame OHLCV réaliste pour un indice donné.

    Modèle : log-prix = drift + GARCH-like vol (clustering) + jumps overnight.
    Volume = U-shape × bruit log-normal.
    """
    rng = np.random.default_rng(seed + spec.seed_offset)
    idx = _build_session_index(spec, start_date, end_date, interval_minutes)
    n = len(idx)

    bars_per_year = 252 * (390 // interval_minutes)  # approx US calendar
    mu_per_bar = spec.annual_return / bars_per_year
    sigma_per_bar = spec.annual_vol / np.sqrt(bars_per_year)

    # Volatilité GARCH(1,1)-like : sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2
    omega, alpha, beta = 0.05 * sigma_per_bar ** 2, 0.05, 0.90
    sigma2 = np.full(n, sigma_per_bar ** 2)
    eps = rng.standard_t(df=6, size=n) * sigma_per_bar  # t-Student fat tails
    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        eps[t] = rng.standard_t(df=6) * np.sqrt(sigma2[t])

    log_returns = mu_per_bar + eps

    # Gaps overnight (jump à la première barre de chaque jour)
    day_change = np.r_[True, np.diff(idx.normalize().values).astype(bool)]
    overnight_jumps = rng.normal(0, sigma_per_bar * 2.0, size=n) * day_change
    log_returns = log_returns + overnight_jumps

    base_price = {"^GSPC": 5500, "^DJI": 42000, "^FTSE": 8200,
                  "^STOXX50E": 5000, "^N225": 39000}.get(spec.ticker, 1000)
    close = base_price * np.exp(np.cumsum(log_returns))

    # Construction de l'OHLC à partir du close et d'un bruit interne
    intra_noise = np.abs(rng.normal(0, sigma_per_bar * 0.5, size=n)) * close
    high = close + intra_noise * rng.uniform(0.3, 1.0, size=n)
    low = close - intra_noise * rng.uniform(0.3, 1.0, size=n)
    open_ = np.r_[close[0], close[:-1]]  # open = close précédent (sauf gaps)
    open_ = np.where(day_change, close + rng.normal(0, sigma_per_bar * 0.5, n) * close, open_)
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])

    # Volume : U-shape × bruit log-normal × random multiplicateur quotidien
    bars_per_day = (n // max(1, len(np.unique(idx.normalize()))))
    u_profile = _u_shape_volume(max(2, bars_per_day))
    full_profile = np.tile(u_profile, int(np.ceil(n / len(u_profile))))[:n]
    vol_noise = rng.lognormal(mean=0, sigma=0.3, size=n)
    volume = (spec.avg_volume * full_profile * vol_noise).astype(np.int64)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )
    df.index.name = "timestamp"
    return df

# -----------------------------------------------------------------------------
# API publique
# -----------------------------------------------------------------------------
@dataclass
class LoaderConfig:
    mode: Literal["yfinance", "synthetic"] = "synthetic"
    period: str = "60d"
    interval: str = "5m"
    cache_dir: Path = Path("data/raw")
    use_cache: bool = True
    end_date: pd.Timestamp = field(default_factory=lambda: pd.Timestamp.today().normalize())

def load_index(ticker: str, cfg: LoaderConfig) -> pd.DataFrame:
    """Charge un indice : utilise le cache parquet si dispo, sinon
    download/génère et cache."""
    if ticker not in UNIVERSE:
        raise KeyError(f"{ticker} is not in UNIVERSE. Available: {list(UNIVERSE)}")
    spec = UNIVERSE[ticker]
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace("^", "").replace("=", "_")
    cache_path = cfg.cache_dir / f"{safe_name}_{cfg.interval}_{cfg.mode}.parquet"

    if cfg.use_cache and cache_path.exists():
        logger.info("Loading %s from cache %s", ticker, cache_path)
        return pd.read_parquet(cache_path)

    if cfg.mode == "yfinance":
        df = download_yfinance(ticker, cfg.period, cfg.interval)
    else:
        # 60 jours ouvrables ~ 84 jours calendaires
        days_back = int(cfg.period.rstrip("d"))
        start = cfg.end_date - pd.Timedelta(days=int(days_back * 1.4))
        interval_min = int(cfg.interval.rstrip("m"))
        df = generate_synthetic(spec, start, cfg.end_date, interval_min)

    df.to_parquet(cache_path)
    logger.info("Cached %s -> %s (%d rows)", ticker, cache_path, len(df))
    return df

def load_universe(cfg: LoaderConfig | None = None) -> dict[str, pd.DataFrame]:
    """Charge tout l'univers en une commande."""
    cfg = cfg or LoaderConfig()
    return {ticker: load_index(ticker, cfg) for ticker in UNIVERSE}

# -----------------------------------------------------------------------------
# Préparation IS / OOS
# -----------------------------------------------------------------------------
def split_is_oos(
    df: pd.DataFrame, oos_days: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologique : les `oos_days` derniers jours ouvrables sont OOS,
    le reste est IS. 12 jours ~= 1 mois de trading sur 60j de données 5-min."""
    unique_days = pd.Series(df.index.normalize().unique()).sort_values()
    if len(unique_days) <= oos_days:
        raise ValueError(f"Not enough days ({len(unique_days)}) for OOS={oos_days}")
    cutoff = unique_days.iloc[-oos_days]
    is_df = df[df.index.normalize() < cutoff]
    oos_df = df[df.index.normalize() >= cutoff]
    return is_df, oos_df

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Load intraday data for the project")
    p.add_argument("--mode", choices=["yfinance", "synthetic"], default="synthetic")
    p.add_argument("--period", default="60d")
    p.add_argument("--interval", default="5m")
    p.add_argument("--no-cache", action="store_true")
    return p.parse_args()

def main() -> None:
    args = _parse_args()
    cfg = LoaderConfig(
        mode=args.mode, period=args.period, interval=args.interval,
        use_cache=not args.no_cache,
    )
    data = load_universe(cfg)
    print(f"\n{'Ticker':<12} {'Rows':>8} {'Start':<25} {'End':<25}")
    print("-" * 75)
    for tk, df in data.items():
        print(f"{tk:<12} {len(df):>8} {str(df.index.min()):<25} {str(df.index.max()):<25}")

if __name__ == "__main__":
    main()
