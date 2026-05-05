"""
Exploratory Data Analysis sur l'univers intraday.

Produit :
    - results/figures/01_prices_overview.png
    - results/figures/02_returns_distribution.png
    - results/figures/03_volume_intraday_profile.png
    - results/figures/04_rolling_volatility.png
    - results/figures/05_autocorrelation.png
    - results/tables/01_descriptive_stats.csv
"""
from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.data_loader import LoaderConfig, UNIVERSE, load_universe, split_is_oos

# -----------------------------------------------------------------------------
# Style
# -----------------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "axes.titleweight": "bold",
})
PALETTE = {
    "^GSPC": "#1f77b4", "^DJI": "#ff7f0e", "^FTSE": "#2ca02c",
    "^STOXX50E": "#d62728", "^N225": "#9467bd",
}
FIG_DIR = Path("results/figures")
TBL_DIR = Path("results/tables")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TBL_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Stats descriptives
# -----------------------------------------------------------------------------
def descriptive_stats(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for tk, df in data.items():
        ret = np.log(df["Close"]).diff().dropna()
        bars_per_year = 252 * (len(ret) / max(1, len(df.index.normalize().unique()) * 252) * 252)
        bars_per_day = len(ret) / max(1, len(ret.index.normalize().unique()))
        ann_factor = np.sqrt(bars_per_day * 252)
        rows.append({
            "Ticker": tk,
            "Name": UNIVERSE[tk].name,
            "Bars": len(df),
            "Days": df.index.normalize().nunique(),
            "Mean (bp)": ret.mean() * 1e4,
            "Std (bp)": ret.std() * 1e4,
            "Ann. Vol (%)": ret.std() * ann_factor * 100,
            "Skewness": stats.skew(ret),
            "Kurtosis": stats.kurtosis(ret),
            "JB p-value": stats.jarque_bera(ret).pvalue,
            "AC(1)": ret.autocorr(1),
            "AC(5)": ret.autocorr(5),
        })
    return pd.DataFrame(rows).set_index("Ticker")

# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------
def plot_prices_overview(data: dict[str, pd.DataFrame]) -> Path:
    fig, axes = plt.subplots(len(data), 1, figsize=(14, 2.4 * len(data)), sharex=False)
    for ax, (tk, df) in zip(axes, data.items()):
        normalized = df["Close"] / df["Close"].iloc[0] * 100
        ax.plot(df.index.tz_convert("UTC"), normalized, color=PALETTE[tk], lw=0.8)
        ax.set_title(f"{tk} — {UNIVERSE[tk].name}", loc="left", fontsize=12)
        ax.set_ylabel("Norm. Price")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Date (UTC)")
    fig.suptitle("Cours intraday 5-min (base 100) — univers du projet", y=1.001)
    fig.tight_layout()
    out = FIG_DIR / "01_prices_overview.png"
    fig.savefig(out)
    plt.close(fig)
    return out

def plot_returns_distribution(data: dict[str, pd.DataFrame]) -> Path:
    fig, axes = plt.subplots(1, len(data), figsize=(4 * len(data), 4), sharey=True)
    for ax, (tk, df) in zip(axes, data.items()):
        ret = np.log(df["Close"]).diff().dropna() * 1e4
        ax.hist(ret, bins=80, color=PALETTE[tk], alpha=0.7, density=True)
        x = np.linspace(ret.min(), ret.max(), 200)
        ax.plot(x, stats.norm.pdf(x, ret.mean(), ret.std()), "k--", lw=1, label="Normal")
        ax.set_title(f"{tk}\nkurt={stats.kurtosis(ret):.1f}", fontsize=11)
        ax.set_xlabel("Return (bp)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Density")
    fig.suptitle("Distribution des log-rendements 5-min — fat tails", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "02_returns_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    return out

def plot_volume_profile(data: dict[str, pd.DataFrame]) -> Path:
    fig, ax = plt.subplots(figsize=(12, 5))
    for tk, df in data.items():
        local = df.copy()
        local.index = local.index.tz_convert(UNIVERSE[tk].tz)
        local["minute_of_day"] = local.index.hour * 60 + local.index.minute
        profile = local.groupby("minute_of_day")["Volume"].mean()
        profile = profile / profile.mean()
        # axe x relatif à l'ouverture
        open_h, open_m = map(int, UNIVERSE[tk].session_open.split(":"))
        x = (profile.index - (open_h * 60 + open_m)) / 60
        ax.plot(x, profile.values, label=f"{tk}", color=PALETTE[tk], lw=2)
    ax.set_title("Profil intraday du volume (normalisé) — U-shape attendu")
    ax.set_xlabel("Heures depuis l'ouverture du marché")
    ax.set_ylabel("Volume relatif (1 = moyenne journalière)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "03_volume_intraday_profile.png"
    fig.savefig(out)
    plt.close(fig)
    return out

def plot_rolling_volatility(data: dict[str, pd.DataFrame]) -> Path:
    fig, ax = plt.subplots(figsize=(14, 5))
    for tk, df in data.items():
        ret = np.log(df["Close"]).diff().dropna()
        rolling_vol = ret.rolling(78).std() * np.sqrt(78 * 252) * 100  # ~1 jour
        ax.plot(rolling_vol.index.tz_convert("UTC"), rolling_vol,
                label=tk, color=PALETTE[tk], lw=0.9, alpha=0.85)
    ax.set_title("Volatilité réalisée glissante (1 jour, annualisée)")
    ax.set_ylabel("Volatilité ann. (%)")
    ax.set_xlabel("Date (UTC)")
    ax.legend(ncol=5, loc="upper left", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "04_rolling_volatility.png"
    fig.savefig(out)
    plt.close(fig)
    return out

def plot_autocorrelation(data: dict[str, pd.DataFrame]) -> Path:
    """ACF des rendements et de leurs valeurs absolues (pour clustering vol)."""
    from statsmodels.tsa.stattools import acf
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lags = 40
    for tk, df in data.items():
        ret = np.log(df["Close"]).diff().dropna()
        ac_ret = acf(ret, nlags=lags, fft=True)
        ac_abs = acf(ret.abs(), nlags=lags, fft=True)
        axes[0].plot(range(lags + 1), ac_ret, label=tk, color=PALETTE[tk])
        axes[1].plot(range(lags + 1), ac_abs, label=tk, color=PALETTE[tk])
    for ax, title in zip(axes, ["ACF des rendements (≈ 0 attendu)",
                                "ACF des |rendements| (clustering vol)"]):
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(0.05, color="grey", linestyle="--", lw=0.6)
        ax.axhline(-0.05, color="grey", linestyle="--", lw=0.6)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Lag (bars)")
        ax.set_ylabel("Autocorrelation")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "05_autocorrelation.png"
    fig.savefig(out)
    plt.close(fig)
    return out

def plot_split_visual(data: dict[str, pd.DataFrame], oos_days: int = 12) -> Path:
    """Visualisation du split IS / OOS pour valider l'horizon."""
    fig, ax = plt.subplots(figsize=(14, 5))
    for tk, df in data.items():
        is_df, oos_df = split_is_oos(df, oos_days)
        norm = df["Close"] / df["Close"].iloc[0] * 100
        ax.plot(is_df.index.tz_convert("UTC"), norm.loc[is_df.index],
                color=PALETTE[tk], lw=0.8, alpha=0.5)
        ax.plot(oos_df.index.tz_convert("UTC"), norm.loc[oos_df.index],
                color=PALETTE[tk], lw=1.4, label=f"{tk} (OOS)")
    cutoff = oos_df.index.tz_convert("UTC").min()
    ax.axvline(cutoff, color="red", linestyle="--", lw=1.5, label="Cutoff IS/OOS")
    ax.set_title(f"Split IS / OOS — derniers {oos_days} jours en zone test")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel("Norm. Price (base 100)")
    ax.legend(ncol=3, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "06_is_oos_split.png"
    fig.savefig(out)
    plt.close(fig)
    return out

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    data = load_universe(LoaderConfig(mode="synthetic"))

    stats_df = descriptive_stats(data)
    stats_df.to_csv(TBL_DIR / "01_descriptive_stats.csv")
    print("\n=== STATISTIQUES DESCRIPTIVES ===")
    print(stats_df.round(3).to_string())

    print("\n=== GÉNÉRATION DES FIGURES ===")
    for fig_fn in [plot_prices_overview, plot_returns_distribution,
                   plot_volume_profile, plot_rolling_volatility,
                   plot_autocorrelation, plot_split_visual]:
        out = fig_fn(data)
        print(f"  ✓ {out}")

    print("\n=== SPLIT IS / OOS ===")
    for tk, df in data.items():
        is_df, oos_df = split_is_oos(df, oos_days=12)
        print(f"{tk:<10} IS={len(is_df):>5}  OOS={len(oos_df):>5}  "
              f"IS_days={is_df.index.normalize().nunique():>3}  "
              f"OOS_days={oos_df.index.normalize().nunique():>3}")

if __name__ == "__main__":
    main()
