"""
03_baseline_strategy.py
=======================

Phase 3 : grille de recherche IS + évaluation OOS de la stratégie
trend-following baseline sur les 5 indices.

Procédure
---------
1. Pour chaque actif, split chronologique IS (49 jours) / OOS (12 jours).
2. Grid search sur l'IS : (lookback, alpha) ∈ {20, 78, 390} × {0.5, 1.0, 2.0}.
   Critère : Sharpe net annualisé.
3. Best params figés par actif (pas de péché de lookahead : on n'a vu que l'IS).
4. Backtest OOS avec ces best params → matrice de performance.
5. Agrégation portfolio + figures.

Outputs
-------
- results/tables/03_grid_search_is.csv
- results/tables/04_oos_performance_per_asset.csv
- results/tables/05_oos_performance_portfolio.csv
- results/figures/08_grid_search_heatmap.png
- results/figures/09_baseline_oos_equity.png
- results/figures/10_baseline_signal_vs_price.png
"""
from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import LoaderConfig, UNIVERSE, load_universe, split_is_oos
from src.engine import Backtester
from src.portfolio import aggregate, make_weights
from src.strategy_baseline import TrendFollowingStrategy
from src import metrics

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150,
                     "savefig.bbox": "tight"})
PALETTE = {"^GSPC": "#1f77b4", "^DJI": "#ff7f0e", "^FTSE": "#2ca02c",
           "^STOXX50E": "#d62728", "^N225": "#9467bd"}
FIG_DIR = Path("results/figures")
TBL_DIR = Path("results/tables")

# Grille de recherche
LOOKBACKS = [20, 78, 390]    # ~1.5h, 1 jour US, 5 jours
ALPHAS = [0.5, 1.0, 2.0]
SL_SIGMA = 2.0
TP_SIGMA = 3.0
FLAT_N_BARS = 2              # ferme 10 minutes avant la cloche


def bars_per_year_for(df: pd.DataFrame) -> int:
    n_days = df.index.normalize().nunique()
    return int(252 * len(df) / max(n_days, 1))


def run_strategy(df: pd.DataFrame, lookback: int, alpha: float,
                 ticker: str = "ASSET"):
    strat = TrendFollowingStrategy(
        lookback=lookback, alpha=alpha,
        sl_sigma=SL_SIGMA, tp_sigma=TP_SIGMA,
        flat_n_bars_before_close=FLAT_N_BARS,
    )
    bt = Backtester(strategy=strat, initial_equity=1.0, ticker=ticker)
    return bt.run(df)


# =============================================================================
# Étape 1 : grille IS
# =============================================================================
def grid_search_is(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("GRID SEARCH IN-SAMPLE")
    print("=" * 70)
    rows = []
    for tk, df in data.items():
        is_df, _ = split_is_oos(df, oos_days=12)
        bpy = bars_per_year_for(is_df)
        n_days = is_df.index.normalize().nunique()

        for lb, alpha in itertools.product(LOOKBACKS, ALPHAS):
            try:
                res = run_strategy(is_df, lb, alpha, ticker=tk)
                summary = metrics.performance_summary(
                    res.returns_net, bars_per_year=bpy,
                    n_trades=len(res.trades), n_trading_days=n_days,
                )
                rows.append({
                    "Ticker": tk, "lookback": lb, "alpha": alpha,
                    **summary,
                })
            except Exception as e:
                print(f"  fail {tk} lb={lb} alpha={alpha}: {e}")

    grid = pd.DataFrame(rows)
    grid.to_csv(TBL_DIR / "03_grid_search_is.csv", index=False,
                float_format="%.4f")

    print("\nMeilleur (lookback, alpha) par actif (critère Sharpe net IS) :\n")
    best_per_asset = (grid.sort_values("Sharpe", ascending=False)
                          .groupby("Ticker").first()
                          .reset_index()
                          [["Ticker", "lookback", "alpha", "Sharpe",
                            "Total Return", "Max DD", "N Trades"]])
    print(best_per_asset.to_string(index=False))
    return grid


def plot_grid_heatmap(grid: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, len(grid["Ticker"].unique()),
                              figsize=(4.5 * len(grid["Ticker"].unique()), 4),
                              sharey=True)
    for ax, tk in zip(axes, sorted(grid["Ticker"].unique())):
        sub = grid[grid["Ticker"] == tk].pivot(
            index="lookback", columns="alpha", values="Sharpe")
        sns.heatmap(sub, annot=True, fmt=".2f", cmap="RdYlGn",
                    center=0, ax=ax, cbar=ax is axes[-1],
                    vmin=-3, vmax=3)
        ax.set_title(tk, fontsize=12)
        ax.set_xlabel("alpha")
    axes[0].set_ylabel("lookback")
    fig.suptitle("Grid search IS — Sharpe net annualisé", y=1.04)
    fig.tight_layout()
    out = FIG_DIR / "08_grid_search_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# Étape 2 : évaluation OOS avec best params
# =============================================================================
def evaluate_oos(data: dict[str, pd.DataFrame], grid: pd.DataFrame):
    print("\n" + "=" * 70)
    print("OUT-OF-SAMPLE EVALUATION")
    print("=" * 70)

    best_params = (grid.sort_values("Sharpe", ascending=False)
                       .groupby("Ticker").first()
                       [["lookback", "alpha"]].to_dict(orient="index"))

    results_oos = {}
    summaries = {}
    for tk, df in data.items():
        _, oos_df = split_is_oos(df, oos_days=12)
        lb = int(best_params[tk]["lookback"])
        alpha = float(best_params[tk]["alpha"])
        res = run_strategy(oos_df, lb, alpha, ticker=tk)
        bpy = bars_per_year_for(oos_df)
        n_days = oos_df.index.normalize().nunique()
        s = metrics.performance_summary(
            res.returns_net, bars_per_year=bpy,
            n_trades=len(res.trades), n_trading_days=n_days,
        )
        s["lookback"] = lb
        s["alpha"] = alpha
        results_oos[tk] = res
        summaries[tk] = s
        print(f"  {tk:<10} lb={lb:>3} α={alpha:>3.1f}  "
              f"NetRet={s['Total Return']:>+7.2%}  "
              f"Sharpe={s['Sharpe']:>+5.2f}  "
              f"MDD={s['Max DD']:>+6.2%}  "
              f"Trades/d={s['Avg Daily Trades']:>5.1f}")

    perf_df = pd.DataFrame(summaries).T
    cols = ["lookback", "alpha", "Total Return", "Ann. Return", "Ann. Vol",
            "Sharpe", "Sortino", "Max DD", "Calmar", "Hit Ratio",
            "N Trades", "Avg Daily Trades"]
    perf_df = perf_df[cols]
    perf_df.to_csv(TBL_DIR / "04_oos_performance_per_asset.csv",
                   float_format="%.4f")
    return results_oos, perf_df


# =============================================================================
# Étape 3 : portfolio aggregation (matrice du brief)
# =============================================================================
def aggregate_portfolio(results_oos, perf_df):
    weights = make_weights(list(results_oos), method="uniform")
    port = aggregate(results_oos, weights=weights)

    bpy = int(np.mean([bars_per_year_for(r.bars) for r in results_oos.values()]))
    n_days = int(np.mean([r.bars.index.normalize().nunique()
                           for r in results_oos.values()]))
    p_summary = metrics.performance_summary(
        port.returns_net, bars_per_year=bpy,
        n_trades=sum(len(r.trades) for r in results_oos.values()),
        n_trading_days=n_days,
    )
    print(f"\n  PORTFOLIO  weights=uniform  "
          f"NetRet={p_summary['Total Return']:>+7.2%}  "
          f"Sharpe={p_summary['Sharpe']:>+5.2f}  "
          f"MDD={p_summary['Max DD']:>+6.2%}")

    p_summary["lookback"] = np.nan
    p_summary["alpha"] = np.nan
    p_df = pd.DataFrame([p_summary], index=["PORTFOLIO"])
    p_df.to_csv(TBL_DIR / "05_oos_performance_portfolio.csv",
                float_format="%.4f")
    return port, p_summary


# =============================================================================
# Visualisations
# =============================================================================
def plot_oos_equity(results_oos, port) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1]})
    for tk, r in results_oos.items():
        eq = r.equity_net
        idx = eq.index.tz_convert("UTC") if eq.index.tz else eq.index
        axes[0].plot(idx, eq.values, label=tk, color=PALETTE[tk],
                     lw=1.2, alpha=0.8)
    axes[0].plot(port.equity_net.index, port.equity_net.values,
                 color="black", lw=2.4, label="Portfolio (uniform)")
    axes[0].axhline(1.0, color="grey", linestyle="--", lw=0.8)
    axes[0].set_ylabel("Equity (base 1)")
    axes[0].set_title("Baseline trend-following — OOS equity curves")
    axes[0].legend(ncol=3, loc="best", fontsize=10)
    axes[0].grid(alpha=0.3)

    eq = port.equity_net
    dd = eq / eq.cummax() - 1.0
    axes[1].fill_between(dd.index, dd.values, 0, color="red", alpha=0.3)
    axes[1].plot(dd.index, dd.values, color="darkred", lw=1.0)
    axes[1].set_ylabel("Drawdown (portfolio)")
    axes[1].set_xlabel("Date (UTC)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "09_baseline_oos_equity.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_signal_vs_price(data, results_oos, grid, ticker="^GSPC") -> Path:
    """Visualise le signal et les positions prises sur OOS pour un actif.
    Aide à raconter l'histoire dans le rapport."""
    _, oos_df = split_is_oos(data[ticker], oos_days=12)
    best = (grid[grid["Ticker"] == ticker]
            .sort_values("Sharpe", ascending=False).iloc[0])
    lb = int(best["lookback"])
    alpha = float(best["alpha"])

    # Re-run pour récupérer le signal
    strat = TrendFollowingStrategy(
        lookback=lb, alpha=alpha,
        sl_sigma=SL_SIGMA, tp_sigma=TP_SIGMA,
        flat_n_bars_before_close=FLAT_N_BARS,
    )
    strat.set_context(oos_df)
    signal = strat._signal

    res = results_oos[ticker]
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1, 1]})

    idx = oos_df.index.tz_convert("UTC")
    axes[0].plot(idx, oos_df["Close"], color=PALETTE[ticker],
                  lw=1.2, label="Close")
    axes[0].set_ylabel("Price")
    axes[0].set_title(f"{ticker} OOS — lookback={lb}, alpha={alpha}")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.3)

    axes[1].plot(idx, signal.values, color="purple", lw=0.8,
                  label="Signal (tanh t-stat)")
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_ylabel("Signal")
    axes[1].set_ylim(-1.1, 1.1)
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="best")

    pos = res.positions
    axes[2].fill_between(idx, 0, pos.values, where=pos.values > 0,
                          color="green", alpha=0.4, step="post", label="Long")
    axes[2].fill_between(idx, 0, pos.values, where=pos.values < 0,
                          color="red", alpha=0.4, step="post", label="Short")
    axes[2].set_ylabel("Position")
    axes[2].set_xlabel("Date (UTC)")
    axes[2].set_ylim(-1.5, 1.5)
    axes[2].legend(loc="best")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    out = FIG_DIR / "10_baseline_signal_vs_price.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# Main
# =============================================================================
def main():
    data = load_universe(LoaderConfig(mode="synthetic"))

    grid = grid_search_is(data)
    plot_grid_heatmap(grid)

    results_oos, perf_df = evaluate_oos(data, grid)
    port, p_summary = aggregate_portfolio(results_oos, perf_df)

    plot_oos_equity(results_oos, port)
    plot_signal_vs_price(data, results_oos, grid)

    print("\n=== MATRICE DE PERFORMANCE OOS (brief) ===")
    matrix = perf_df[["Total Return", "Sharpe", "Max DD",
                       "Avg Daily Trades"]].copy()
    matrix.columns = ["Net Return", "Ann. Sharpe", "Max DD", "Avg Daily Trades"]
    matrix.loc["PORTFOLIO"] = pd.Series({
        "Net Return": p_summary["Total Return"],
        "Ann. Sharpe": p_summary["Sharpe"],
        "Max DD": p_summary["Max DD"],
        "Avg Daily Trades": p_summary["Avg Daily Trades"],
    })
    print(matrix.round(4).to_string())
    matrix.to_csv(TBL_DIR / "06_brief_perf_matrix.csv", float_format="%.4f")
    print(f"\n→ Saved {TBL_DIR / '06_brief_perf_matrix.csv'}")


if __name__ == "__main__":
    main()
