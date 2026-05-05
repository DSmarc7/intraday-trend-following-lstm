"""
Smoke-test end-to-end : Buy & Hold individuel + portefeuille uniform-weighted.

Sert à valider visuellement la cohérence engine + portfolio + métriques avant
de plonger dans la stratégie active.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import LoaderConfig, UNIVERSE, load_universe, split_is_oos
from src.engine import Backtester, BuyAndHoldStrategy
from src.portfolio import aggregate, make_weights
from src import metrics

sns.set_theme(style="whitegrid", context="talk")
PALETTE = {"^GSPC": "#1f77b4", "^DJI": "#ff7f0e", "^FTSE": "#2ca02c",
           "^STOXX50E": "#d62728", "^N225": "#9467bd"}
FIG_DIR = Path("results/figures")
TBL_DIR = Path("results/tables")


def bars_per_year_for(ticker: str, df: pd.DataFrame) -> int:
    """Estime bars/year à partir des données réelles."""
    n_days = df.index.normalize().nunique()
    return int(252 * len(df) / max(n_days, 1))


def main():
    data = load_universe(LoaderConfig(mode="synthetic"))

    results, summaries = {}, {}
    print("\n=== BUY & HOLD per asset ===")
    for tk, df in data.items():
        bt = Backtester(strategy=BuyAndHoldStrategy(),
                        initial_equity=1.0, ticker=tk)
        result = bt.run(df)
        results[tk] = result
        bpy = bars_per_year_for(tk, df)
        summary = metrics.performance_summary(
            result.returns_net, bars_per_year=bpy,
            n_trades=len(result.trades),
            n_trading_days=df.index.normalize().nunique(),
        )
        summaries[tk] = summary
        print(f"  {tk:<10} TotalRet={summary['Total Return']:>+7.2%}  "
              f"Sharpe={summary['Sharpe']:>+5.2f}  MDD={summary['Max DD']:>+6.2%}  "
              f"Trades={int(summary['N Trades'])}")

    # Portefeuille uniforme
    print("\n=== PORTFOLIO (uniform weights) ===")
    weights = make_weights(list(data), method="uniform")
    port = aggregate(results, weights=weights)
    bpy = int(np.mean([bars_per_year_for(tk, data[tk]) for tk in data]))
    n_days = max(df.index.normalize().nunique() for df in data.values())
    p_summary = metrics.performance_summary(
        port.returns_net, bars_per_year=bpy,
        n_trades=sum(len(r.trades) for r in results.values()),
        n_trading_days=n_days,
    )
    print(f"  Portfolio  TotalRet={p_summary['Total Return']:>+7.2%}  "
          f"Sharpe={p_summary['Sharpe']:>+5.2f}  MDD={p_summary['Max DD']:>+6.2%}")

    # Tableau de perf
    perf_df = pd.DataFrame(summaries).T
    perf_df.loc["PORTFOLIO"] = pd.Series(p_summary)
    perf_df.to_csv(TBL_DIR / "02_buyhold_performance.csv", float_format="%.4f")
    print(f"\n→ Saved {TBL_DIR / '02_buyhold_performance.csv'}")

    # Figure : equity curves
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1]})
    for tk, r in results.items():
        eq = r.equity_net
        idx = eq.index.tz_convert("UTC") if eq.index.tz else eq.index
        axes[0].plot(idx, eq.values, label=tk,
                     color=PALETTE[tk], lw=1.0, alpha=0.8)
    eq_idx = port.equity_net.index
    axes[0].plot(eq_idx, port.equity_net.values, color="black",
                 lw=2.2, label="Portfolio (uniform)")
    axes[0].axhline(1.0, color="grey", linestyle="--", lw=0.8)
    axes[0].set_ylabel("Equity (base 1)")
    axes[0].set_title("Buy & Hold benchmark — engine sanity check")
    axes[0].legend(ncol=3, loc="upper left", fontsize=10)
    axes[0].grid(alpha=0.3)

    # Drawdown de la courbe portfolio
    eq = port.equity_net
    dd = eq / eq.cummax() - 1.0
    axes[1].fill_between(dd.index, dd.values, 0, color="red", alpha=0.3)
    axes[1].plot(dd.index, dd.values, color="darkred", lw=1.0)
    axes[1].set_ylabel("Drawdown")
    axes[1].set_xlabel("Date (UTC)")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out = FIG_DIR / "07_buyhold_sanity_check.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"→ Saved {out}")


if __name__ == "__main__":
    main()
