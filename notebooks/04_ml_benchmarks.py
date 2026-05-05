"""
04_ml_benchmarks.py
===================

Entraînement et évaluation des 4 modèles classiques (OLS, Ridge, Lasso,
LightGBM) en tant que prédicteurs de Δ_{t+1}, suivi d'un backtest OOS
de la stratégie MLPredictionStrategy.

Comparaison vs baseline trend-following (Phase 3).

Outputs
-------
- results/tables/07_ml_regression_metrics.csv  (RMSE, R², DirAcc per model)
- results/tables/08_ml_oos_perf_per_model.csv  (Sharpe, Net Ret, MDD)
- results/tables/09_ml_vs_baseline.csv         (table consolidée)
- results/figures/11_ml_predictions_scatter.png
- results/figures/12_ml_equity_curves.png
- results/figures/13_ml_vs_baseline_bars.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import LoaderConfig, load_universe, split_is_oos
from src.engine import Backtester
from src.models_classical import (
    HAS_LIGHTGBM, predict, prepare_supervised_dataset, regression_metrics,
    train_models,
)
from src.portfolio import aggregate, make_weights
from src.strategy_baseline import TrendFollowingStrategy
from src.strategy_ml import MLPredictionStrategy
from src import metrics as perf_metrics

sns.set_theme(style="whitegrid", context="talk")
PALETTE = {"^GSPC": "#1f77b4", "^DJI": "#ff7f0e", "^FTSE": "#2ca02c",
           "^STOXX50E": "#d62728", "^N225": "#9467bd"}
MODEL_COLORS = {"Baseline": "#777777", "OLS": "#1f77b4", "Ridge": "#ff7f0e",
                "Lasso": "#2ca02c", "LightGBM": "#d62728"}
FIG_DIR = Path("results/figures")
TBL_DIR = Path("results/tables")

LOOKBACKS = [20, 78, 390]
ALPHA = 1.0
SL_SIGMA, TP_SIGMA, FLAT_N = 2.0, 3.0, 2


def bars_per_year_for(df):
    n_days = df.index.normalize().nunique()
    return int(252 * len(df) / max(n_days, 1))


def run_baseline_oos(oos_df, lookback, alpha, ticker):
    s = TrendFollowingStrategy(
        lookback=lookback, alpha=alpha,
        sl_sigma=SL_SIGMA, tp_sigma=TP_SIGMA, flat_n_bars_before_close=FLAT_N,
    )
    return Backtester(strategy=s, ticker=ticker).run(oos_df)


def run_ml_oos(oos_df, predictions, lookback, alpha, ticker, pred_weight=1.0):
    s = MLPredictionStrategy(
        predictions=predictions, lookback=lookback, alpha=alpha,
        pred_weight=pred_weight, sl_sigma=SL_SIGMA, tp_sigma=TP_SIGMA,
        flat_n_bars_before_close=FLAT_N,
    )
    return Backtester(strategy=s, ticker=ticker).run(oos_df)


# =============================================================================
# Main pipeline
# =============================================================================
def main():
    data = load_universe(LoaderConfig(mode="synthetic"))

    reg_metrics_rows = []
    perf_rows = []
    all_results: dict[str, dict[str, object]] = {}  # all_results[model][ticker] = result
    portfolio_per_model = {}

    print("\n" + "=" * 70)
    print("ML BENCHMARK PIPELINE")
    print("=" * 70)

    for tk, df in data.items():
        is_df, oos_df = split_is_oos(df, oos_days=12)
        bpy = bars_per_year_for(oos_df)
        n_days = oos_df.index.normalize().nunique()

        # 1) Préparation supervisée
        X_train, y_train, X_oos, y_oos, feature_cols = prepare_supervised_dataset(
            is_df, oos_df, lookbacks=LOOKBACKS, alpha=ALPHA,
        )
        if len(X_train) < 100:
            print(f"[skip {tk}] training set too small: {len(X_train)}")
            continue

        # 2) Training
        models = train_models(X_train, y_train)

        # 3) Predictions OOS + métriques régression
        preds_per_model = {}
        for name, mdl in models.items():
            y_hat = predict(mdl, X_oos)
            preds_per_model[name] = y_hat
            reg = regression_metrics(y_oos, y_hat)
            reg["Ticker"] = tk
            reg["Model"] = name
            reg_metrics_rows.append(reg)

        # 4) Backtest baseline (best params from grid done elsewhere — utilisons 78/1.0)
        baseline_res = run_baseline_oos(oos_df, lookback=78, alpha=ALPHA, ticker=tk)
        all_results.setdefault("Baseline", {})[tk] = baseline_res
        perf_rows.append({
            "Ticker": tk, "Model": "Baseline",
            **perf_metrics.performance_summary(
                baseline_res.returns_net, bars_per_year=bpy,
                n_trades=len(baseline_res.trades), n_trading_days=n_days,
            )
        })

        # 5) Backtest ML pour chaque modèle (pred_weight=1.0 = pur ML)
        for name, y_hat in preds_per_model.items():
            res = run_ml_oos(oos_df, y_hat, lookback=78, alpha=ALPHA,
                             ticker=tk, pred_weight=1.0)
            all_results.setdefault(name, {})[tk] = res
            perf_rows.append({
                "Ticker": tk, "Model": name,
                **perf_metrics.performance_summary(
                    res.returns_net, bars_per_year=bpy,
                    n_trades=len(res.trades), n_trading_days=n_days,
                )
            })

        print(f"  {tk:<10} done — n_train={len(X_train)}  n_oos={len(X_oos)}")

    # =====================================================================
    # Tableaux
    # =====================================================================
    reg_df = pd.DataFrame(reg_metrics_rows)
    reg_pivot = reg_df.pivot_table(index="Model", columns="Ticker",
                                    values=["RMSE", "DirAcc"])
    reg_df.to_csv(TBL_DIR / "07_ml_regression_metrics.csv", index=False,
                   float_format="%.5f")

    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(TBL_DIR / "08_ml_oos_perf_per_model.csv", index=False,
                    float_format="%.4f")

    # Synthèse : Sharpe par modèle × ticker
    sharpe_pivot = perf_df.pivot(index="Model", columns="Ticker",
                                  values="Sharpe").round(2)
    netret_pivot = perf_df.pivot(index="Model", columns="Ticker",
                                  values="Total Return").round(4)

    print("\n=== Sharpe OOS per model x ticker ===")
    print(sharpe_pivot.to_string())
    print("\n=== Total Return OOS per model x ticker ===")
    print(netret_pivot.to_string())

    # Portefeuille par modèle (uniform)
    print("\n=== Portfolio aggregation ===")
    port_summaries = []
    for name, results in all_results.items():
        weights = make_weights(list(results), method="uniform")
        port = aggregate(results, weights=weights)
        portfolio_per_model[name] = port
        bpy = int(np.mean([bars_per_year_for(r.bars) for r in results.values()]))
        n_days = int(np.mean([r.bars.index.normalize().nunique()
                               for r in results.values()]))
        s = perf_metrics.performance_summary(
            port.returns_net, bars_per_year=bpy,
            n_trades=sum(len(r.trades) for r in results.values()),
            n_trading_days=n_days,
        )
        s["Model"] = name
        port_summaries.append(s)
        print(f"  {name:<10} NetRet={s['Total Return']:>+7.2%}  "
              f"Sharpe={s['Sharpe']:>+5.2f}  "
              f"MDD={s['Max DD']:>+6.2%}  "
              f"Trades/d={s['Avg Daily Trades']:>5.1f}")

    port_df = pd.DataFrame(port_summaries).set_index("Model")
    port_df.to_csv(TBL_DIR / "09_ml_vs_baseline_portfolio.csv",
                    float_format="%.4f")

    # =====================================================================
    # Figures
    # =====================================================================
    plot_predictions_scatter(reg_df, perf_df)
    plot_equity_curves(portfolio_per_model)
    plot_summary_bars(port_df)


def plot_predictions_scatter(reg_df, perf_df):
    """Scatter : DirAcc régression vs Sharpe trading. Le 'jump' du LSTM
    devra apparaître ici."""
    fig, ax = plt.subplots(figsize=(8, 6))
    merged = reg_df.merge(perf_df[["Ticker", "Model", "Sharpe"]],
                           on=["Ticker", "Model"])
    for model, sub in merged.groupby("Model"):
        ax.scatter(sub["DirAcc"], sub["Sharpe"], s=120,
                   color=MODEL_COLORS.get(model, "grey"),
                   label=model, alpha=0.8, edgecolors="black", lw=0.6)
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(0.5, color="black", lw=0.5, linestyle="--")
    ax.set_xlabel("Directional Accuracy (regression)")
    ax.set_ylabel("Sharpe OOS (trading)")
    ax.set_title("Régression → trading : ce qui prédit ne trade pas toujours")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "11_ml_predictions_scatter.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


def plot_equity_curves(portfolio_per_model):
    """Equity curves OOS portfolio par modèle."""
    fig, ax = plt.subplots(figsize=(14, 6))
    for name, port in portfolio_per_model.items():
        ax.plot(port.equity_net.index, port.equity_net.values,
                lw=2.0, label=name, color=MODEL_COLORS.get(name, "black"))
    ax.axhline(1.0, color="grey", linestyle="--", lw=0.8)
    ax.set_ylabel("Equity (base 1)")
    ax.set_xlabel("Date (UTC)")
    ax.set_title("OOS portfolio equity — ML benchmarks vs baseline")
    ax.legend(loc="best", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "12_ml_equity_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


def plot_summary_bars(port_df):
    """Barchart Sharpe + Net Ret par modèle."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sharpe = port_df["Sharpe"].sort_values()
    colors = [MODEL_COLORS.get(m, "grey") for m in sharpe.index]
    axes[0].barh(sharpe.index, sharpe.values, color=colors,
                  edgecolor="black", lw=0.6)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_xlabel("Sharpe ratio (OOS portfolio)")
    axes[0].set_title("Sharpe annualisé OOS")
    axes[0].grid(alpha=0.3, axis="x")

    ret = port_df["Total Return"].sort_values()
    colors = [MODEL_COLORS.get(m, "grey") for m in ret.index]
    axes[1].barh(ret.index, ret.values * 100, color=colors,
                  edgecolor="black", lw=0.6)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_xlabel("Total Return (%) OOS")
    axes[1].set_title("Rendement total OOS")
    axes[1].grid(alpha=0.3, axis="x")
    fig.tight_layout()
    out = FIG_DIR / "13_ml_vs_baseline_bars.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


if __name__ == "__main__":
    main()
