"""
05_lstm_and_consolidation.py
============================

Phase 5 : entraînement du LSTM E-TRENDS asset-by-asset + backtest OOS.
Phase 6 : consolidation cross-sectional vs Baseline / OLS / Ridge / Lasso /
LightGBM. Production des tableaux et figures finales pour le rapport.

Outputs
-------
- results/tables/10_lstm_per_asset.csv
- results/tables/11_consolidated_perf.csv
- results/tables/12_brief_perf_matrix_final.csv
- results/figures/14_lstm_training_curves.png
- results/figures/15_consolidated_equity_curves.png
- results/figures/16_consolidated_sharpe_grid.png
- results/figures/17_consolidated_summary.png
- results/figures/18_pnl_gain_vs_baseline.png  (replication of Table 4 du papier)
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

from src.data_loader import LoaderConfig, load_universe, split_is_oos
from src.engine import Backtester
from src.model_lstm import LSTMTrainer
from src.models_classical import (
    prepare_supervised_dataset, predict, regression_metrics, train_models,
)
from src.portfolio import aggregate, make_weights
from src.strategy_baseline import TrendFollowingStrategy
from src.strategy_ml import MLPredictionStrategy
from src import metrics as perf_metrics

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150,
                     "savefig.bbox": "tight"})
PALETTE = {"^GSPC": "#1f77b4", "^DJI": "#ff7f0e", "^FTSE": "#2ca02c",
           "^STOXX50E": "#d62728", "^N225": "#9467bd"}
MODEL_COLORS = {"Baseline": "#777777", "OLS": "#1f77b4", "Ridge": "#ff7f0e",
                "Lasso": "#2ca02c", "LightGBM": "#d62728", "LSTM": "#9467bd"}
FIG_DIR = Path("results/figures")
TBL_DIR = Path("results/tables")

# Hyperparams baseline & ML
BASELINE_LOOKBACK, BASELINE_ALPHA = 78, 1.0
SL_SIGMA, TP_SIGMA, FLAT_N = 2.0, 3.0, 2

# Hyperparams LSTM (E-TRENDS adapté intraday)
LSTM_PARAMS = dict(
    lookback=50, hidden_dim=64, num_layers=2, dropout=0.2,
    lr=1e-3, batch_size=64, max_epochs=40, patience=8,
    loss_type="mse",
)


def bars_per_year_for(df):
    n_days = df.index.normalize().nunique()
    return int(252 * len(df) / max(n_days, 1))


def split_train_val(X: pd.DataFrame, y: pd.Series, val_frac: float = 0.15):
    cut = int(len(X) * (1.0 - val_frac))
    return X.iloc[:cut], y.iloc[:cut], X.iloc[cut:], y.iloc[cut:]


def run_baseline(oos_df, ticker):
    s = TrendFollowingStrategy(
        lookback=BASELINE_LOOKBACK, alpha=BASELINE_ALPHA,
        sl_sigma=SL_SIGMA, tp_sigma=TP_SIGMA, flat_n_bars_before_close=FLAT_N,
    )
    return Backtester(strategy=s, ticker=ticker).run(oos_df)


def run_ml(oos_df, predictions, ticker):
    s = MLPredictionStrategy(
        predictions=predictions, lookback=BASELINE_LOOKBACK, alpha=BASELINE_ALPHA,
        pred_weight=1.0, sl_sigma=SL_SIGMA, tp_sigma=TP_SIGMA,
        flat_n_bars_before_close=FLAT_N,
    )
    return Backtester(strategy=s, ticker=ticker).run(oos_df)


# =============================================================================
# Phase 5 : LSTM training + backtest
# =============================================================================
def train_lstm_and_predict(X_train, y_train, X_oos, y_oos, ticker, save_curves=True):
    """Entraîne un LSTM E-TRENDS sur un actif et retourne les prédictions
    OOS alignées sur l'index d'origine de X_oos."""
    X_tr, y_tr, X_va, y_va = split_train_val(X_train, y_train, val_frac=0.15)

    # Scaling : fit sur train, apply partout
    sc = StandardScaler().fit(X_tr.values)
    X_tr_s = sc.transform(X_tr.values).clip(-5, 5).astype("float32")
    X_va_s = sc.transform(X_va.values).clip(-5, 5).astype("float32")
    X_oos_s = sc.transform(X_oos.values).clip(-5, 5).astype("float32")
    y_tr_a = y_tr.values.astype("float32")
    y_va_a = y_va.values.astype("float32")

    trainer = LSTMTrainer(input_dim=X_tr_s.shape[1], **LSTM_PARAMS)
    t0 = time.time()
    trainer.fit(X_tr_s, y_tr_a, X_va_s, y_va_a, verbose=False)
    elapsed = time.time() - t0
    print(f"  {ticker:<10} LSTM fit: {elapsed:.1f}s, "
          f"{len(trainer.history['train'])} epochs, "
          f"best_val={min(trainer.history['val']):.5f}")

    # Predict on OOS, then reindex to X_oos.index (filling early NaNs with 0)
    preds = trainer.predict(X_oos_s, X_oos.index)
    return preds, trainer


def plot_lstm_training_curves(curves_per_asset):
    fig, axes = plt.subplots(1, len(curves_per_asset),
                              figsize=(4 * len(curves_per_asset), 4),
                              sharey=True)
    if len(curves_per_asset) == 1:
        axes = [axes]
    for ax, (tk, hist) in zip(axes, curves_per_asset.items()):
        ax.plot(hist["train"], label="train", color="navy", lw=1.5)
        ax.plot(hist["val"], label="val", color="darkorange", lw=1.5)
        ax.set_title(tk, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Loss (MSE)")
    fig.suptitle("LSTM training curves — early stopping per asset", y=1.04)
    fig.tight_layout()
    out = FIG_DIR / "14_lstm_training_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  → {out}")


# =============================================================================
# Main consolidation
# =============================================================================
def main():
    data = load_universe(LoaderConfig(mode="synthetic"))

    # Stockage : results[model][ticker] -> BacktestResult
    results = {m: {} for m in ["Baseline", "OLS", "Ridge", "Lasso",
                                 "LightGBM", "LSTM"]}
    perf_rows = []
    reg_rows = []
    curves = {}

    print("\n" + "=" * 70)
    print("PHASE 5 : LSTM TRAINING + BACKTEST")
    print("=" * 70)

    for tk, df in data.items():
        is_df, oos_df = split_is_oos(df, oos_days=12)
        bpy = bars_per_year_for(oos_df)
        n_days = oos_df.index.normalize().nunique()

        # Préparation supervisée (commune à tous les modèles)
        X_train, y_train, X_oos, y_oos, fcols = prepare_supervised_dataset(
            is_df, oos_df, lookbacks=[20, 78, 390], alpha=1.0,
        )

        # Modèles classiques
        clf_models = train_models(X_train, y_train)

        # LSTM
        lstm_preds, lstm_trainer = train_lstm_and_predict(
            X_train, y_train, X_oos, y_oos, tk,
        )
        curves[tk] = lstm_trainer.history

        # Métriques régression OOS pour tous les modèles
        for name, mdl in clf_models.items():
            y_hat = predict(mdl, X_oos)
            reg = regression_metrics(y_oos, y_hat)
            reg_rows.append({"Ticker": tk, "Model": name, **reg})

        # LSTM : aligner avec y_oos (predict commence à `lookback - 1`)
        lstm_aligned = lstm_preds.reindex(y_oos.index).dropna()
        if len(lstm_aligned) > 0:
            y_oos_lstm = y_oos.reindex(lstm_aligned.index)
            reg = regression_metrics(y_oos_lstm, lstm_aligned)
            reg_rows.append({"Ticker": tk, "Model": "LSTM", **reg})

        # ===== Backtests =====
        # Baseline
        baseline_res = run_baseline(oos_df, tk)
        results["Baseline"][tk] = baseline_res
        perf_rows.append({
            "Ticker": tk, "Model": "Baseline",
            **perf_metrics.performance_summary(
                baseline_res.returns_net, bars_per_year=bpy,
                n_trades=len(baseline_res.trades), n_trading_days=n_days,
            )
        })
        # ML classiques
        for name, mdl in clf_models.items():
            y_hat = predict(mdl, X_oos)
            res = run_ml(oos_df, y_hat, tk)
            results[name][tk] = res
            perf_rows.append({
                "Ticker": tk, "Model": name,
                **perf_metrics.performance_summary(
                    res.returns_net, bars_per_year=bpy,
                    n_trades=len(res.trades), n_trading_days=n_days,
                )
            })
        # LSTM
        res = run_ml(oos_df, lstm_preds, tk)
        results["LSTM"][tk] = res
        perf_rows.append({
            "Ticker": tk, "Model": "LSTM",
            **perf_metrics.performance_summary(
                res.returns_net, bars_per_year=bpy,
                n_trades=len(res.trades), n_trading_days=n_days,
            )
        })

    # =====================================================================
    # Phase 6 : tableaux consolidés
    # =====================================================================
    print("\n" + "=" * 70)
    print("PHASE 6 : CROSS-SECTIONAL CONSOLIDATION")
    print("=" * 70)

    perf_df = pd.DataFrame(perf_rows)
    reg_df = pd.DataFrame(reg_rows)

    # LSTM per asset
    lstm_table = perf_df[perf_df["Model"] == "LSTM"].set_index("Ticker")
    lstm_table.to_csv(TBL_DIR / "10_lstm_per_asset.csv", float_format="%.4f")

    # Sharpe pivot complet
    sharpe_pivot = (perf_df.pivot(index="Model", columns="Ticker",
                                    values="Sharpe").round(2))
    netret_pivot = (perf_df.pivot(index="Model", columns="Ticker",
                                    values="Total Return").round(4))
    print("\n=== SHARPE OOS — model × ticker ===")
    print(sharpe_pivot.to_string())
    print("\n=== TOTAL RETURN OOS — model × ticker ===")
    print(netret_pivot.to_string())

    # Portefeuille uniform par modèle
    print("\n=== PORTFOLIO (uniform weights) ===")
    portfolio_per_model = {}
    rows_port = []
    for name, res_dict in results.items():
        if not res_dict:
            continue
        weights = make_weights(list(res_dict), method="uniform")
        port = aggregate(res_dict, weights=weights)
        portfolio_per_model[name] = port
        bpy_p = int(np.mean([bars_per_year_for(r.bars)
                              for r in res_dict.values()]))
        n_days_p = int(np.mean([r.bars.index.normalize().nunique()
                                  for r in res_dict.values()]))
        s = perf_metrics.performance_summary(
            port.returns_net, bars_per_year=bpy_p,
            n_trades=sum(len(r.trades) for r in res_dict.values()),
            n_trading_days=n_days_p,
        )
        s["Model"] = name
        rows_port.append(s)
        print(f"  {name:<10} NetRet={s['Total Return']:>+7.2%}  "
              f"Sharpe={s['Sharpe']:>+5.2f}  "
              f"MDD={s['Max DD']:>+6.2%}  "
              f"Trades/d={s['Avg Daily Trades']:>5.1f}")
    port_df = pd.DataFrame(rows_port).set_index("Model")

    # ===== Table consolidée principale =====
    consolidated = (perf_df[["Model", "Ticker", "Total Return", "Sharpe",
                              "Max DD", "N Trades", "Avg Daily Trades"]])
    consolidated.to_csv(TBL_DIR / "11_consolidated_perf.csv", index=False,
                        float_format="%.4f")

    # ===== Matrice de performance OOS finale du brief =====
    # Pour chaque actif, on prend le LSTM ; portfolio = LSTM agrégé
    brief_matrix = (perf_df[perf_df["Model"] == "LSTM"]
                    .set_index("Ticker")
                    [["Total Return", "Sharpe", "Max DD", "Avg Daily Trades"]])
    brief_matrix.columns = ["Net Return", "Ann. Sharpe", "Max DD", "Avg Daily Trades"]
    if "LSTM" in portfolio_per_model:
        p = port_df.loc["LSTM"]
        brief_matrix.loc["PORTFOLIO"] = pd.Series({
            "Net Return": p["Total Return"],
            "Ann. Sharpe": p["Sharpe"],
            "Max DD": p["Max DD"],
            "Avg Daily Trades": p["Avg Daily Trades"],
        })
    print("\n=== BRIEF PERFORMANCE MATRIX (LSTM strategy) ===")
    print(brief_matrix.round(4).to_string())
    brief_matrix.to_csv(TBL_DIR / "12_brief_perf_matrix_final.csv",
                        float_format="%.4f")

    # ===== PnL Gain table (replique Table 4 du papier E-TRENDS) =====
    pnl_gain = pd.DataFrame()
    baseline_ret = perf_df[perf_df["Model"] == "Baseline"].set_index("Ticker")["Total Return"]
    for model in ["LSTM", "OLS", "Ridge", "Lasso", "LightGBM"]:
        m_ret = perf_df[perf_df["Model"] == model].set_index("Ticker")["Total Return"]
        pnl_gain[model] = (m_ret - baseline_ret).round(4)
    pnl_gain.loc["TOTAL"] = pnl_gain.sum().round(4)
    print("\n=== PNL GAIN vs BASELINE (Table 4 E-TRENDS replication) ===")
    print(pnl_gain.to_string())
    pnl_gain.to_csv(TBL_DIR / "13_pnl_gain_vs_baseline.csv",
                     float_format="%.4f")

    # =====================================================================
    # Figures
    # =====================================================================
    plot_lstm_training_curves(curves)
    plot_consolidated_equity(portfolio_per_model)
    plot_consolidated_sharpe_grid(sharpe_pivot)
    plot_consolidated_summary(port_df)
    plot_pnl_gain_heatmap(pnl_gain)

    print("\n✓ Phases 5+6 terminées.")


def plot_consolidated_equity(portfolio_per_model):
    fig, ax = plt.subplots(figsize=(14, 6.5))
    for name, port in portfolio_per_model.items():
        lw = 3.0 if name == "LSTM" else (2.0 if name == "Baseline" else 1.4)
        alpha = 1.0 if name in ("LSTM", "Baseline") else 0.7
        ax.plot(port.equity_net.index, port.equity_net.values,
                lw=lw, alpha=alpha, label=name,
                color=MODEL_COLORS.get(name, "black"))
    ax.axhline(1.0, color="grey", linestyle="--", lw=0.8)
    ax.set_ylabel("Equity (base 1)")
    ax.set_xlabel("Date (UTC)")
    ax.set_title("OOS portfolio equity — all models (uniform weighting)")
    ax.legend(loc="best", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "15_consolidated_equity_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  → {out}")


def plot_consolidated_sharpe_grid(sharpe_pivot):
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(sharpe_pivot, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, ax=ax, vmin=-7, vmax=7,
                cbar_kws={"label": "Sharpe ratio"})
    ax.set_title("Sharpe OOS — model × ticker")
    fig.tight_layout()
    out = FIG_DIR / "16_consolidated_sharpe_grid.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  → {out}")


def plot_consolidated_summary(port_df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics_to_plot = [("Sharpe", "Sharpe ratio"),
                        ("Total Return", "Total Return (%)"),
                        ("Max DD", "Max Drawdown (%)")]
    for ax, (col, label) in zip(axes, metrics_to_plot):
        srs = port_df[col].sort_values()
        if "Return" in col or "DD" in col:
            srs = srs * 100.0
        colors = [MODEL_COLORS.get(m, "grey") for m in srs.index]
        ax.barh(srs.index, srs.values, color=colors, edgecolor="black", lw=0.6)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(label)
        ax.grid(alpha=0.3, axis="x")
    fig.suptitle("OOS portfolio — Final summary", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "17_consolidated_summary.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  → {out}")


def plot_pnl_gain_heatmap(pnl_gain):
    """Heatmap PnL Gain vs baseline. Rouge = pire que baseline,
    Vert = mieux. Inspiré de la Table 4 du papier E-TRENDS."""
    df = pnl_gain.drop("TOTAL", errors="ignore") * 100.0
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(df))))
    sns.heatmap(df, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, ax=ax, vmin=-5, vmax=5,
                cbar_kws={"label": "PnL Gain vs Baseline (%)"})
    ax.set_title("PnL Gain vs Baseline — model × ticker")
    fig.tight_layout()
    out = FIG_DIR / "18_pnl_gain_vs_baseline.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  → {out}")


if __name__ == "__main__":
    main()
