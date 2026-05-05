"""
06_export_for_webapp.py
=======================

Exporte les résultats backtest en JSON pour la webapp Highcharts.

Output : webapp/data/dashboard.json contenant :
    - candlesticks per ticker (OHLC + volume)
    - positions overlay per ticker (Baseline / LSTM)
    - equity curves per (model, ticker)
    - portfolio equity per model
    - performance metrics tables
    - PnL gain matrix

Pour des raisons de taille, on ne stocke QUE l'OOS (12 derniers jours)
dans la webapp, ce qui suffit pour la démo et garde le JSON < 5 MB.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import LoaderConfig, UNIVERSE, load_universe, split_is_oos
from src.engine import Backtester
from src.model_lstm import LSTMTrainer
from src.models_classical import (
    prepare_supervised_dataset, predict, train_models,
)
from src.portfolio import aggregate, make_weights
from src.strategy_baseline import TrendFollowingStrategy
from src.strategy_ml import MLPredictionStrategy
from src import metrics as perf_metrics

from sklearn.preprocessing import StandardScaler

WEB_DATA_DIR = Path("webapp/data")
WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)

LSTM_PARAMS = dict(
    lookback=50, hidden_dim=64, num_layers=2, dropout=0.2,
    lr=1e-3, batch_size=64, max_epochs=40, patience=8, loss_type="mse",
)
SL_SIGMA, TP_SIGMA, FLAT_N = 2.0, 3.0, 2
BASELINE_LOOKBACK, BASELINE_ALPHA = 78, 1.0


def ts_to_ms(ts: pd.Timestamp) -> int:
    """Highcharts attend des timestamps Unix en ms (UTC)."""
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    return int(ts.tz_convert("UTC").value // 10**6)


def ohlcv_to_highcharts(df: pd.DataFrame) -> dict:
    """Format Highcharts Stock : ohlc = [[ts, o, h, l, c], ...] et volume."""
    ohlc = [[ts_to_ms(ts), float(row.Open), float(row.High),
             float(row.Low), float(row.Close)]
            for ts, row in df.iterrows()]
    volume = [[ts_to_ms(ts), float(row.Volume)]
              for ts, row in df.iterrows()]
    return {"ohlc": ohlc, "volume": volume}


def positions_to_highcharts(positions: pd.Series) -> list:
    """[[timestamp_ms, position_value], ...] pour les overlays."""
    return [[ts_to_ms(ts), int(v)] for ts, v in positions.items()]


def equity_to_highcharts(equity: pd.Series) -> list:
    return [[ts_to_ms(ts), float(v)] for ts, v in equity.items()]


def split_train_val(X, y, val_frac=0.15):
    cut = int(len(X) * (1 - val_frac))
    return X.iloc[:cut], y.iloc[:cut], X.iloc[cut:], y.iloc[cut:]


def main():
    data = load_universe(LoaderConfig(mode="synthetic"))

    dashboard = {
        "metadata": {
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "tickers": list(data.keys()),
            "models": ["Baseline", "OLS", "Ridge", "Lasso", "LightGBM", "LSTM"],
            "frequency": "5m",
        },
        "tickers": {},      # OHLCV par ticker (OOS only)
        "positions": {},    # {ticker: {model: positions[]}}  (OOS only)
        "equity": {},       # {ticker: {model: equity[]}}
        "portfolio_equity": {},   # {model: equity[]}
        "metrics": [],            # [{Ticker, Model, ...}]
        "pnl_gain": [],           # [{Ticker, Model, value}]
    }

    results = {m: {} for m in dashboard["metadata"]["models"]}
    perf_rows = []

    for tk, df in data.items():
        is_df, oos_df = split_is_oos(df, oos_days=12)
        bpy = int(252 * len(oos_df) /
                  max(oos_df.index.normalize().nunique(), 1))
        n_days = oos_df.index.normalize().nunique()

        # --- Préparation ML ---
        X_train, y_train, X_oos, y_oos, _ = prepare_supervised_dataset(
            is_df, oos_df, lookbacks=[20, 78, 390], alpha=1.0,
        )
        clf_models = train_models(X_train, y_train)

        # --- LSTM ---
        X_tr, y_tr, X_va, y_va = split_train_val(X_train, y_train)
        sc = StandardScaler().fit(X_tr.values)
        Xs_tr = sc.transform(X_tr.values).clip(-5, 5).astype("float32")
        Xs_va = sc.transform(X_va.values).clip(-5, 5).astype("float32")
        Xs_oos = sc.transform(X_oos.values).clip(-5, 5).astype("float32")
        trainer = LSTMTrainer(input_dim=Xs_tr.shape[1], **LSTM_PARAMS)
        trainer.fit(Xs_tr, y_tr.values.astype("float32"),
                     Xs_va, y_va.values.astype("float32"))
        lstm_preds = trainer.predict(Xs_oos, X_oos.index)

        # --- Backtest baseline ---
        s = TrendFollowingStrategy(
            lookback=BASELINE_LOOKBACK, alpha=BASELINE_ALPHA,
            sl_sigma=SL_SIGMA, tp_sigma=TP_SIGMA, flat_n_bars_before_close=FLAT_N,
        )
        baseline_res = Backtester(strategy=s, ticker=tk).run(oos_df)
        results["Baseline"][tk] = baseline_res
        perf_rows.append({
            "Ticker": tk, "Model": "Baseline",
            **perf_metrics.performance_summary(
                baseline_res.returns_net, bars_per_year=bpy,
                n_trades=len(baseline_res.trades), n_trading_days=n_days,
            )
        })

        # --- Backtest ML classiques ---
        for name, mdl in clf_models.items():
            y_hat = predict(mdl, X_oos)
            ml_strat = MLPredictionStrategy(
                predictions=y_hat, lookback=BASELINE_LOOKBACK,
                alpha=BASELINE_ALPHA, pred_weight=1.0,
                sl_sigma=SL_SIGMA, tp_sigma=TP_SIGMA,
                flat_n_bars_before_close=FLAT_N,
            )
            res = Backtester(strategy=ml_strat, ticker=tk).run(oos_df)
            results[name][tk] = res
            perf_rows.append({
                "Ticker": tk, "Model": name,
                **perf_metrics.performance_summary(
                    res.returns_net, bars_per_year=bpy,
                    n_trades=len(res.trades), n_trading_days=n_days,
                )
            })

        # --- Backtest LSTM ---
        ml_strat = MLPredictionStrategy(
            predictions=lstm_preds, lookback=BASELINE_LOOKBACK,
            alpha=BASELINE_ALPHA, pred_weight=1.0,
            sl_sigma=SL_SIGMA, tp_sigma=TP_SIGMA,
            flat_n_bars_before_close=FLAT_N,
        )
        lstm_res = Backtester(strategy=ml_strat, ticker=tk).run(oos_df)
        results["LSTM"][tk] = lstm_res
        perf_rows.append({
            "Ticker": tk, "Model": "LSTM",
            **perf_metrics.performance_summary(
                lstm_res.returns_net, bars_per_year=bpy,
                n_trades=len(lstm_res.trades), n_trading_days=n_days,
            )
        })

        # --- Export OHLCV ---
        dashboard["tickers"][tk] = ohlcv_to_highcharts(oos_df)

        # --- Export positions (Baseline + LSTM seulement, pour clarté) ---
        dashboard["positions"][tk] = {
            "Baseline": positions_to_highcharts(baseline_res.positions),
            "LSTM": positions_to_highcharts(lstm_res.positions),
        }

        # --- Export equity per model ---
        dashboard["equity"][tk] = {}
        for mname, res_dict in results.items():
            if tk in res_dict:
                dashboard["equity"][tk][mname] = equity_to_highcharts(
                    res_dict[tk].equity_net
                )

        print(f"  ✓ {tk} — exported")

    # --- Portfolio aggregation par modèle ---
    for mname, res_dict in results.items():
        if not res_dict:
            continue
        weights = make_weights(list(res_dict), method="uniform")
        port = aggregate(res_dict, weights=weights)
        dashboard["portfolio_equity"][mname] = equity_to_highcharts(port.equity_net)

    # --- Metrics ---
    perf_df = pd.DataFrame(perf_rows)
    for _, row in perf_df.iterrows():
        dashboard["metrics"].append({
            "Ticker": row["Ticker"], "Model": row["Model"],
            "TotalReturn": float(row["Total Return"]),
            "Sharpe": float(row["Sharpe"]),
            "MaxDD": float(row["Max DD"]),
            "Sortino": float(row["Sortino"]),
            "Trades": int(row["N Trades"]),
            "AvgDailyTrades": float(row["Avg Daily Trades"]),
        })

    # --- PnL gain ---
    baseline_ret = perf_df[perf_df.Model == "Baseline"].set_index("Ticker")["Total Return"]
    for model in ["LSTM", "OLS", "Ridge", "Lasso", "LightGBM"]:
        m_ret = perf_df[perf_df.Model == model].set_index("Ticker")["Total Return"]
        for tk in m_ret.index:
            dashboard["pnl_gain"].append({
                "Ticker": tk, "Model": model,
                "Value": float(m_ret[tk] - baseline_ret[tk]),
            })

    # --- Save ---
    out = WEB_DATA_DIR / "dashboard.json"
    with open(out, "w") as f:
        json.dump(dashboard, f, separators=(",", ":"))
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"\n✓ Saved {out}  ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
