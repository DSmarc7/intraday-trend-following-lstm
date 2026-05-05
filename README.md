# Intraday Trend-Following with LSTM Enhancement

> An event-driven backtesting framework for intraday equity-index
> trend-following, with a 2-layer LSTM enhancement adapted from
> *Buchanan & Benhamou (2025), E-TRENDS*.

**Course project — Systematic Trading Module (D. Bloch, VinUniversity & Paris Sorbonne).**

[![Tests](https://img.shields.io/badge/tests-34%20passing-brightgreen)]()
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

---

## Highlights

- **Event-driven engine** with strict no-lookahead by construction (unit-tested)
- **5 global indices** at 5-minute granularity over 60 days (S&P 500, Dow, FTSE, EuroStoxx, Nikkei)
- **6 strategies benchmarked**: Baseline trend-following + OLS / Ridge / Lasso / LightGBM / **LSTM**
- **Realistic execution**: intra-bar SL/TP, end-of-session forced flat, brief-conformant fees
- **Reproducible**: 34 passing tests, 13 result tables, 18 figures, fallback synthetic data generator
- **Interactive dashboard**: Highcharts Stock webapp for visual exploration
- **LaTeX report**: 10-page paper-style write-up

## Quickstart

```bash
# 1. Setup
git clone <your-repo-url> intraday_trading
cd intraday_trading
pip install -r requirements.txt

# 2. Run the full pipeline (synthetic data, ~3 minutes on CPU)
PYTHONPATH=. python notebooks/01_eda.py
PYTHONPATH=. python notebooks/02_engine_smoke_test.py
PYTHONPATH=. python notebooks/03_baseline_strategy.py
PYTHONPATH=. python notebooks/04_ml_benchmarks.py
PYTHONPATH=. python notebooks/05_lstm_and_consolidation.py
PYTHONPATH=. python notebooks/06_export_for_webapp.py

# 3. View the dashboard
cd webapp && python -m http.server 8000  # then open http://localhost:8000

# 4. Compile the LaTeX report
cd report && pdflatex main.tex && pdflatex main.tex
```

A one-shot `bootstrap.sh` script is included for the impatient.

## Switching to live Yahoo Finance data

The pipeline runs by default on a **calibrated synthetic dataset**
(GARCH-like volatility, fat tails, U-shape volume) that requires no
network access. To use real intraday data:

```bash
# Pre-fetch from Yahoo Finance (5-min bars over 60 days)
PYTHONPATH=. python -m src.data_loader --mode yfinance

# Then re-run the pipeline; the cached parquet files are mode-tagged,
# so just point LoaderConfig(mode="yfinance") in each notebook
```

**Note**: Yahoo Finance limits 5-minute history to 60 calendar days. For
longer windows, use the `1h` interval.

## Architecture

```
intraday_trading/
├── src/                      # ~1800 lines of production code
│   ├── data_loader.py        # yfinance + synthetic fallback
│   ├── engine.py             # Event-driven backtester (Bar, Signal, Trade, Backtester)
│   ├── features.py           # SMA, vol, t-stat, RSI, MACD pipeline
│   ├── strategy_baseline.py  # TrendFollowingStrategy with adaptive SL/TP
│   ├── strategy_ml.py        # MLPredictionStrategy (consumes any predictor)
│   ├── models_classical.py   # OLS, Ridge, Lasso, LightGBM
│   ├── model_lstm.py         # 2-layer LSTM (E-TRENDS architecture)
│   ├── portfolio.py          # Multi-asset aggregation
│   └── metrics.py            # Sharpe, Sortino, Max DD, Calmar, ...
├── notebooks/                # Reproducible analysis scripts
├── tests/                    # 34 unit tests
├── results/                  # Tables (.csv) + figures (.png)
├── report/                   # LaTeX paper (main.tex → main.pdf)
└── webapp/                   # Highcharts dashboard
```

## Key results (out-of-sample, synthetic)

| Model    | Net Return | Sharpe | Max DD  | Trades/day |
|----------|-----------:|-------:|--------:|-----------:|
| Baseline | −2.31%     | −2.69  | −2.99%  | 59.2       |
| OLS      | −1.88%     | −2.94  | −2.35%  | 59.4       |
| Ridge    | −1.88%     | −2.94  | −2.35%  | 59.4       |
| Lasso    | −1.88%     | −2.94  | −2.35%  | 59.4       |
| LightGBM | −2.29%     | −3.70  | −2.73%  | 69.2       |
| **LSTM** | **−1.92%** | −2.99  | −2.41%  | 61.0       |

**LSTM PnL Gain over Baseline**: +2.09% cumulative, positive on
S&P 500, Dow Jones, and FTSE 100.

## Theoretical foundation

Following Buchanan & Benhamou (2025), we forecast the *differenced*
trend signal Δ_{t+1} := S_{t+1} − S_t rather than the level itself. The
paper proves a bias–variance trade-off result: differencing strictly
reduces estimator variance under mild Lipschitz assumptions on the
underlying trend, while inflating bias only linearly in the local
slope. This motivates the use of LSTM regressors on Δ rather than on
raw returns.

## Tests

```bash
PYTHONPATH=. pytest tests/ -v
```

The test suite verifies:
- OHLC consistency and tz-awareness of generated data
- No-lookahead invariant (signal at bar t fills at Open of t+1)
- Transaction-cost formula matches the brief exactly
- Stop-loss / take-profit fire correctly intra-bar
- End-of-session forced flat zeros all positions
- Edge cases in metrics (zero variance, monotone series)

## License

MIT. Free to fork and use as a portfolio piece.

## References

- Buchanan, H. & Benhamou, E. (2025). *E-TRENDS: Enhanced LSTM Trend Forecasting for Equities*.
- Moskowitz, T., Ooi, Y. H., & Pedersen, L. H. (2012). *Time series momentum*. Journal of Financial Economics.
- Hurst, B., Ooi, Y. H., & Pedersen, L. H. (2017). *A century of evidence on trend-following investing*. Journal of Portfolio Management.
- Fischer, T. & Krauss, C. (2018). *Deep learning with LSTM networks for financial market predictions*. EJOR.
