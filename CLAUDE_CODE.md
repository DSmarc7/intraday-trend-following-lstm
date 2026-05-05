# Pushing to GitHub via Claude Code

This guide explains how to take the contents of this ZIP, get it onto your
machine, and push it to GitHub using Claude Code.

## 1. Unpack and verify

```bash
unzip intraday_trading.zip
cd intraday_trading
ls
# expected: src/ notebooks/ tests/ results/ report/ webapp/ README.md ...
```

## 2. Run the full pipeline locally (with REAL Yahoo Finance data)

```bash
chmod +x bootstrap.sh
./bootstrap.sh yfinance
```

This will:
- install Python dependencies
- pre-fetch 5-min data over 60 days from Yahoo Finance for the 5 indices
- run the entire pipeline (EDA → baseline → ML benchmarks → LSTM → export)
- regenerate all 18 figures and 13 CSV tables
- recompile the LaTeX report (if pdflatex is installed)
- regenerate `webapp/data/dashboard.json` from the real data

Total runtime: ~3-5 minutes on a modern laptop.

## 3. View the dashboard

```bash
cd webapp
python -m http.server 8000
# open http://localhost:8000 in a browser
```

## 4. Initialize git and push to GitHub via Claude Code

Open Claude Code in the project folder:

```bash
cd intraday_trading
claude
```

Then prompt Claude Code:

> Initialize a git repo here, create a sensible .gitignore for a Python data
> science project, commit everything except the data cache and result CSVs/PNGs,
> create a new repo on my GitHub called "intraday-trend-following-lstm" and
> push to it. The README.md is already written.

Claude Code will use the `gh` CLI (or Octokit) to create the repo and push.

## 5. Optional polish

- **GitHub Pages**: enable Pages from the Settings tab, point at `/webapp` as
  the source. Your dashboard will be live at
  `https://<your-username>.github.io/intraday-trend-following-lstm/`
- **Topics**: add `quant`, `lstm`, `backtesting`, `pytorch`, `algorithmic-trading`
  for discoverability.
- **Repo description**: copy the first paragraph of README.md.
- **Pinned repo**: pin this on your profile.

## 6. What to record for the video presentation

Suggested 3-5 min walkthrough:

1. **GitHub repo overview** (30s) — show structure, README, test badge
2. **Run the pipeline live** (60s) — `./bootstrap.sh` and watch outputs scroll
3. **Open the dashboard** (60s) — explain the equity curves, the candlestick
   with positions, the metrics table, the heatmap
4. **Walk through the LaTeX report** (60s) — title, abstract, key figures
5. **Code walkthrough** (60s) — open `src/engine.py`, show the `Backtester`
   class and the no-lookahead invariant. Open `tests/test_engine.py`, run it
   live to show 34 passing tests.
6. **Wrap-up** (15s) — say what you'd do next (transformer, slippage model)
