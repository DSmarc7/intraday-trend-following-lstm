#!/usr/bin/env bash
# =============================================================================
# bootstrap.sh — One-shot setup + full pipeline + dashboard
# =============================================================================
# Usage:
#   ./bootstrap.sh                  # synthetic data, full pipeline
#   ./bootstrap.sh yfinance         # use real Yahoo Finance data
#   ./bootstrap.sh --skip-install   # skip pip install (assume deps OK)
# =============================================================================

set -e
cd "$(dirname "$0")"

MODE="${1:-synthetic}"
SKIP_INSTALL=0
for arg in "$@"; do
  [ "$arg" = "--skip-install" ] && SKIP_INSTALL=1
done

echo "========================================================================"
echo "  Intraday Trend-Following — Bootstrap"
echo "  Mode: $MODE"
echo "========================================================================"

# ---------- 1. Install ----------
if [ "$SKIP_INSTALL" -eq 0 ]; then
  echo "[1/6] Installing Python dependencies..."
  pip install -r requirements.txt --quiet
fi

# ---------- 2. Pre-fetch data if yfinance ----------
if [ "$MODE" = "yfinance" ]; then
  echo "[2/6] Fetching real Yahoo Finance data (5m, 60d)..."
  PYTHONPATH=. python -m src.data_loader --mode yfinance
  # Patch each notebook to use yfinance — most read LoaderConfig(mode="synthetic")
  # so we sed-it. (The cache distinguishes both modes by filename suffix.)
  for f in notebooks/*.py; do
    sed -i.bak 's/LoaderConfig(mode="synthetic")/LoaderConfig(mode="yfinance")/g' "$f"
  done
else
  echo "[2/6] Using synthetic data (no network needed)"
fi

# ---------- 3. Run the full analysis pipeline ----------
echo "[3/6] Running EDA..."
PYTHONPATH=. python notebooks/01_eda.py > /dev/null

echo "[4/6] Running engine smoke test, baseline & ML benchmarks..."
PYTHONPATH=. python notebooks/02_engine_smoke_test.py > /dev/null
PYTHONPATH=. python notebooks/03_baseline_strategy.py > /dev/null
PYTHONPATH=. python notebooks/04_ml_benchmarks.py > /dev/null

echo "[5/6] Training LSTM and consolidating results..."
PYTHONPATH=. python notebooks/05_lstm_and_consolidation.py
PYTHONPATH=. python notebooks/06_export_for_webapp.py

# ---------- 4. Compile the LaTeX report (if pdflatex is available) ----------
if command -v pdflatex >/dev/null 2>&1; then
  echo "[6/6] Compiling LaTeX report..."
  ( cd report && pdflatex -interaction=nonstopmode main.tex > /dev/null \
                 && pdflatex -interaction=nonstopmode main.tex > /dev/null )
  echo "  → report/main.pdf"
else
  echo "[6/6] pdflatex not found — skipping report compilation."
  echo "      Install TeX Live (e.g. apt install texlive-latex-extra) to enable."
fi

# ---------- 5. Restore notebooks if we modified them ----------
if [ "$MODE" = "yfinance" ]; then
  for f in notebooks/*.py.bak; do
    mv "$f" "${f%.bak}"
  done
fi

echo ""
echo "========================================================================"
echo "  ✓ Pipeline complete!"
echo "========================================================================"
echo ""
echo "  Inspect results in:"
echo "    - results/figures/      (18 PNG figures)"
echo "    - results/tables/       (13 CSV tables)"
echo "    - report/main.pdf       (10-page LaTeX report)"
echo ""
echo "  Launch the interactive dashboard:"
echo "    cd webapp && python -m http.server 8000"
echo "    then open http://localhost:8000 in your browser"
echo ""
