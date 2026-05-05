"""Tests unitaires pour engine.py et metrics.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.engine import (
    Backtester, BuyAndHoldStrategy, FlatStrategy, Position, Signal, Strategy,
)
from src import metrics


# =============================================================================
# Fixtures
# =============================================================================
@pytest.fixture
def trending_data() -> pd.DataFrame:
    """Série monotone croissante de 100 barres : 100 -> 200."""
    n = 100
    idx = pd.date_range("2025-01-01 09:30", periods=n, freq="5min", tz="UTC")
    close = np.linspace(100, 200, n)
    return pd.DataFrame({
        "Open": close, "High": close * 1.001, "Low": close * 0.999,
        "Close": close, "Volume": np.full(n, 1e6),
    }, index=idx)


@pytest.fixture
def flat_data() -> pd.DataFrame:
    n = 50
    idx = pd.date_range("2025-01-01 09:30", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({
        "Open": np.full(n, 100.0), "High": np.full(n, 100.0),
        "Low": np.full(n, 100.0), "Close": np.full(n, 100.0),
        "Volume": np.full(n, 1e6),
    }, index=idx)


@pytest.fixture
def gap_down_data() -> pd.DataFrame:
    """Série qui chute de 100 à 90 d'un coup à la barre 5 (test stop-loss)."""
    n = 20
    idx = pd.date_range("2025-01-01 09:30", periods=n, freq="5min", tz="UTC")
    close = np.full(n, 100.0)
    close[5:] = 90.0
    low = close.copy()
    low[5] = 89.0  # bar 5 va down to 89
    high = close.copy()
    return pd.DataFrame({
        "Open": close, "High": high, "Low": low, "Close": close,
        "Volume": np.full(n, 1e6),
    }, index=idx)


# =============================================================================
# Engine sanity checks
# =============================================================================
class TestEngineSanity:
    def test_flat_strategy_zero_pnl(self, trending_data):
        """Une stratégie qui ne trade jamais doit produire un equity plat."""
        bt = Backtester(strategy=FlatStrategy(), initial_equity=1.0,
                        ticker="TEST")
        result = bt.run(trending_data)
        assert result.total_fees == 0.0
        assert len(result.trades) == 0
        assert (result.equity_net == 1.0).all()
        assert (result.positions == 0).all()

    def test_buy_and_hold_captures_full_trend(self, trending_data):
        """Buy & hold sur trend 100->200 doit ~doubler l'equity (moins fees)."""
        bt = Backtester(strategy=BuyAndHoldStrategy(), initial_equity=1.0,
                        ticker="TEST")
        result = bt.run(trending_data)
        # Entry à l'open de la barre 1 (~101.01), exit à 200 -> +97.6%
        final = result.equity_net.iloc[-1]
        assert 1.9 < final < 2.05  # equity ≈ 2 (a quasi-doublé)
        # Une seule trade round-trip (force-clôturée à la fin)
        assert len(result.trades) == 1
        assert result.trades[0].exit_reason == "end_of_data"

    def test_fees_charged_correctly(self, trending_data):
        """Avec 1bp/leg, B&H sur 100 barres -> 2bp round-trip total."""
        bp = 0.0001
        bt = Backtester(strategy=BuyAndHoldStrategy(), initial_equity=1.0,
                        basis_point=bp, ticker="TEST")
        result = bt.run(trending_data)
        # entry @ ~101.01, exit @ 200, units ~ 1/101 ~= 0.0099
        # fee = units * bp * (entry + exit) = 0.0099 * 0.0001 * 301 ~= 3e-4
        trade = result.trades[0]
        expected_fee = trade.units * bp * (trade.entry_price + trade.exit_price)
        assert abs(trade.fees - expected_fee) < 1e-10
        # Cohérence avec total_fees agrégé
        assert abs(result.total_fees - sum(t.fees for t in result.trades)) < 1e-10


# =============================================================================
# No-lookahead (le test critique)
# =============================================================================
class TestNoLookahead:
    """Vérifie qu'un signal émis à la barre t s'exécute à l'open de t+1."""

    def test_signal_executed_at_next_open(self, trending_data):

        class GoLongAtBar5(Strategy):
            warmup_bars = 0
            def __init__(self):
                super().__init__()
                self.bar_count = 0
            def on_bar(self, history, position):
                self.bar_count += 1
                # Signal émis APRÈS la 5ème barre (index 4)
                return Signal(target=1.0) if self.bar_count == 5 else Signal(target=0.0)

        bt = Backtester(strategy=GoLongAtBar5(), initial_equity=1.0)
        result = bt.run(trending_data)
        # On émet signal à la fermeture de la barre 4 -> position ouverte à
        # l'open de la barre 5 -> position visible dès la barre 5
        assert result.positions.iloc[4] == 0
        assert result.positions.iloc[5] == 1
        # Le prix d'entrée doit être l'open de la barre 5
        expected_entry = trending_data["Open"].iloc[5]
        assert result.trades[0].entry_price == expected_entry


# =============================================================================
# Stop-loss / take-profit
# =============================================================================
class TestStopLoss:
    def test_long_stop_loss_triggers(self, gap_down_data):

        class LongWithStop(Strategy):
            warmup_bars = 0
            def __init__(self):
                super().__init__()
                self.fired = False
            def on_bar(self, history, position):
                if not self.fired:
                    self.fired = True
                    return Signal(target=1.0, stop_loss_pct=0.05)  # SL à -5%
                return Signal(target=position.side or 1.0,
                              stop_loss_pct=0.05)

        bt = Backtester(strategy=LongWithStop(), initial_equity=1.0)
        result = bt.run(gap_down_data)
        # Entry à l'open de la barre 1 (~100), SL à 95
        # Bar 5 a Low=89 -> stop déclenché à 95
        sl_trades = [t for t in result.trades if t.exit_reason == "stop_loss"]
        assert len(sl_trades) >= 1
        sl_trade = sl_trades[0]
        assert abs(sl_trade.exit_price - 95.0) < 1e-6


# =============================================================================
# Metrics
# =============================================================================
class TestMetrics:
    def test_zero_returns(self):
        r = pd.Series([0.0] * 100)
        assert metrics.sharpe_ratio(r, 252) == 0.0
        assert metrics.max_drawdown(r) == 0.0
        assert metrics.total_return(r) == 0.0

    def test_constant_positive_returns(self):
        r = pd.Series([0.001] * 252)  # 0.1% par jour
        assert metrics.total_return(r) > 0.25
        assert metrics.max_drawdown(r) == 0.0  # monotone croissant
        # Sharpe → ∞ en théorie (vol nulle), retourne 0 par convention
        assert metrics.sharpe_ratio(r, 252) == 0.0

    def test_drawdown_simple(self):
        # +10% puis -50% -> equity passe de 1 à 1.1 puis 0.55 -> DD = -50%
        r = pd.Series([0.1, -0.5])
        mdd = metrics.max_drawdown(r)
        assert abs(mdd - (-0.5)) < 1e-10

    def test_sharpe_normal_returns(self):
        rng = np.random.default_rng(42)
        r = pd.Series(rng.normal(0.0005, 0.01, 1000))
        s = metrics.sharpe_ratio(r, bars_per_year=252)
        # Théorique : 0.0005 * sqrt(252) / 0.01 ≈ 0.79 ; échantillon ~0.5-1.0
        assert 0.3 < s < 1.5


# =============================================================================
# Integration: Backtester + metrics
# =============================================================================
class TestIntegration:
    def test_real_data_runs_end_to_end(self):
        """Smoke test : tout l'univers tourne sans crash."""
        from src.data_loader import LoaderConfig, load_universe
        data = load_universe(LoaderConfig(mode="synthetic"))
        for tk, df in data.items():
            bt = Backtester(strategy=BuyAndHoldStrategy(), ticker=tk)
            result = bt.run(df)
            assert len(result.equity_net) == len(df)
            assert result.equity_net.iloc[-1] > 0  # pas de banqueroute
            summary = metrics.performance_summary(
                result.returns_net, bars_per_year=78 * 252,
                n_trades=len(result.trades),
                n_trading_days=df.index.normalize().nunique(),
            )
            assert "Sharpe" in summary
            assert np.isfinite(summary["Sharpe"])
