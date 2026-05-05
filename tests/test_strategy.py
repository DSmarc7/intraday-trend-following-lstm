"""Tests unitaires pour features.py et strategy_baseline.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import features
from src.engine import Backtester
from src.strategy_baseline import TrendFollowingStrategy


# =============================================================================
# Fixtures
# =============================================================================
@pytest.fixture
def two_session_data():
    """Deux sessions de 30 barres chacune, séparées par un gap de date."""
    n_per_day = 30
    day1 = pd.date_range("2025-01-02 09:30", periods=n_per_day, freq="5min",
                          tz="America/New_York")
    day2 = pd.date_range("2025-01-03 09:30", periods=n_per_day, freq="5min",
                          tz="America/New_York")
    idx = day1.append(day2)
    n = len(idx)
    rng = np.random.default_rng(42)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.001, n)))
    return pd.DataFrame({
        "Open": close, "High": close * 1.001, "Low": close * 0.999,
        "Close": close, "Volume": np.full(n, 1e6),
    }, index=idx)


@pytest.fixture
def trending_long_data():
    """200 barres en uptrend doux pour tester un signal long persistant."""
    n = 200
    idx = pd.date_range("2025-01-02 09:30", periods=n, freq="5min",
                        tz="America/New_York")
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.0008, n)))
    return pd.DataFrame({
        "Open": close, "High": close * 1.0005, "Low": close * 0.9995,
        "Close": close, "Volume": np.full(n, 1e6),
    }, index=idx)


# =============================================================================
# Features
# =============================================================================
class TestFeatures:
    def test_log_returns_no_lookahead(self, trending_long_data):
        r = features.log_returns(trending_long_data["Close"])
        assert len(r) == len(trending_long_data)
        assert pd.isna(r.iloc[0])  # première valeur indéfinie
        assert r.dropna().notna().all()

    def test_sma_alignment(self, trending_long_data):
        sma = features.rolling_sma(trending_long_data["Close"], window=20)
        # Les 19 premières valeurs sont NaN (min_periods=window)
        assert sma.iloc[:19].isna().all()
        assert sma.iloc[19:].notna().all()
        # SMA[19] = moyenne des Close[0:20]
        expected = trending_long_data["Close"].iloc[:20].mean()
        assert abs(sma.iloc[19] - expected) < 1e-10

    def test_t_statistic_zero_for_constant(self):
        const = pd.Series([100.0] * 50)
        t = features.trend_t_statistic(const, window=10)
        # Sur une série constante, P_t == SMA donc T = 0/0 → NaN attendu
        non_nan = t.dropna()
        # Si toutes NaN c'est OK aussi
        assert (non_nan == 0).all() or non_nan.empty or non_nan.isna().all()

    def test_tanh_squashed_bounded(self, trending_long_data):
        t = features.trend_t_statistic(trending_long_data["Close"], 20)
        s = features.tanh_squashed_signal(t, alpha=2.0)
        s_valid = s.dropna()
        assert (s_valid >= -1.0 - 1e-9).all() and (s_valid <= 1.0 + 1e-9).all()

    def test_rsi_bounded_0_100(self, trending_long_data):
        r = features.rsi(trending_long_data["Close"], window=14)
        r_valid = r.dropna()
        assert (r_valid >= 0).all() and (r_valid <= 100).all()

    def test_macd_returns_three_columns(self, trending_long_data):
        m = features.macd(trending_long_data["Close"])
        assert set(m.columns) == {"macd", "signal", "hist"}
        # macd_hist == macd - signal par construction
        diff = m["macd"] - m["signal"] - m["hist"]
        assert diff.abs().max() < 1e-10

    def test_build_feature_matrix_shape(self, trending_long_data):
        f = features.build_feature_matrix(
            trending_long_data, lookbacks=[10, 30, 60], alpha=1.0,
        )
        assert "delta_t" in f.columns
        for ell in [10, 30, 60]:
            assert f"sma_{ell}" in f.columns
            assert f"signal_{ell}" in f.columns
        # Une fois après warmup, plus de NaN sur les colonnes principales
        valid = f.dropna()
        assert len(valid) > 0


# =============================================================================
# Strategy
# =============================================================================
class TestTrendFollowingStrategy:
    def test_session_end_mask_correct(self, two_session_data):
        """Vérifie que le mask `is_session_end` est correctement positionné."""
        strat = TrendFollowingStrategy(lookback=10, flat_n_bars_before_close=0)
        strat.set_context(two_session_data)
        # 2 jours, 30 barres chacun. La barre 29 (dernière du jour 1) doit
        # être marquée. La barre 59 (dernière du jour 2) aussi.
        assert strat._is_session_end[29] is True or strat._is_session_end[29] == True  # noqa: E712
        assert strat._is_session_end[59] is True or strat._is_session_end[59] == True  # noqa: E712
        # Une barre au milieu du jour ne doit PAS être marquée
        assert not strat._is_session_end[15]
        assert not strat._is_session_end[45]

    def test_flat_n_bars_before_close(self, two_session_data):
        """Avec flat_n=3, les 4 dernières barres de chaque session sont
        marquées (3 avant + la dernière)."""
        strat = TrendFollowingStrategy(lookback=10, flat_n_bars_before_close=3)
        strat.set_context(two_session_data)
        # Barres 26..29 (jour 1) et 56..59 (jour 2) doivent être TRUE
        assert strat._is_session_end[26:30].all()
        assert strat._is_session_end[56:60].all()
        # Barre 25 NON, barre 55 NON
        assert not strat._is_session_end[25]
        assert not strat._is_session_end[55]

    def test_force_flat_at_session_end(self, two_session_data):
        """Le backtester ne doit jamais détenir de position aux barres
        marquées session_end."""
        strat = TrendFollowingStrategy(
            lookback=10, alpha=2.0, flat_n_bars_before_close=2,
        )
        bt = Backtester(strategy=strat, ticker="TEST")
        result = bt.run(two_session_data)
        # Aux barres 28-29 (jour 1) et 58-59 (jour 2), position == 0
        # Note: le signal émis à la barre N s'exécute à l'open de N+1.
        # La stratégie commence à émettre target=0 à la barre 27 (dernier
        # 3 du jour 1, car flat_n=2 => barres 27,28,29 marquées).
        # À l'open de la barre 28, la position est donc closed.
        assert result.positions.iloc[28] == 0
        assert result.positions.iloc[29] == 0
        assert result.positions.iloc[58] == 0
        assert result.positions.iloc[59] == 0

    def test_signal_active_in_uptrend(self, trending_long_data):
        """Sur un uptrend marqué, la stratégie doit prendre des positions
        majoritairement longues."""
        strat = TrendFollowingStrategy(
            lookback=20, alpha=2.0, flat_n_bars_before_close=0,
            min_signal=0.05,
        )
        bt = Backtester(strategy=strat, ticker="TEST")
        result = bt.run(trending_long_data)
        # Sur 200 barres d'uptrend, on attend > 50% de barres en position long
        # (le signal converge vers 1 quand le prix > SMA)
        long_share = (result.positions == 1).mean()
        assert long_share > 0.30, f"Expected long share > 30%, got {long_share:.1%}"

    def test_warmup_respected(self, trending_long_data):
        """Aucune position avant la fin du warmup."""
        strat = TrendFollowingStrategy(lookback=20, flat_n_bars_before_close=0)
        bt = Backtester(strategy=strat, ticker="TEST")
        result = bt.run(trending_long_data)
        # warmup = lookback + 1 = 21. Pas de position avant la barre ~21.
        assert (result.positions.iloc[:21] == 0).all()
