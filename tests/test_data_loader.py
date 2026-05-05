"""Tests unitaires pour le data_loader."""
from __future__ import annotations
import pandas as pd
import pytest

from src.data_loader import (
    UNIVERSE, LoaderConfig, generate_synthetic, load_index, split_is_oos,
)

@pytest.fixture
def cfg(tmp_path):
    return LoaderConfig(mode="synthetic", cache_dir=tmp_path, use_cache=False)

class TestSyntheticGenerator:
    def test_columns_and_index(self, cfg):
        df = load_index("^GSPC", cfg)
        assert set(df.columns) == {"Open", "High", "Low", "Close", "Volume"}
        assert df.index.tz is not None, "Index must be tz-aware"
        assert df.index.is_monotonic_increasing

    def test_ohlc_consistency(self, cfg):
        df = load_index("^GSPC", cfg)
        # High >= max(Open, Close), Low <= min(Open, Close)
        assert (df["High"] >= df[["Open", "Close"]].max(axis=1) - 1e-6).all()
        assert (df["Low"] <= df[["Open", "Close"]].min(axis=1) + 1e-6).all()
        assert (df["Volume"] >= 0).all()

    def test_session_hours_respected(self, cfg):
        df = load_index("^GSPC", cfg)
        local = df.copy()
        local.index = local.index.tz_convert(UNIVERSE["^GSPC"].tz)
        hours = local.index.hour + local.index.minute / 60
        assert hours.min() >= 9.5 - 1e-6
        assert hours.max() <= 16.0

    def test_reproducibility(self):
        s1 = generate_synthetic(UNIVERSE["^GSPC"],
                                pd.Timestamp("2025-01-01"),
                                pd.Timestamp("2025-01-15"), seed=42)
        s2 = generate_synthetic(UNIVERSE["^GSPC"],
                                pd.Timestamp("2025-01-01"),
                                pd.Timestamp("2025-01-15"), seed=42)
        pd.testing.assert_frame_equal(s1, s2)

class TestSplit:
    def test_oos_size(self, cfg):
        df = load_index("^GSPC", cfg)
        is_df, oos_df = split_is_oos(df, oos_days=12)
        assert oos_df.index.normalize().nunique() == 12
        assert is_df.index.max() < oos_df.index.min()

    def test_split_disjoint(self, cfg):
        df = load_index("^GSPC", cfg)
        is_df, oos_df = split_is_oos(df, oos_days=12)
        assert len(set(is_df.index) & set(oos_df.index)) == 0

    def test_no_lookahead(self, cfg):
        df = load_index("^GSPC", cfg)
        is_df, oos_df = split_is_oos(df, oos_days=12)
        # Tout l'IS doit strictement précéder le début de l'OOS
        assert is_df.index.max() < oos_df.index.min()

class TestUniverse:
    @pytest.mark.parametrize("ticker", list(UNIVERSE))
    def test_all_tickers_load(self, ticker, cfg):
        df = load_index(ticker, cfg)
        assert len(df) > 100
        assert df["Close"].notna().all()
