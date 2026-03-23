"""
Shared pytest fixtures for the Monte Carlo Stock Predictor test suite.

All fixtures are session-scoped where possible to avoid repeated
expensive operations (data fetch, model training) across test runs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── ensure src is importable from tests/ ────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import ConfigLoader

# Point config loader at the real configs/ directory
ConfigLoader.set_config_dir(PROJECT_ROOT / "configs")


# ============================================================================
# Synthetic price data fixtures  (no network calls needed)
# ============================================================================

@pytest.fixture(scope="session")
def price_series() -> pd.Series:
    """
    Synthetic GBM price series — 500 daily observations.
    Deterministic (seed=42) so tests are reproducible.
    """
    rng = np.random.default_rng(42)
    n   = 500
    dt  = 1 / 252
    mu, sigma = 0.08, 0.20

    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
    prices      = 150.0 * np.exp(np.cumsum(log_returns))

    dates = pd.date_range(start="2020-01-02", periods=n, freq="B")
    return pd.Series(prices, index=dates, name="Close")


@pytest.fixture(scope="session")
def ohlcv_df(price_series) -> pd.DataFrame:
    """
    Synthetic OHLCV DataFrame built around the price_series fixture.
    Mimics the output of DataProcessor.process().
    """
    rng = np.random.default_rng(42)
    n   = len(price_series)
    close = price_series.values

    high   = close * (1 + rng.uniform(0.001, 0.015, n))
    low    = close * (1 - rng.uniform(0.001, 0.015, n))
    open_  = close * (1 + rng.uniform(-0.008, 0.008, n))
    volume = rng.integers(1_000_000, 50_000_000, n).astype(float)

    df = pd.DataFrame({
        "Open":        open_,
        "High":        high,
        "Low":         low,
        "Close":       close,
        "Volume":      volume,
        "Returns":     pd.Series(close).pct_change().values,
        "Log_Returns": np.log(pd.Series(close) / pd.Series(close).shift(1)).values,
    }, index=price_series.index)

    return df.dropna()


@pytest.fixture(scope="session")
def train_df(ohlcv_df) -> pd.DataFrame:
    """First 80% of ohlcv_df for training."""
    n = int(len(ohlcv_df) * 0.8)
    return ohlcv_df.iloc[:n]


@pytest.fixture(scope="session")
def test_df(ohlcv_df) -> pd.DataFrame:
    """Last 20% of ohlcv_df for evaluation."""
    n = int(len(ohlcv_df) * 0.8)
    return ohlcv_df.iloc[n:]


@pytest.fixture(scope="session")
def returns_array(price_series) -> np.ndarray:
    """Log returns as a numpy array."""
    return np.log(price_series / price_series.shift(1)).dropna().values


@pytest.fixture(scope="session")
def simulation_result(ohlcv_df):
    """
    Pre-computed SimulationResult using GBMEngine.
    Session-scoped — computed once, reused across all test modules.
    """
    from src.simulation.gbm_engine import GBMEngine

    engine = GBMEngine(seed=42)
    result = engine.run(
        initial_price=150.0,
        n_simulations=1_000,   # small for speed
        n_days=30,
        drift=0.08,
        volatility=0.20,
    )
    return result