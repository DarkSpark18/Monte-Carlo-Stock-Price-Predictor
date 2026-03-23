"""
Tests for src/analysis/statistics.py — all pure statistical functions.
"""

import numpy as np
import pandas as pd
import pytest

from src.analysis.statistics import (
    log_returns,
    simple_returns,
    cumulative_return,
    annualised_return,
    rolling_volatility,
    historical_volatility,
    parkinson_volatility,
    compute_drawdowns,
    maximum_drawdown,
    drawdown_duration,
    calmar_ratio,
    tail_statistics,
    jarque_bera_test,
    autocorrelation,
    simulation_confidence_intervals,
    path_statistics,
)


# ============================================================================
# Return calculations
# ============================================================================

class TestLogReturns:

    def test_output_length(self, price_series):
        lr = log_returns(price_series)
        assert len(lr) == len(price_series) - 1

    def test_no_nulls(self, price_series):
        assert log_returns(price_series).isnull().sum() == 0

    def test_approximately_continuous_compounding(self, price_series):
        """log(1 + r) ≈ r for small r — verify reasonable range."""
        lr = log_returns(price_series)
        assert lr.abs().max() < 0.30   # no >30% daily moves in synthetic data

    def test_recovers_price_from_cumsum(self, price_series):
        lr = log_returns(price_series)
        reconstructed = price_series.iloc[0] * np.exp(lr.cumsum())
        np.testing.assert_allclose(
            reconstructed.values,
            price_series.iloc[1:].values,
            rtol=1e-10,
        )


class TestSimpleReturns:

    def test_output_length(self, price_series):
        sr = simple_returns(price_series)
        assert len(sr) == len(price_series) - 1

    def test_no_nulls(self, price_series):
        assert simple_returns(price_series).isnull().sum() == 0


class TestCumulativeReturn:

    def test_rising_prices_positive(self, price_series):
        assert cumulative_return(price_series) > 0

    def test_flat_prices_zero(self):
        flat = pd.Series([100.0] * 20)
        assert cumulative_return(flat) == pytest.approx(0.0)

    def test_halved_prices_minus_half(self):
        prices = pd.Series([100.0, 50.0])
        assert cumulative_return(prices) == pytest.approx(-0.5)


class TestAnnualisedReturn:

    def test_positive_for_rising_prices(self, price_series):
        assert annualised_return(price_series) > 0

    def test_single_row_returns_zero(self, price_series):
        assert annualised_return(price_series.iloc[:1]) == 0.0

    def test_reasonable_range(self, price_series):
        ann = annualised_return(price_series)
        assert -1.0 < ann < 5.0   # synthetic GBM drift=8% should be near 0.08


# ============================================================================
# Volatility
# ============================================================================

class TestRollingVolatility:

    def test_output_series(self, price_series):
        vol = rolling_volatility(price_series, window=20)
        assert isinstance(vol, pd.Series)

    def test_same_length_as_input(self, price_series):
        vol = rolling_volatility(price_series, window=20)
        assert len(vol) == len(price_series)

    def test_positive_where_not_nan(self, price_series):
        vol = rolling_volatility(price_series, window=20).dropna()
        assert (vol >= 0).all()

    def test_annualise_flag(self, price_series):
        vol_ann   = rolling_volatility(price_series, window=20, annualise=True)
        vol_daily = rolling_volatility(price_series, window=20, annualise=False)
        # annualised should be larger (multiplied by √252)
        ratio = (vol_ann.dropna() / vol_daily.dropna()).mean()
        assert abs(ratio - np.sqrt(252)) < 0.01


class TestHistoricalVolatility:

    def test_returns_float(self, price_series):
        v = historical_volatility(price_series)
        assert isinstance(v, float)

    def test_positive(self, price_series):
        assert historical_volatility(price_series) > 0

    def test_higher_vol_for_noisier_series(self):
        rng   = np.random.default_rng(0)
        quiet = pd.Series(100 + np.cumsum(rng.normal(0, 0.5, 300)))
        noisy = pd.Series(100 + np.cumsum(rng.normal(0, 3.0, 300)))
        assert historical_volatility(noisy) > historical_volatility(quiet)


class TestParkinsonVolatility:

    def test_returns_float(self, ohlcv_df):
        v = parkinson_volatility(ohlcv_df["High"], ohlcv_df["Low"])
        assert isinstance(v, float)

    def test_positive(self, ohlcv_df):
        assert parkinson_volatility(ohlcv_df["High"], ohlcv_df["Low"]) > 0


# ============================================================================
# Drawdown analysis
# ============================================================================

class TestComputeDrawdowns:

    def test_output_series(self, price_series):
        dd = compute_drawdowns(price_series)
        assert isinstance(dd, pd.Series)

    def test_all_non_positive(self, price_series):
        dd = compute_drawdowns(price_series)
        assert (dd <= 0).all()

    def test_at_peak_zero(self):
        prices = pd.Series([100.0, 110.0, 120.0, 130.0])   # monotone rising
        dd = compute_drawdowns(prices)
        np.testing.assert_allclose(dd.values, 0.0, atol=1e-12)


class TestMaximumDrawdown:

    def test_returns_float(self, price_series):
        mdd = maximum_drawdown(price_series)
        assert isinstance(mdd, float)

    def test_negative_or_zero(self, price_series):
        assert maximum_drawdown(price_series) <= 0

    def test_known_drawdown(self):
        prices = pd.Series([100.0, 80.0, 90.0])   # 20% drawdown
        assert maximum_drawdown(prices) == pytest.approx(-0.20)


class TestDrawdownDuration:

    def test_returns_dict(self, price_series):
        info = drawdown_duration(price_series)
        assert isinstance(info, dict)
        for k in ["max_duration", "avg_duration", "n_drawdowns"]:
            assert k in info

    def test_no_drawdown_all_zero(self):
        rising = pd.Series([float(i) for i in range(1, 101)])
        info = drawdown_duration(rising)
        assert info["n_drawdowns"] == 0


class TestCalmarRatio:

    def test_returns_float(self, price_series):
        assert isinstance(calmar_ratio(price_series), float)

    def test_flat_prices_returns_zero(self):
        flat = pd.Series([100.0] * 50)
        assert calmar_ratio(flat) == 0.0


# ============================================================================
# Distribution & tail statistics
# ============================================================================

class TestTailStatistics:

    def test_all_keys_present(self, returns_array):
        stats = tail_statistics(returns_array)
        for k in ["mean", "std", "skewness", "kurtosis",
                  "min", "max", "p1", "p5", "p95", "p99"]:
            assert k in stats

    def test_ordering(self, returns_array):
        stats = tail_statistics(returns_array)
        assert stats["p5"]  <= stats["p95"]
        assert stats["p1"]  <= stats["p99"]
        assert stats["min"] <= stats["p1"]
        assert stats["p99"] <= stats["max"]


class TestJarqueBeraTest:

    def test_normal_data_high_pvalue(self):
        """Normally distributed data should fail to reject H0."""
        rng     = np.random.default_rng(42)
        normal  = rng.standard_normal(500)
        result  = jarque_bera_test(normal)
        assert result["p_value"] > 0.01

    def test_non_normal_low_pvalue(self):
        """Heavy-tailed (Student-t) data should reject normality."""
        rng       = np.random.default_rng(42)
        heavy     = np.concatenate([
            rng.standard_normal(400),
            rng.standard_normal(100) * 10,  # extreme outliers
        ])
        result = jarque_bera_test(heavy)
        assert result["p_value"] < 0.05

    def test_is_normal_bool(self, returns_array):
        result = jarque_bera_test(returns_array)
        assert isinstance(result["is_normal"], bool)


class TestAutocorrelation:

    def test_output_dict_keys(self, returns_array):
        acf = autocorrelation(returns_array, max_lags=5)
        assert set(acf.keys()) == {1, 2, 3, 4, 5}

    def test_values_in_range(self, returns_array):
        acf = autocorrelation(returns_array, max_lags=10)
        for v in acf.values():
            assert -1.0 <= v <= 1.0

    def test_iid_acf_near_zero(self):
        """IID data should have near-zero autocorrelation."""
        rng = np.random.default_rng(0)
        iid = rng.standard_normal(1000)
        acf = autocorrelation(iid, max_lags=5)
        for v in acf.values():
            assert abs(v) < 0.15   # within noise band


# ============================================================================
# Simulation-specific statistics
# ============================================================================

class TestSimulationConfidenceIntervals:

    @pytest.fixture
    def final_prices(self):
        rng = np.random.default_rng(42)
        return rng.lognormal(mean=np.log(150), sigma=0.2, size=5000)

    def test_keys_present(self, final_prices):
        ci = simulation_confidence_intervals(
            final_prices, initial_price=150.0, levels=(0.50, 0.95)
        )
        assert "0.5"  in ci
        assert "0.95" in ci

    def test_lower_lt_upper(self, final_prices):
        ci = simulation_confidence_intervals(
            final_prices, 150.0, levels=(0.50, 0.95)
        )
        for level_data in ci.values():
            assert level_data["lower"] <= level_data["upper"]

    def test_wider_at_higher_confidence(self, final_prices):
        ci = simulation_confidence_intervals(
            final_prices, 150.0, levels=(0.50, 0.95)
        )
        width_50 = ci["0.5"]["upper"]  - ci["0.5"]["lower"]
        width_95 = ci["0.95"]["upper"] - ci["0.95"]["lower"]
        assert width_95 > width_50


class TestPathStatistics:

    def test_output_keys(self, simulation_result):
        stats = path_statistics(simulation_result.paths)
        for k in ["mean", "std", "p5", "p25", "p50", "p75", "p95"]:
            assert k in stats

    def test_shapes_match_paths(self, simulation_result):
        stats = path_statistics(simulation_result.paths)
        n_cols = simulation_result.paths.shape[1]
        for arr in stats.values():
            assert arr.shape == (n_cols,)

    def test_p5_lt_p95(self, simulation_result):
        stats = path_statistics(simulation_result.paths)
        assert (stats["p5"] <= stats["p95"]).all()