"""
Statistics Module
Core statistical calculations used across risk metrics, backtesting,
and performance analysis.

All functions are pure (no side-effects) and operate on numpy arrays
or pandas Series/DataFrames so they compose cleanly with SimulationResult
and historical price data alike.

Usage:
    from src.analysis.statistics import (
        rolling_volatility, compute_drawdowns, autocorrelation,
        jarque_bera_test, tail_statistics
    )
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.utils import get_logger

logger = get_logger(__name__)


# ============================================================================
# RETURN CALCULATIONS
# ============================================================================

def log_returns(prices: pd.Series) -> pd.Series:
    """
    Compute log returns from a price series.

    Args:
        prices: Price series (e.g. Close column)

    Returns:
        pd.Series of log returns with NaN dropped
    """
    return np.log(prices / prices.shift(1)).dropna()


def simple_returns(prices: pd.Series) -> pd.Series:
    """
    Compute simple (arithmetic) returns from a price series.

    Args:
        prices: Price series

    Returns:
        pd.Series of simple returns with NaN dropped
    """
    return prices.pct_change().dropna()


def cumulative_return(prices: pd.Series) -> float:
    """
    Total return over the full price series.

    Args:
        prices: Price series

    Returns:
        float – total return as decimal (0.15 = 15%)
    """
    return float(prices.iloc[-1] / prices.iloc[0] - 1)


def annualised_return(
    prices: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Annualise the geometric mean return from a price series.

    Args:
        prices:           Price series
        periods_per_year: Trading periods per year (252 daily)

    Returns:
        float – annualised return
    """
    n = len(prices) - 1
    if n <= 0:
        return 0.0
    total_ret = prices.iloc[-1] / prices.iloc[0]
    years = n / periods_per_year
    return float(total_ret ** (1 / years) - 1)


# ============================================================================
# VOLATILITY
# ============================================================================

def rolling_volatility(
    prices: pd.Series,
    window: int = 20,
    annualise: bool = True,
    periods_per_year: int = 252,
) -> pd.Series:
    """
    Rolling realised volatility from log returns.

    Args:
        prices:           Price series
        window:           Rolling window in periods
        annualise:        Multiply by √(periods_per_year) if True
        periods_per_year: Trading periods per year

    Returns:
        pd.Series of rolling volatility
    """
    lr = log_returns(prices)
    vol = lr.rolling(window).std()
    if annualise:
        vol = vol * np.sqrt(periods_per_year)
    return vol


def historical_volatility(
    prices: pd.Series,
    window: int = 20,
    periods_per_year: int = 252,
) -> float:
    """
    Single annualised volatility estimate from the last `window` periods.

    Args:
        prices:           Price series
        window:           Lookback window
        periods_per_year: 252 for daily data

    Returns:
        float – annualised volatility
    """
    lr = log_returns(prices)
    return float(lr.tail(window).std() * np.sqrt(periods_per_year))


def parkinson_volatility(
    high: pd.Series,
    low: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Parkinson high-low range volatility estimator.

    More efficient than close-to-close for intraday-range data.

    Formula: σ = sqrt(1/(4n ln2) · Σ(ln(H/L))²) · √252

    Args:
        high:             High price series
        low:              Low price series
        periods_per_year: 252 for daily data

    Returns:
        float – annualised Parkinson volatility
    """
    log_hl = np.log(high / low)
    variance = (1 / (4 * np.log(2))) * (log_hl ** 2).mean()
    return float(np.sqrt(variance * periods_per_year))


# ============================================================================
# DRAWDOWN ANALYSIS
# ============================================================================

def compute_drawdowns(prices: pd.Series) -> pd.Series:
    """
    Compute the drawdown series: percentage decline from the running peak.

    Args:
        prices: Price series

    Returns:
        pd.Series of drawdown values (negative, e.g. -0.15 = -15%)
    """
    rolling_max = prices.cummax()
    drawdown = (prices - rolling_max) / rolling_max
    return drawdown


def maximum_drawdown(prices: pd.Series) -> float:
    """
    Maximum drawdown: largest peak-to-trough decline.

    Args:
        prices: Price series

    Returns:
        float – maximum drawdown (negative, e.g. -0.35)
    """
    return float(compute_drawdowns(prices).min())


def drawdown_duration(prices: pd.Series) -> Dict[str, int]:
    """
    Analyse drawdown duration statistics.

    Args:
        prices: Price series

    Returns:
        Dict with max_duration, avg_duration, n_drawdowns (in periods)
    """
    dd = compute_drawdowns(prices)
    in_drawdown = dd < 0

    durations = []
    current = 0
    for val in in_drawdown:
        if val:
            current += 1
        else:
            if current > 0:
                durations.append(current)
            current = 0
    if current > 0:
        durations.append(current)

    if not durations:
        return {"max_duration": 0, "avg_duration": 0, "n_drawdowns": 0}

    return {
        "max_duration": int(max(durations)),
        "avg_duration": int(np.mean(durations)),
        "n_drawdowns":  len(durations),
    }


def calmar_ratio(
    prices: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Calmar ratio: annualised return / |maximum drawdown|.

    Args:
        prices:           Price series
        periods_per_year: 252 for daily

    Returns:
        float – Calmar ratio (higher is better)
    """
    ann_ret = annualised_return(prices, periods_per_year)
    mdd = abs(maximum_drawdown(prices))
    if mdd < 1e-10:
        return 0.0
    return float(ann_ret / mdd)


# ============================================================================
# DISTRIBUTION & TAIL STATISTICS
# ============================================================================

def tail_statistics(returns: np.ndarray) -> Dict[str, float]:
    """
    Compute higher-order moments and tail risk measures.

    Args:
        returns: Array of returns (log or simple)

    Returns:
        Dict with mean, std, skewness, kurtosis, min, max,
              p1, p5, p95, p99
    """
    return {
        "mean":     float(returns.mean()),
        "std":      float(returns.std()),
        "skewness": float(stats.skew(returns)),
        "kurtosis": float(stats.kurtosis(returns)),   # excess kurtosis
        "min":      float(returns.min()),
        "max":      float(returns.max()),
        "p1":       float(np.percentile(returns, 1)),
        "p5":       float(np.percentile(returns, 5)),
        "p95":      float(np.percentile(returns, 95)),
        "p99":      float(np.percentile(returns, 99)),
    }


def jarque_bera_test(returns: np.ndarray) -> Dict[str, float]:
    """
    Jarque-Bera normality test on return distribution.

    H₀: returns are normally distributed
    Low p-value → reject normality (fat tails / skew detected)

    Args:
        returns: Array of returns

    Returns:
        Dict with statistic, p_value, is_normal (p > 0.05)
    """
    jb_stat, p_value = stats.jarque_bera(returns)
    return {
        "statistic": float(jb_stat),
        "p_value":   float(p_value),
        "is_normal": bool(p_value > 0.05),
    }


def autocorrelation(
    returns: np.ndarray,
    max_lags: int = 10,
) -> Dict[int, float]:
    """
    Compute autocorrelation of returns at lags 1..max_lags.

    Significant autocorrelation at lag 1 may indicate momentum or
    mean-reversion effects not captured by GBM.

    Args:
        returns:  Array of returns
        max_lags: Maximum lag to compute

    Returns:
        Dict mapping lag → autocorrelation coefficient
    """
    result = {}
    for lag in range(1, max_lags + 1):
        if len(returns) > lag:
            corr = float(np.corrcoef(returns[:-lag], returns[lag:])[0, 1])
            result[lag] = corr
    return result


def ljung_box_test(
    returns: np.ndarray,
    lags: int = 10,
) -> Dict[str, float]:
    """
    Ljung-Box test for autocorrelation in returns.

    H₀: no autocorrelation up to `lags`
    Low p-value → serial correlation detected.

    Args:
        returns: Array of returns
        lags:    Number of lags to test

    Returns:
        Dict with statistic and p_value
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    result = acorr_ljungbox(returns, lags=[lags], return_df=True)
    return {
        "statistic": float(result["lb_stat"].iloc[-1]),
        "p_value":   float(result["lb_pvalue"].iloc[-1]),
    }


# ============================================================================
# CORRELATION & BETA
# ============================================================================

def rolling_correlation(
    series_a: pd.Series,
    series_b: pd.Series,
    window: int = 60,
) -> pd.Series:
    """
    Rolling Pearson correlation between two return series.

    Args:
        series_a: First return series
        series_b: Second return series
        window:   Rolling window

    Returns:
        pd.Series of rolling correlations
    """
    return series_a.rolling(window).corr(series_b)


def beta(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """
    Compute CAPM beta of asset vs benchmark.

    β = Cov(rₐ, rₘ) / Var(rₘ)

    Args:
        asset_returns:     Asset return series
        benchmark_returns: Benchmark (e.g. S&P 500) return series

    Returns:
        float – beta coefficient
    """
    aligned = pd.concat([asset_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 2:
        return 1.0
    cov_matrix = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])
    bench_var = cov_matrix[1, 1]
    if bench_var < 1e-12:
        return 1.0
    return float(cov_matrix[0, 1] / bench_var)


# ============================================================================
# SIMULATION-SPECIFIC STATISTICS
# ============================================================================

def simulation_confidence_intervals(
    final_prices: np.ndarray,
    initial_price: float,
    levels: Tuple[float, ...] = (0.50, 0.75, 0.95, 0.99),
) -> Dict[str, Dict[str, float]]:
    """
    Compute price confidence intervals from simulated terminal prices.

    Args:
        final_prices:  Array of terminal prices from simulation
        initial_price: Starting price S₀
        levels:        Confidence levels to compute

    Returns:
        Dict mapping confidence level → {'lower': price, 'upper': price,
                                          'lower_ret': return, 'upper_ret': return}

    Example:
        ci = simulation_confidence_intervals(result.final_prices, 150.0)
        print(ci['0.95'])  # {'lower': 120.5, 'upper': 195.3, ...}
    """
    result = {}
    for level in levels:
        tail = (1 - level) / 2
        lower = float(np.percentile(final_prices, tail * 100))
        upper = float(np.percentile(final_prices, (1 - tail) * 100))
        result[str(level)] = {
            "lower":      lower,
            "upper":      upper,
            "lower_ret":  (lower - initial_price) / initial_price,
            "upper_ret":  (upper - initial_price) / initial_price,
        }
    return result


def path_statistics(paths: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute cross-sectional statistics at every time step along paths.

    Args:
        paths: (n_simulations, n_days+1) price path array

    Returns:
        Dict with 'mean', 'std', 'p5', 'p25', 'p50', 'p75', 'p95' arrays
        each of shape (n_days+1,)
    """
    return {
        "mean": paths.mean(axis=0),
        "std":  paths.std(axis=0),
        "p5":   np.percentile(paths, 5,  axis=0),
        "p25":  np.percentile(paths, 25, axis=0),
        "p50":  np.percentile(paths, 50, axis=0),
        "p75":  np.percentile(paths, 75, axis=0),
        "p95":  np.percentile(paths, 95, axis=0),
    }


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import yfinance as yf

    print("=" * 60)
    print("Statistics Module – smoke test")
    print("=" * 60)

    raw = yf.Ticker("AAPL").history(period="2y")
    prices = raw["Close"]

    print(f"\nAAPL 2-year stats:")
    print(f"  Cumulative return    : {cumulative_return(prices):.4f}")
    print(f"  Annualised return    : {annualised_return(prices):.4f}")
    print(f"  Historical vol (20d) : {historical_volatility(prices):.4f}")
    print(f"  Max drawdown         : {maximum_drawdown(prices):.4f}")
    print(f"  Calmar ratio         : {calmar_ratio(prices):.4f}")

    lr = log_returns(prices).values
    tail = tail_statistics(lr)
    print(f"\nReturn distribution:")
    print(f"  Skewness : {tail['skewness']:.4f}")
    print(f"  Kurtosis : {tail['kurtosis']:.4f}")

    jb = jarque_bera_test(lr)
    print(f"\nJarque-Bera test:")
    print(f"  Statistic : {jb['statistic']:.4f}")
    print(f"  p-value   : {jb['p_value']:.6f}")
    print(f"  Normal    : {jb['is_normal']}")

    acf = autocorrelation(lr, max_lags=5)
    print(f"\nAutocorrelation (lags 1-5):")
    for lag, val in acf.items():
        print(f"  lag {lag}: {val:.4f}")

    dd_info = drawdown_duration(prices)
    print(f"\nDrawdown duration: {dd_info}")

    print("\n✓ Statistics module working correctly!")