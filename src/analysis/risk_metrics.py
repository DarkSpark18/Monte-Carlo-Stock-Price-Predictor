"""
Risk Metrics Module
Comprehensive risk and performance metrics for both simulated paths
and historical price data.

All metrics follow industry-standard definitions used by quantitative
finance practitioners. Inputs are either a SimulationResult (for
forward-looking metrics) or a historical price Series (for realised metrics).

Usage:
    from src.analysis.risk_metrics import RiskMetrics

    rm = RiskMetrics()

    # From simulation output
    metrics = rm.from_simulation(result)

    # From historical data
    metrics = rm.from_history(price_series)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.analysis.statistics import (
    log_returns,
    simple_returns,
    annualised_return,
    historical_volatility,
    maximum_drawdown,
    compute_drawdowns,
    tail_statistics,
    simulation_confidence_intervals,
    calmar_ratio,
    jarque_bera_test,
)
from src.simulation.base_simulator import SimulationResult
from src.utils import get_logger, get_config

logger = get_logger(__name__)


class RiskMetrics:
    """
    Compute risk and performance metrics from simulations or history.

    Provides two entry points:
        from_simulation(result)  – forward-looking metrics from MC output
        from_history(prices)     – realised metrics from historical prices

    Individual metric methods are also public so the Streamlit dashboard
    can call them selectively without recomputing everything.

    Attributes:
        risk_free_rate:    Annual risk-free rate (from config)
        confidence_levels: VaR/CVaR confidence levels (from config)
        periods_per_year:  252 trading days
    """

    def __init__(
        self,
        risk_free_rate: Optional[float] = None,
        confidence_levels: Optional[List[float]] = None,
        periods_per_year: int = 252,
    ):
        """
        Args:
            risk_free_rate:    Override config risk-free rate
            confidence_levels: Override config confidence levels
            periods_per_year:  252 for daily data

        Example:
            rm = RiskMetrics(risk_free_rate=0.05)
        """
        cfg = get_config().simulation.risk_metrics
        self.risk_free_rate    = risk_free_rate    or cfg.risk_free_rate
        self.confidence_levels = confidence_levels or cfg.confidence_levels
        self.periods_per_year  = periods_per_year

        logger.info(
            "RiskMetrics initialised",
            risk_free_rate=self.risk_free_rate,
            confidence_levels=self.confidence_levels,
        )

    # ------------------------------------------------------------------
    # Primary entry points
    # ------------------------------------------------------------------

    def from_simulation(
        self, result: SimulationResult
    ) -> Dict[str, float]:
        """
        Compute the full risk metric suite from a SimulationResult.

        Args:
            result: Output of MonteCarloEngine.simulate() or simulate_from_data()

        Returns:
            Dict of metric_name → float, including:
            var_*, cvar_*, mean_return, std_return, sharpe, sortino,
            prob_of_profit, max_simulated_loss, confidence_intervals

        Example:
            result = mc.simulate_from_data(clean_df)
            metrics = rm.from_simulation(result)
            print(metrics['var_0.95'])
        """
        logger.info(
            "Computing risk metrics from simulation",
            engine=result.engine,
            n_sim=result.n_simulations,
        )

        fp = result.final_prices
        ip = result.initial_price
        sim_returns = result.returns       # (final - initial) / initial

        metrics: Dict = {
            "engine":         result.engine,
            "n_simulations":  result.n_simulations,
            "n_days":         result.n_days,
            "initial_price":  ip,
            "mean_final":     result.mean_final_price,
            "median_final":   result.median_final_price,
            "std_final":      float(fp.std()),
        }

        # VaR and CVaR at all configured confidence levels
        for level in self.confidence_levels:
            metrics[f"var_{level}"]  = self.value_at_risk(fp, ip, level)
            metrics[f"cvar_{level}"] = self.conditional_var(fp, ip, level)

        # Return distribution metrics
        metrics.update({
            "mean_return":      float(sim_returns.mean()),
            "std_return":       float(sim_returns.std()),
            "skewness":         float(self._skewness(sim_returns)),
            "kurtosis":         float(self._kurtosis(sim_returns)),
            "prob_of_profit":   result.probability_of_profit(),
            "max_gain":         float((fp.max() - ip) / ip),
            "max_loss":         float((fp.min() - ip) / ip),
        })

        # Sharpe-like ratio on simulated returns
        metrics["sharpe_sim"] = self.sharpe_ratio_from_returns(
            sim_returns,
            risk_free=self.risk_free_rate * result.n_days / self.periods_per_year,
        )

        # Confidence intervals at configured levels
        ci = simulation_confidence_intervals(fp, ip, tuple(self.confidence_levels))
        for level_str, bounds in ci.items():
            for k, v in bounds.items():
                metrics[f"ci_{level_str}_{k}"] = v

        logger.success(
            "Simulation metrics computed",
            var_95=f"{metrics.get('var_0.95', 'n/a')}",
            prob_profit=f"{metrics['prob_of_profit']:.4f}",
        )
        return metrics

    def from_history(
        self, prices: pd.Series, benchmark: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """
        Compute realised risk metrics from a historical price series.

        Args:
            prices:    Historical Close price series
            benchmark: Optional benchmark prices for beta/alpha calculation

        Returns:
            Dict of metric_name → float, including:
            annualised_return, volatility, sharpe, sortino, calmar,
            max_drawdown, var_*, cvar_*, beta, alpha, information_ratio

        Example:
            metrics = rm.from_history(clean_df['Close'])
        """
        logger.info("Computing historical risk metrics", rows=len(prices))

        lr = log_returns(prices)
        sr = simple_returns(prices)

        metrics: Dict = {
            "annualised_return": annualised_return(prices, self.periods_per_year),
            "annualised_vol":    historical_volatility(prices, periods_per_year=self.periods_per_year),
            "total_return":      float(prices.iloc[-1] / prices.iloc[0] - 1),
            "max_drawdown":      maximum_drawdown(prices),
            "calmar_ratio":      calmar_ratio(prices, self.periods_per_year),
        }

        # Sharpe and Sortino
        metrics["sharpe"]  = self.sharpe_ratio(lr)
        metrics["sortino"] = self.sortino_ratio(lr)
        metrics["omega"]   = self.omega_ratio(lr)

        # Historical VaR / CVaR on daily log-returns
        for level in self.confidence_levels:
            metrics[f"hist_var_{level}"]  = self.historical_var(lr, level)
            metrics[f"hist_cvar_{level}"] = self.historical_cvar(lr, level)

        # Distribution stats
        tail = tail_statistics(lr.values)
        metrics.update({
            "skewness": tail["skewness"],
            "kurtosis": tail["kurtosis"],
            "is_normal": jarque_bera_test(lr.values)["is_normal"],
        })

        # Benchmark-dependent metrics
        if benchmark is not None:
            bm_lr = log_returns(benchmark)
            metrics["beta"]  = self.beta(lr, bm_lr)
            metrics["alpha"] = self.alpha(lr, bm_lr)
            metrics["information_ratio"] = self.information_ratio(lr, bm_lr)
            metrics["treynor_ratio"] = self.treynor_ratio(lr, metrics["beta"])

        logger.success(
            "Historical metrics computed",
            sharpe=f"{metrics['sharpe']:.4f}",
            max_dd=f"{metrics['max_drawdown']:.4f}",
        )
        return metrics

    # ------------------------------------------------------------------
    # Individual metric methods (called by dashboard selectively)
    # ------------------------------------------------------------------

    def value_at_risk(
        self,
        final_prices: np.ndarray,
        initial_price: float,
        confidence: float = 0.95,
    ) -> float:
        """
        Simulation-based Value at Risk.

        Maximum expected loss (as positive dollar amount) at the given
        confidence level over the simulation horizon.

        Args:
            final_prices:  Terminal price array from simulation
            initial_price: S₀
            confidence:    e.g. 0.95 for 95% VaR

        Returns:
            float – VaR as positive loss amount (e.g. 12.50 means -$12.50)

        Example:
            var = rm.value_at_risk(result.final_prices, 150.0, 0.95)
        """
        quantile = np.percentile(final_prices, (1 - confidence) * 100)
        return float(max(initial_price - quantile, 0.0))

    def conditional_var(
        self,
        final_prices: np.ndarray,
        initial_price: float,
        confidence: float = 0.95,
    ) -> float:
        """
        Conditional Value at Risk (Expected Shortfall).

        Expected loss given that the loss exceeds VaR.
        CVaR is always >= VaR and is a coherent risk measure.

        Args:
            final_prices:  Terminal price array
            initial_price: S₀
            confidence:    Confidence level

        Returns:
            float – CVaR as positive loss amount

        Example:
            cvar = rm.conditional_var(result.final_prices, 150.0, 0.95)
        """
        threshold = np.percentile(final_prices, (1 - confidence) * 100)
        tail = final_prices[final_prices <= threshold]
        if len(tail) == 0:
            return self.value_at_risk(final_prices, initial_price, confidence)
        return float(max(initial_price - tail.mean(), 0.0))

    def historical_var(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
    ) -> float:
        """
        Historical (non-parametric) VaR from realised return series.

        Args:
            returns:    Daily return series
            confidence: Confidence level

        Returns:
            float – VaR as positive loss fraction (e.g. 0.025 = -2.5% loss)
        """
        return float(-np.percentile(returns, (1 - confidence) * 100))

    def historical_cvar(
        self,
        returns: pd.Series,
        confidence: float = 0.95,
    ) -> float:
        """
        Historical CVaR (Expected Shortfall) from realised returns.

        Args:
            returns:    Daily return series
            confidence: Confidence level

        Returns:
            float – CVaR as positive loss fraction
        """
        threshold = np.percentile(returns, (1 - confidence) * 100)
        tail = returns[returns <= threshold]
        if len(tail) == 0:
            return self.historical_var(returns, confidence)
        return float(-tail.mean())

    def sharpe_ratio(
        self,
        returns: pd.Series,
        risk_free_rate: Optional[float] = None,
    ) -> float:
        """
        Annualised Sharpe ratio: (Rp - Rf) / σp

        Args:
            returns:        Daily log-return series
            risk_free_rate: Annual rate (default from config)

        Returns:
            float – annualised Sharpe ratio

        Example:
            sharpe = rm.sharpe_ratio(log_returns(prices))
        """
        rfr = risk_free_rate if risk_free_rate is not None else self.risk_free_rate
        daily_rf = rfr / self.periods_per_year
        excess = returns - daily_rf
        if excess.std() < 1e-10:
            return 0.0
        return float(excess.mean() / excess.std() * np.sqrt(self.periods_per_year))

    def sharpe_ratio_from_returns(
        self,
        returns: np.ndarray,
        risk_free: float = 0.0,
    ) -> float:
        """
        Sharpe ratio from a raw returns array (used for simulation output).

        Args:
            returns:    Array of returns (not annualised)
            risk_free:  Risk-free return for the same period

        Returns:
            float – Sharpe ratio
        """
        excess = returns - risk_free
        std = excess.std()
        if std < 1e-10:
            return 0.0
        return float(excess.mean() / std)

    def sortino_ratio(
        self,
        returns: pd.Series,
        risk_free_rate: Optional[float] = None,
        mar: float = 0.0,
    ) -> float:
        """
        Sortino ratio: penalises only downside volatility.

        Sortino = (Rp - Rf) / σ_downside

        Args:
            returns:        Daily log-return series
            risk_free_rate: Annual risk-free rate
            mar:            Minimum acceptable return (daily)

        Returns:
            float – annualised Sortino ratio

        Example:
            sortino = rm.sortino_ratio(log_returns(prices))
        """
        rfr = risk_free_rate if risk_free_rate is not None else self.risk_free_rate
        daily_rf = rfr / self.periods_per_year
        excess = returns - daily_rf
        downside = returns[returns < mar] - mar
        if len(downside) == 0 or downside.std() < 1e-10:
            return 0.0
        downside_vol = float(np.sqrt((downside ** 2).mean()))
        return float(excess.mean() / downside_vol * np.sqrt(self.periods_per_year))

    def omega_ratio(
        self,
        returns: pd.Series,
        threshold: float = 0.0,
    ) -> float:
        """
        Omega ratio: probability-weighted ratio of gains to losses.

        Omega = E[max(R - threshold, 0)] / E[max(threshold - R, 0)]

        Args:
            returns:   Daily return series
            threshold: Return threshold (default 0)

        Returns:
            float – Omega ratio (> 1 is net positive)

        Example:
            omega = rm.omega_ratio(log_returns(prices))
        """
        gains  = returns[returns > threshold] - threshold
        losses = threshold - returns[returns <= threshold]
        if losses.sum() < 1e-10:
            return float("inf")
        return float(gains.sum() / losses.sum())

    def beta(
        self,
        asset_returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> float:
        """
        CAPM beta: Cov(Ra, Rm) / Var(Rm)

        Args:
            asset_returns:     Asset log-return series
            benchmark_returns: Benchmark log-return series

        Returns:
            float – beta
        """
        aligned = pd.concat([asset_returns, benchmark_returns], axis=1).dropna()
        if len(aligned) < 2:
            return 1.0
        cov_m = np.cov(aligned.iloc[:, 0].values, aligned.iloc[:, 1].values)
        bench_var = cov_m[1, 1]
        return float(cov_m[0, 1] / bench_var) if bench_var > 1e-12 else 1.0

    def alpha(
        self,
        asset_returns: pd.Series,
        benchmark_returns: pd.Series,
        risk_free_rate: Optional[float] = None,
    ) -> float:
        """
        Jensen's alpha: Ra - [Rf + β(Rm - Rf)]

        Args:
            asset_returns:     Asset log-return series
            benchmark_returns: Benchmark log-return series
            risk_free_rate:    Annual risk-free rate

        Returns:
            float – annualised alpha
        """
        rfr = (risk_free_rate or self.risk_free_rate) / self.periods_per_year
        b = self.beta(asset_returns, benchmark_returns)
        alpha_daily = (asset_returns.mean() - rfr) - b * (benchmark_returns.mean() - rfr)
        return float(alpha_daily * self.periods_per_year)

    def information_ratio(
        self,
        asset_returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> float:
        """
        Information ratio: (Ra - Rb) / tracking_error

        Args:
            asset_returns:     Asset return series
            benchmark_returns: Benchmark return series

        Returns:
            float – annualised information ratio
        """
        aligned = pd.concat([asset_returns, benchmark_returns], axis=1).dropna()
        active = aligned.iloc[:, 0] - aligned.iloc[:, 1]
        te = active.std()
        if te < 1e-10:
            return 0.0
        return float(active.mean() / te * np.sqrt(self.periods_per_year))

    def treynor_ratio(
        self,
        returns: pd.Series,
        beta_val: float,
        risk_free_rate: Optional[float] = None,
    ) -> float:
        """
        Treynor ratio: (Rp - Rf) / β

        Args:
            returns:        Daily log-return series
            beta_val:       Pre-computed beta
            risk_free_rate: Annual risk-free rate

        Returns:
            float – annualised Treynor ratio
        """
        rfr = (risk_free_rate or self.risk_free_rate) / self.periods_per_year
        if abs(beta_val) < 1e-10:
            return 0.0
        excess_ann = (returns.mean() - rfr) * self.periods_per_year
        return float(excess_ann / beta_val)

    def tail_ratio(self, returns: pd.Series) -> float:
        """
        Tail ratio: |p95| / |p5|  – ratio of right to left tail size.

        > 1 means right tail is fatter (positive skew).
        < 1 means left tail is fatter (crash risk).

        Args:
            returns: Daily return series

        Returns:
            float – tail ratio
        """
        p95 = abs(np.percentile(returns, 95))
        p5  = abs(np.percentile(returns, 5))
        if p5 < 1e-10:
            return 1.0
        return float(p95 / p5)

    def gain_to_pain_ratio(self, returns: pd.Series) -> float:
        """
        Gain-to-Pain ratio: sum of all returns / sum of |negative returns|

        Args:
            returns: Daily return series

        Returns:
            float – gain-to-pain ratio
        """
        total_gain = returns.sum()
        total_pain = abs(returns[returns < 0].sum())
        if total_pain < 1e-10:
            return float("inf")
        return float(total_gain / total_pain)

    # ------------------------------------------------------------------
    # Full scorecard
    # ------------------------------------------------------------------

    def scorecard(
        self,
        prices: pd.Series,
        simulation_result: Optional[SimulationResult] = None,
        benchmark: Optional[pd.Series] = None,
    ) -> Dict[str, float]:
        """
        Produce a complete risk scorecard combining historical and
        (optionally) simulation-based metrics.

        Args:
            prices:            Historical price series
            simulation_result: Optional SimulationResult for forward metrics
            benchmark:         Optional benchmark price series

        Returns:
            Dict of all available metrics

        Example:
            scorecard = rm.scorecard(clean_df['Close'], result)
        """
        metrics = self.from_history(prices, benchmark=benchmark)

        if simulation_result is not None:
            sim_metrics = self.from_simulation(simulation_result)
            # Prefix simulation metrics to avoid key collision
            for k, v in sim_metrics.items():
                if k not in metrics:
                    metrics[f"sim_{k}"] = v

        logger.info("Scorecard generated", n_metrics=len(metrics))
        return metrics

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _skewness(arr: np.ndarray) -> float:
        from scipy.stats import skew
        return float(skew(arr))

    @staticmethod
    def _kurtosis(arr: np.ndarray) -> float:
        from scipy.stats import kurtosis
        return float(kurtosis(arr))


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import yfinance as yf
    from src.simulation.monte_carlo_engine import MonteCarloEngine
    from src.data.data_processor import DataProcessor

    print("=" * 60)
    print("RiskMetrics – smoke test")
    print("=" * 60)

    raw   = yf.Ticker("AAPL").history(period="2y")
    bm    = yf.Ticker("SPY").history(period="2y")

    prices = raw["Close"]
    bm_prices = bm["Close"]

    rm = RiskMetrics()

    print("\n[1] Historical metrics:")
    hist = rm.from_history(prices, benchmark=bm_prices)
    for k in ["annualised_return", "annualised_vol", "sharpe", "sortino",
              "max_drawdown", "calmar_ratio", "beta", "alpha", "omega"]:
        print(f"  {k:25s}: {hist.get(k, 'n/a'):.4f}")

    print(f"\n  VaR  95%: {hist['hist_var_0.95']:.4f}")
    print(f"  CVaR 95%: {hist['hist_cvar_0.95']:.4f}")

    print("\n[2] Simulation metrics:")
    from src.data.data_fetcher import StockDataFetcher
    processor = DataProcessor()
    fetcher = StockDataFetcher()
    data_raw = fetcher.fetch("AAPL", period="2y")
    clean = processor.process(data_raw, "AAPL")

    mc = MonteCarloEngine(seed=42)
    result = mc.simulate_from_data(clean, n_simulations=10_000, n_days=90)

    sim = rm.from_simulation(result)
    print(f"  VaR  95%    : ${sim['var_0.95']:.2f}")
    print(f"  CVaR 95%    : ${sim['cvar_0.95']:.2f}")
    print(f"  P(profit)   : {sim['prob_of_profit']:.4f}")
    print(f"  Mean final  : ${sim['mean_final']:.2f}")

    print("\n[3] Full scorecard:")
    card = rm.scorecard(prices, result)
    print(f"  Total metrics: {len(card)}")

    print("\n✓ RiskMetrics working correctly!")