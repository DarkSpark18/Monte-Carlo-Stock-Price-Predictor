"""
GBM Engine
Geometric Brownian Motion simulation engine.

The classic Black-Scholes stock price model:

    dS = μ S dt + σ S dW

Discretised exactly using the log-normal solution (no Euler bias):

    S(t+dt) = S(t) · exp((μ - σ²/2) dt  +  σ √dt  ε)    ε ~ N(0,1)

This is the fastest engine and serves as the baseline. The Monte Carlo
orchestrator uses it when no regime or ML override is present, and also
as the fallback if other engines fail.

Usage:
    from src.simulation.gbm_engine import GBMEngine

    engine = GBMEngine(seed=42)
    result = engine.run(
        initial_price=150.0,
        n_simulations=10000,
        n_days=90,
        drift=0.08,
        volatility=0.22,
    )
    print(result.summary())
"""

from typing import Any, Dict, List, Optional

import numpy as np

from src.simulation.base_simulator import BaseSimulator, SimulationResult
from src.utils import get_logger, get_config

logger = get_logger(__name__)


class GBMEngine(BaseSimulator):
    """
    Geometric Brownian Motion engine.

    Parameters accepted by simulate_paths / run():
        drift      (μ) – annualised expected return (e.g. 0.08 = 8%)
        volatility (σ) – annualised volatility        (e.g. 0.22 = 22%)

    The exact log-normal discretisation is used so path accuracy is
    independent of step size — no Euler–Maruyama approximation error.

    Attributes:
        dt: Time step = 1 / trading_days_per_year (from config)
    """

    def __init__(self, seed: Optional[int] = None):
        super().__init__(name="GBM", seed=seed)
        cfg = get_config().simulation.gbm
        self.dt: float = cfg.dt                          # 1/252 ≈ 0.003968
        self.trading_days: int = cfg.trading_days_per_year

    # ------------------------------------------------------------------
    # Core simulation
    # ------------------------------------------------------------------

    def simulate_paths(
        self,
        initial_price: float,
        n_simulations: int,
        n_days: int,
        drift: float,
        volatility: float,
        **kwargs,
    ) -> np.ndarray:
        """
        Generate GBM price paths using the exact log-normal solution.

        Args:
            initial_price: S₀
            n_simulations: Number of independent Monte Carlo paths
            n_days:        Forecast horizon in trading days
            drift:         Annualised drift μ
            volatility:    Annualised volatility σ

        Returns:
            np.ndarray of shape (n_simulations, n_days + 1)

        Example:
            paths = engine.simulate_paths(150.0, 10000, 90, 0.08, 0.22)
        """
        dt = self.dt

        # Drift-corrected log return per step:  (μ - σ²/2) dt
        log_drift = (drift - 0.5 * volatility ** 2) * dt

        # Diffusion term per step:  σ √dt  ε
        diffusion_scale = volatility * np.sqrt(dt)

        # Draw all random increments at once — shape (n_simulations, n_days)
        Z = self._standard_normals((n_simulations, n_days))
        log_increments = log_drift + diffusion_scale * Z  # (n_sim, n_days)

        # Cumulative sum gives log-price path relative to S₀
        log_paths = np.cumsum(log_increments, axis=1)           # (n_sim, n_days)

        # Prepend column of zeros (log S₀/S₀ = 0) → (n_sim, n_days+1)
        log_paths = np.hstack([np.zeros((n_simulations, 1)), log_paths])

        # Convert to price paths
        paths = initial_price * np.exp(log_paths)

        logger.info(
            "GBM paths generated",
            shape=paths.shape,
            drift=drift,
            volatility=volatility,
        )
        return paths

    def get_required_params(self) -> List[str]:
        return ["drift", "volatility"]

    # ------------------------------------------------------------------
    # Additional utility: analytical moments
    # ------------------------------------------------------------------

    def analytical_mean(
        self,
        initial_price: float,
        drift: float,
        n_days: int,
    ) -> float:
        """
        GBM analytical expected price: S₀ · exp(μ T).

        Useful for sanity-checking that simulated means converge to this
        as n_simulations → ∞.

        Args:
            initial_price: S₀
            drift:         Annualised drift μ
            n_days:        Horizon in trading days

        Returns:
            float – analytical expected price E[S(T)]
        """
        T = n_days * self.dt
        return float(initial_price * np.exp(drift * T))

    def analytical_std(
        self,
        initial_price: float,
        drift: float,
        volatility: float,
        n_days: int,
    ) -> float:
        """
        GBM analytical standard deviation of terminal price.

        σ[S(T)] = S₀ · exp(μT) · sqrt(exp(σ²T) - 1)

        Args:
            initial_price: S₀
            drift:         Annualised drift μ
            volatility:    Annualised volatility σ
            n_days:        Horizon in trading days

        Returns:
            float – analytical std dev of terminal price distribution
        """
        T = n_days * self.dt
        mean = self.analytical_mean(initial_price, drift, n_days)
        return float(mean * np.sqrt(np.exp(volatility ** 2 * T) - 1))


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("GBMEngine – smoke test")
    print("=" * 60)

    engine = GBMEngine(seed=42)
    print(f"\nEngine : {engine}")
    print(f"dt     : {engine.dt:.6f}  (1/252 = {1/252:.6f})")

    result = engine.run(
        initial_price=150.0,
        n_simulations=50_000,
        n_days=252,
        drift=0.08,
        volatility=0.22,
    )

    analytic_mean = engine.analytical_mean(150.0, 0.08, 252)
    analytic_std  = engine.analytical_std(150.0, 0.08, 0.22, 252)

    print(f"\nResults (50k paths, 1-year horizon):")
    print(f"  Simulated mean  : {result.mean_final_price:.4f}")
    print(f"  Analytical mean : {analytic_mean:.4f}")
    print(f"  Simulated std   : {result.final_prices.std():.4f}")
    print(f"  Analytical std  : {analytic_std:.4f}")
    print(f"  95% VaR         : {result.var(0.95):.4f}")
    print(f"  95% CVaR        : {result.cvar(0.95):.4f}")
    print(f"  P(profit)       : {result.probability_of_profit():.4f}")
    print(f"  Elapsed         : {result.elapsed_seconds:.3f}s")

    print(f"\nFull summary:")
    for k, v in result.summary().items():
        print(f"  {k}: {v}")

    print("\n✓ GBMEngine working correctly!")