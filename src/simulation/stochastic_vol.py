"""
Heston Stochastic Volatility Engine
Heston (1993) model with mean-reverting variance process.

Unlike GBM and Jump Diffusion which use *constant* volatility,
Heston lets volatility evolve as a separate correlated stochastic
process — matching the observed volatility clustering and smile in
real markets.

Model:
    dS =  μ S dt  +  √V  S  dW₁
    dV =  κ(θ - V) dt  +  ξ √V  dW₂
    Corr(dW₁, dW₂) = ρ

Parameters:
    μ (drift)         – annualised expected return
    v0                – initial variance (σ₀² = v0)
    theta (θ)         – long-run mean variance
    kappa (κ)         – mean-reversion speed
    xi    (ξ)         – volatility of volatility (vol-of-vol)
    rho   (ρ)         – correlation between price and variance shocks

Discretisation:
    Full-truncation Euler (Broadie & Kaya) to handle near-zero variance:
        V(t+dt) = max(V(t) + κ(θ - V(t))dt + ξ√max(V(t),0) Z₂ √dt, 0)
        S(t+dt) = S(t) exp((μ - V(t)/2)dt + √max(V(t),0) Z₁ √dt)
    where [Z₁, Z₂] are correlated normals with correlation ρ.

Usage:
    from src.simulation.stochastic_vol import HestonEngine

    engine = HestonEngine(seed=42)
    result = engine.run(
        initial_price=150.0,
        n_simulations=10000,
        n_days=90,
        drift=0.08,
        v0=0.04,        # initial variance = 20% vol → 0.04
        theta=0.04,     # long-run variance
        kappa=2.0,      # mean reversion speed
        xi=0.3,         # vol of vol
        rho=-0.7,       # typical negative price-vol correlation
    )
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.simulation.base_simulator import BaseSimulator, SimulationResult
from src.utils import get_logger, get_config

logger = get_logger(__name__)


class HestonEngine(BaseSimulator):
    """
    Heston stochastic volatility engine using full-truncation Euler scheme.

    Parameters accepted by simulate_paths / run():
        drift  (μ)     – annualised drift
        v0             – initial variance  (e.g. 0.04 → 20% initial vol)
        theta  (θ)     – long-run mean variance
        kappa  (κ)     – mean-reversion speed (higher = faster reversion)
        xi     (ξ)     – volatility of volatility
        rho    (ρ)     – price-variance correlation (typically negative)

    Feller condition for variance to remain positive:
        2κθ > ξ²

    Attributes:
        dt:            Time step (1/252)
        trading_days:  252
    """

    def __init__(self, seed: Optional[int] = None):
        super().__init__(name="Heston", seed=seed)

        cfg = get_config().simulation.gbm
        self.dt: float = cfg.dt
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
        v0: float,
        theta: float,
        kappa: float,
        xi: float,
        rho: float,
        **kwargs,
    ) -> np.ndarray:
        """
        Generate Heston model price paths via full-truncation Euler.

        Args:
            initial_price: S₀
            n_simulations: Number of independent paths
            n_days:        Forecast horizon in trading days
            drift:         Annualised drift μ
            v0:            Initial variance V₀
            theta:         Long-run mean variance θ
            kappa:         Mean-reversion speed κ
            xi:            Vol-of-vol ξ
            rho:           Price-variance correlation ρ ∈ (-1, 1)

        Returns:
            np.ndarray of shape (n_simulations, n_days + 1)

        Example:
            paths = engine.simulate_paths(
                150.0, 10000, 90,
                drift=0.08, v0=0.04, theta=0.04,
                kappa=2.0, xi=0.3, rho=-0.7
            )
        """
        dt    = self.dt
        sqrt_dt = np.sqrt(dt)

        # Pre-allocate price and variance arrays
        S = np.full(n_simulations, initial_price, dtype=np.float64)
        V = np.full(n_simulations, v0,            dtype=np.float64)

        paths = np.empty((n_simulations, n_days + 1), dtype=np.float64)
        paths[:, 0] = initial_price

        # Cholesky decomposition for correlated normals
        # [Z₁, Z₂] where Corr(Z₁,Z₂) = ρ
        # Z₁ = W₁,  Z₂ = ρ W₁ + √(1-ρ²) W₂
        rho_perp = np.sqrt(max(1.0 - rho ** 2, 0.0))

        feller_ok = 2 * kappa * theta > xi ** 2
        if not feller_ok:
            logger.warning(
                "Feller condition NOT satisfied (2κθ > ξ² violated). "
                "Variance may touch zero frequently.",
                kappa=kappa, theta=theta, xi=xi,
                feller_lhs=2 * kappa * theta,
                feller_rhs=xi ** 2,
            )

        # Simulate day by day
        for t in range(n_days):
            W1 = self._standard_normals(n_simulations)
            W2 = self._standard_normals(n_simulations)

            # Correlated shocks
            Z1 = W1
            Z2 = rho * W1 + rho_perp * W2

            # Clamp variance to zero before using in sqrt  (full truncation)
            V_pos = np.maximum(V, 0.0)
            sqrt_V = np.sqrt(V_pos)

            # Variance update (CIR-like)
            V = (
                V
                + kappa * (theta - V_pos) * dt
                + xi * sqrt_V * sqrt_dt * Z2
            )
            # Full truncation: clip negative variance
            V = np.maximum(V, 0.0)

            # Price update (log-Euler for numerical stability)
            log_S = np.log(S) + (drift - 0.5 * V_pos) * dt + sqrt_V * sqrt_dt * Z1
            S = np.exp(log_S)

            paths[:, t + 1] = S

        logger.info(
            "Heston paths generated",
            shape=paths.shape,
            mean_var_final=f"{V.mean():.6f}",
            implied_final_vol=f"{np.sqrt(V.mean()):.4f}",
        )
        return paths

    def get_required_params(self) -> List[str]:
        return ["drift", "v0", "theta", "kappa", "xi", "rho"]

    def validate_params(self, params: Dict[str, Any]) -> None:
        """Validate Heston-specific parameter constraints."""
        super().validate_params(params)

        checks = {
            "v0":    ("v0 must be > 0",    lambda v: v > 0),
            "theta": ("theta must be > 0", lambda v: v > 0),
            "kappa": ("kappa must be > 0", lambda v: v > 0),
            "xi":    ("xi must be > 0",    lambda v: v > 0),
            "rho":   ("rho must be in (-1, 1)", lambda v: -1.0 < v < 1.0),
        }
        for key, (msg, check) in checks.items():
            if key in params and not check(params[key]):
                raise ValueError(f"{msg}, got {params[key]}")

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def feller_condition(
        self, kappa: float, theta: float, xi: float
    ) -> Tuple[bool, float, float]:
        """
        Check the Feller condition: 2κθ > ξ².

        When satisfied, the variance process V(t) is strictly positive
        almost surely, avoiding degenerate zero-variance states.

        Args:
            kappa: Mean-reversion speed
            theta: Long-run mean variance
            xi:    Vol-of-vol

        Returns:
            (is_satisfied, lhs=2κθ, rhs=ξ²)

        Example:
            ok, lhs, rhs = engine.feller_condition(2.0, 0.04, 0.3)
            # ok=True, lhs=0.16, rhs=0.09
        """
        lhs = 2 * kappa * theta
        rhs = xi ** 2
        return lhs > rhs, lhs, rhs

    def long_run_volatility(self, theta: float) -> float:
        """
        Convert long-run variance θ to annualised long-run volatility.

        Args:
            theta: Long-run mean variance θ

        Returns:
            float – √θ  (annualised long-run vol)

        Example:
            sigma_lr = engine.long_run_volatility(0.04)  # → 0.20
        """
        return float(np.sqrt(theta))

    @staticmethod
    def vol_to_variance(annualised_vol: float) -> float:
        """
        Convert annualised volatility to variance (for v0 / theta).

        Args:
            annualised_vol: e.g. 0.22 for 22%

        Returns:
            float – variance  (0.22² = 0.0484)
        """
        return annualised_vol ** 2

    def calibrate_from_history(
        self,
        historical_vols: np.ndarray,
        dt: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Rough moment-matching calibration of κ, θ, ξ from a
        historical volatility time series.

        This is a quick heuristic — not a full MLE/options calibration.
        Use as a starting point for the default parameter set.

        Args:
            historical_vols: Array of annualised volatility estimates
            dt:              Time step (default self.dt)

        Returns:
            Dict with suggested v0, theta, kappa, xi
        """
        dt = dt or self.dt
        variances = historical_vols ** 2

        theta_est = float(variances.mean())
        xi_est    = float(variances.std() / np.sqrt(dt))

        # Autocorrelation-based kappa estimate
        if len(variances) > 1:
            rho_1 = float(np.corrcoef(variances[:-1], variances[1:])[0, 1])
            rho_1 = max(min(rho_1, 0.9999), -0.9999)
            kappa_est = -np.log(max(rho_1, 1e-8)) / dt
        else:
            kappa_est = 2.0

        return {
            "v0":    float(variances[-1]),   # latest variance as v0
            "theta": theta_est,
            "kappa": float(kappa_est),
            "xi":    xi_est,
        }


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.simulation.gbm_engine import GBMEngine

    print("=" * 60)
    print("HestonEngine – smoke test")
    print("=" * 60)

    engine = HestonEngine(seed=42)
    print(f"\nEngine : {engine}")

    # Feller condition check
    ok, lhs, rhs = engine.feller_condition(kappa=2.0, theta=0.04, xi=0.3)
    print(f"\nFeller condition: 2κθ={lhs:.3f} > ξ²={rhs:.3f} → {ok}")

    result = engine.run(
        initial_price=150.0,
        n_simulations=20_000,
        n_days=252,
        drift=0.08,
        v0=0.04,
        theta=0.04,
        kappa=2.0,
        xi=0.3,
        rho=-0.7,
    )

    # GBM baseline at equivalent vol
    gbm = GBMEngine(seed=42)
    gbm_result = gbm.run(
        initial_price=150.0,
        n_simulations=20_000,
        n_days=252,
        drift=0.08,
        volatility=0.20,     # sqrt(theta) = sqrt(0.04) = 0.20
    )

    print(f"\nHeston vs GBM (20k paths, 1-year):")
    print(f"  Heston mean final : {result.mean_final_price:.4f}")
    print(f"  GBM    mean final : {gbm_result.mean_final_price:.4f}")
    print(f"  Heston std        : {result.final_prices.std():.4f}")
    print(f"  GBM    std        : {gbm_result.final_prices.std():.4f}")
    print(f"  Heston 95% VaR    : {result.var(0.95):.4f}")
    print(f"  GBM    95% VaR    : {gbm_result.var(0.95):.4f}")
    print(f"  Heston P(profit)  : {result.probability_of_profit():.4f}")
    print(f"  Heston elapsed    : {result.elapsed_seconds:.3f}s")

    # Calibration utility
    hist_vols = np.random.normal(0.20, 0.05, 252)
    hist_vols = np.abs(hist_vols)
    calib = engine.calibrate_from_history(hist_vols)
    print(f"\nCalibrated params from history:")
    for k, v in calib.items():
        print(f"  {k}: {v:.6f}")

    print("\n✓ HestonEngine working correctly!")