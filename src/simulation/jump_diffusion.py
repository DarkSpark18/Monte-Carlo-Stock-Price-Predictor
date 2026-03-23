"""
Jump Diffusion Engine
Merton (1976) Jump Diffusion model.

Extends GBM with a compound Poisson jump process to capture sudden
large price moves (earnings surprises, macro shocks, flash crashes):

    dS = (μ - λk̄) S dt  +  σ S dW  +  S dJ

where:
    λ    = jump arrival rate (jumps per year)
    J    = Poisson-driven jump: ln(1+J) ~ N(μⱼ, σⱼ²)
    k̄   = E[J] = exp(μⱼ + σⱼ²/2) - 1   (mean percentage jump)

Discretised log-return per step:

    ln(S(t+dt)/S(t)) = (μ - σ²/2 - λk̄) dt  +  σ √dt ε
                       + Σᵢ₌₁ᴺ⁽ᵈᵗ⁾ Yᵢ

where N(dt) ~ Poisson(λ dt) and Yᵢ ~ N(μⱼ, σⱼ²).

Usage:
    from src.simulation.jump_diffusion import JumpDiffusionEngine

    engine = JumpDiffusionEngine(seed=42)
    result = engine.run(
        initial_price=150.0,
        n_simulations=10000,
        n_days=90,
        drift=0.08,
        volatility=0.22,
        jump_intensity=0.02,
        jump_mean=-0.05,
        jump_std=0.08,
    )
"""

from typing import Any, Dict, List, Optional

import numpy as np

from src.simulation.base_simulator import BaseSimulator, SimulationResult
from src.utils import get_logger, get_config

logger = get_logger(__name__)


class JumpDiffusionEngine(BaseSimulator):
    """
    Merton Jump Diffusion engine.

    Parameters accepted by simulate_paths / run():
        drift          (μ)  – annualised drift
        volatility     (σ)  – annualised diffusion volatility
        jump_intensity (λ)  – expected jumps per year  (e.g. 0.02)
        jump_mean      (μⱼ) – mean log-jump size        (e.g. -0.05)
        jump_std       (σⱼ) – std dev of log-jump size  (e.g. 0.08)

    Attributes:
        dt:              Time step (1/252)
        default_*:       Config-driven defaults from JumpDiffusionConfig
    """

    def __init__(self, seed: Optional[int] = None):
        super().__init__(name="JumpDiffusion", seed=seed)

        cfg_gbm  = get_config().simulation.gbm
        cfg_jump = get_config().simulation.jump_diffusion

        self.dt: float = cfg_gbm.dt
        self.trading_days: int = cfg_gbm.trading_days_per_year

        # Config defaults (can be overridden at run() time)
        self.default_jump_intensity: float = cfg_jump.jump_probability
        self.default_jump_mean: float      = cfg_jump.jump_mean
        self.default_jump_std: float       = cfg_jump.jump_std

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
        jump_intensity: Optional[float] = None,
        jump_mean: Optional[float] = None,
        jump_std: Optional[float] = None,
        **kwargs,
    ) -> np.ndarray:
        """
        Generate jump-diffusion price paths.

        Args:
            initial_price:  S₀
            n_simulations:  Number of independent paths
            n_days:         Forecast horizon in trading days
            drift:          Annualised drift μ
            volatility:     Annualised diffusion volatility σ
            jump_intensity: λ – expected jumps per year (default from config)
            jump_mean:      μⱼ – mean log-jump  (default from config)
            jump_std:       σⱼ – std dev of log-jump (default from config)

        Returns:
            np.ndarray of shape (n_simulations, n_days + 1)

        Example:
            paths = engine.simulate_paths(
                150.0, 10000, 90,
                drift=0.08, volatility=0.22,
                jump_intensity=0.05, jump_mean=-0.06, jump_std=0.09
            )
        """
        # Use config defaults for any unspecified jump params
        lam  = jump_intensity if jump_intensity is not None else self.default_jump_intensity
        mu_j = jump_mean      if jump_mean      is not None else self.default_jump_mean
        sig_j= jump_std       if jump_std       is not None else self.default_jump_std

        dt = self.dt

        # Mean percentage jump: k̄ = exp(μⱼ + σⱼ²/2) - 1
        k_bar = np.exp(mu_j + 0.5 * sig_j ** 2) - 1.0

        # Drift-corrected for jump compensation
        adj_drift = (drift - 0.5 * volatility ** 2 - lam * k_bar) * dt

        # ── Diffusion component ─────────────────────────────────────────
        Z = self._standard_normals((n_simulations, n_days))
        diffusion = adj_drift + volatility * np.sqrt(dt) * Z   # (n_sim, n_days)

        # ── Jump component ──────────────────────────────────────────────
        # Number of jumps per step: N ~ Poisson(λ dt)
        # Vectorised: draw Poisson counts for every (path, step)
        lam_dt = lam * dt
        jump_counts = self._rng.poisson(lam_dt, size=(n_simulations, n_days))

        # Aggregate log-jump for each step:
        # For steps with 0 jumps → contribution = 0
        # For steps with k jumps → sum of k N(μⱼ, σⱼ²) draws
        # We vectorise by drawing the maximum possible jumps then masking.
        max_jumps = int(jump_counts.max()) if jump_counts.max() > 0 else 0
        jump_component = np.zeros((n_simulations, n_days))

        if max_jumps > 0:
            # Draw log-jump magnitudes: (n_sim, n_days, max_jumps)
            Y = self._rng.normal(
                loc=mu_j,
                scale=sig_j,
                size=(n_simulations, n_days, max_jumps),
            )
            # Mask out jumps that exceed the Poisson count for that step
            mask = np.arange(max_jumps)[None, None, :] < jump_counts[:, :, None]
            jump_component = (Y * mask).sum(axis=2)   # (n_sim, n_days)

        # ── Combine and exponentiate ────────────────────────────────────
        log_increments = diffusion + jump_component
        log_paths = np.hstack([
            np.zeros((n_simulations, 1)),
            np.cumsum(log_increments, axis=1),
        ])
        paths = initial_price * np.exp(log_paths)

        logger.info(
            "JumpDiffusion paths generated",
            shape=paths.shape,
            lambda_dt=f"{lam_dt:.6f}",
            mean_jumps_per_path=f"{jump_counts.sum(axis=1).mean():.2f}",
        )
        return paths

    def get_required_params(self) -> List[str]:
        return ["drift", "volatility"]   # jump params have config defaults

    def validate_params(self, params: Dict[str, Any]) -> None:
        """Extended validation for jump parameters."""
        super().validate_params(params)

        if "jump_std" in params and params["jump_std"] <= 0:
            raise ValueError(f"jump_std must be > 0, got {params['jump_std']}")

        if "jump_intensity" in params and params["jump_intensity"] < 0:
            raise ValueError(
                f"jump_intensity must be >= 0, got {params['jump_intensity']}"
            )

    # ------------------------------------------------------------------
    # Analytical comparison utility
    # ------------------------------------------------------------------

    def jump_contribution_to_variance(
        self,
        jump_intensity: float,
        jump_mean: float,
        jump_std: float,
    ) -> float:
        """
        Compute the annualised variance added by the jump process.

        Var[jump] = λ (σⱼ² + μⱼ²)

        Useful for comparing total model variance to the GBM baseline.

        Args:
            jump_intensity: λ
            jump_mean:      μⱼ
            jump_std:       σⱼ

        Returns:
            float – annualised jump variance contribution
        """
        return float(jump_intensity * (jump_std ** 2 + jump_mean ** 2))

    def effective_total_volatility(
        self,
        diffusion_vol: float,
        jump_intensity: float,
        jump_mean: float,
        jump_std: float,
    ) -> float:
        """
        Approximate total annualised volatility including jumps.

        σ_total ≈ sqrt(σ² + λ(σⱼ² + μⱼ²))

        Args:
            diffusion_vol:  σ – base diffusion volatility
            jump_intensity: λ
            jump_mean:      μⱼ
            jump_std:       σⱼ

        Returns:
            float – effective total volatility
        """
        jump_var = self.jump_contribution_to_variance(
            jump_intensity, jump_mean, jump_std
        )
        return float(np.sqrt(diffusion_vol ** 2 + jump_var))


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.simulation.gbm_engine import GBMEngine

    print("=" * 60)
    print("JumpDiffusionEngine – smoke test")
    print("=" * 60)

    engine = JumpDiffusionEngine(seed=42)
    print(f"\nEngine : {engine}")

    result = engine.run(
        initial_price=150.0,
        n_simulations=50_000,
        n_days=252,
        drift=0.08,
        volatility=0.22,
        jump_intensity=0.05,
        jump_mean=-0.05,
        jump_std=0.08,
    )

    # Compare with GBM baseline
    gbm = GBMEngine(seed=42)
    gbm_result = gbm.run(
        initial_price=150.0,
        n_simulations=50_000,
        n_days=252,
        drift=0.08,
        volatility=0.22,
    )

    eff_vol = engine.effective_total_volatility(0.22, 0.05, -0.05, 0.08)

    print(f"\nJump Diffusion vs GBM (50k paths, 1-year):")
    print(f"  JD   mean final : {result.mean_final_price:.4f}")
    print(f"  GBM  mean final : {gbm_result.mean_final_price:.4f}")
    print(f"  JD   std        : {result.final_prices.std():.4f}")
    print(f"  GBM  std        : {gbm_result.final_prices.std():.4f}")
    print(f"  JD   95% VaR    : {result.var(0.95):.4f}")
    print(f"  GBM  95% VaR    : {gbm_result.var(0.95):.4f}")
    print(f"  JD   skewness   : {float(((result.final_prices - result.mean_final_price)**3).mean() / result.final_prices.std()**3):.4f}")
    print(f"  Effective vol   : {eff_vol:.4f} (diffusion=0.22)")
    print(f"  JD elapsed      : {result.elapsed_seconds:.3f}s")

    print("\n✓ JumpDiffusionEngine working correctly!")