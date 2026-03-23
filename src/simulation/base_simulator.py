"""
Base Simulator Module
Abstract base class that all stochastic simulation engines must inherit from.

Defines the common interface for path generation, parameter validation,
and result packaging so every engine is interchangeable inside the
Monte Carlo orchestrator.

Usage:
    from src.simulation.base_simulator import BaseSimulator, SimulationResult

    class MyEngine(BaseSimulator):
        def simulate_paths(self, ...): ...
        def get_required_params(self): ...
"""

import abc
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class SimulationResult:
    """
    Standardised container for Monte Carlo simulation output.

    Every engine returns one of these so downstream consumers
    (risk metrics, visualisation, backtester) always get the same shape.

    Attributes:
        paths:            (n_simulations, n_days+1) price paths
                          paths[:, 0] == initial_price for all sims
        final_prices:     (n_simulations,) terminal prices  paths[:, -1]
        initial_price:    Starting price used for all paths
        n_simulations:    Number of Monte Carlo paths
        n_days:           Forecast horizon in trading days
        engine:           Name of the simulation engine used
        params:           All parameters used for this run
        elapsed_seconds:  Wall-clock time for the simulation
        percentiles:      Dict mapping percentile → price path array
    """

    paths: np.ndarray
    final_prices: np.ndarray
    initial_price: float
    n_simulations: int
    n_days: int
    engine: str
    params: Dict[str, Any]
    elapsed_seconds: float = 0.0
    percentiles: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        """Compute commonly-needed derived fields after creation."""
        if len(self.percentiles) == 0:
            self.percentiles = self._compute_percentiles()

    def _compute_percentiles(
        self,
        levels: Tuple[int, ...] = (5, 10, 25, 50, 75, 90, 95),
    ) -> Dict[str, np.ndarray]:
        """Pre-compute percentile paths across all simulations."""
        return {
            f"p{p}": np.percentile(self.paths, p, axis=0)
            for p in levels
        }

    # ------------------------------------------------------------------
    # Convenience properties used by risk metrics & visualisation
    # ------------------------------------------------------------------

    @property
    def mean_path(self) -> np.ndarray:
        """Mean price path across all simulations."""
        return self.paths.mean(axis=0)

    @property
    def mean_final_price(self) -> float:
        """Expected (mean) terminal price."""
        return float(self.final_prices.mean())

    @property
    def median_final_price(self) -> float:
        """Median terminal price."""
        return float(np.median(self.final_prices))

    @property
    def returns(self) -> np.ndarray:
        """Simulated returns: (final - initial) / initial for each path."""
        return (self.final_prices - self.initial_price) / self.initial_price

    @property
    def log_returns(self) -> np.ndarray:
        """Log returns: log(final / initial) for each path."""
        return np.log(self.final_prices / self.initial_price)

    def var(self, confidence: float = 0.95) -> float:
        """
        Value at Risk at given confidence level (as a price loss).

        Args:
            confidence: e.g. 0.95 → 95% VaR

        Returns:
            float – maximum expected loss at that confidence (positive = loss)
        """
        quantile = np.percentile(self.final_prices, (1 - confidence) * 100)
        return float(self.initial_price - quantile)

    def cvar(self, confidence: float = 0.95) -> float:
        """
        Conditional Value at Risk (Expected Shortfall).

        Args:
            confidence: Confidence level

        Returns:
            float – expected loss beyond VaR threshold
        """
        threshold = np.percentile(self.final_prices, (1 - confidence) * 100)
        tail = self.final_prices[self.final_prices <= threshold]
        if len(tail) == 0:
            return self.var(confidence)
        return float(self.initial_price - tail.mean())

    def probability_of_profit(self) -> float:
        """Fraction of paths that end above initial_price."""
        return float((self.final_prices > self.initial_price).mean())

    def probability_above(self, price_target: float) -> float:
        """Fraction of paths ending above price_target."""
        return float((self.final_prices > price_target).mean())

    def summary(self) -> Dict[str, Any]:
        """Return a compact dict of key statistics."""
        return {
            "engine": self.engine,
            "n_simulations": self.n_simulations,
            "n_days": self.n_days,
            "initial_price": round(self.initial_price, 4),
            "mean_final": round(self.mean_final_price, 4),
            "median_final": round(self.median_final_price, 4),
            "p5_final": round(float(np.percentile(self.final_prices, 5)), 4),
            "p95_final": round(float(np.percentile(self.final_prices, 95)), 4),
            "var_95": round(self.var(0.95), 4),
            "cvar_95": round(self.cvar(0.95), 4),
            "prob_of_profit": round(self.probability_of_profit(), 4),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


class BaseSimulator(abc.ABC):
    """
    Abstract base class for all stochastic simulation engines.

    Every concrete engine must implement:
        - simulate_paths(...) -> np.ndarray   price paths (n_sim, n_days+1)
        - get_required_params() -> List[str]  names of params it needs

    Optionally override:
        - validate_params(params)             extra validation logic
    """

    def __init__(self, name: str, seed: Optional[int] = None):
        """
        Args:
            name: Human-readable engine name (e.g. 'GBM', 'JumpDiffusion')
            seed: Random seed for reproducibility (None = non-deterministic)
        """
        self.name = name
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        logger.info(f"{self.name} simulator initialised", seed=seed)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def simulate_paths(
        self,
        initial_price: float,
        n_simulations: int,
        n_days: int,
        **params,
    ) -> np.ndarray:
        """
        Generate Monte Carlo price paths.

        Args:
            initial_price: Starting price S₀
            n_simulations: Number of independent paths
            n_days:        Number of trading days to simulate
            **params:      Engine-specific parameters (drift, volatility, …)

        Returns:
            np.ndarray of shape (n_simulations, n_days + 1)
            where column 0 is initial_price for every row.
        """

    @abc.abstractmethod
    def get_required_params(self) -> List[str]:
        """
        Return the list of parameter names this engine expects.

        Example:
            return ['drift', 'volatility']
        """

    # ------------------------------------------------------------------
    # Shared public method — called by MonteCarloEngine
    # ------------------------------------------------------------------

    def run(
        self,
        initial_price: float,
        n_simulations: int,
        n_days: int,
        percentile_levels: Tuple[int, ...] = (5, 10, 25, 50, 75, 90, 95),
        **params,
    ) -> SimulationResult:
        """
        Validate parameters, run simulate_paths(), and wrap the result.

        Args:
            initial_price:     Starting price S₀
            n_simulations:     Number of paths
            n_days:            Forecast horizon
            percentile_levels: Pre-compute these percentile paths
            **params:          Engine-specific parameters

        Returns:
            SimulationResult with paths, final prices, and summary stats

        Example:
            result = engine.run(
                initial_price=150.0,
                n_simulations=10000,
                n_days=90,
                drift=0.08,
                volatility=0.22,
            )
        """
        self.validate_params(params)
        self._validate_inputs(initial_price, n_simulations, n_days)

        logger.info(
            f"{self.name} simulation starting",
            initial_price=initial_price,
            n_simulations=n_simulations,
            n_days=n_days,
        )

        t0 = time.time()
        paths = self.simulate_paths(
            initial_price=initial_price,
            n_simulations=n_simulations,
            n_days=n_days,
            **params,
        )
        elapsed = time.time() - t0

        # Enforce shape contract
        expected = (n_simulations, n_days + 1)
        if paths.shape != expected:
            raise ValueError(
                f"{self.name}.simulate_paths returned shape {paths.shape}, "
                f"expected {expected}"
            )

        result = SimulationResult(
            paths=paths,
            final_prices=paths[:, -1],
            initial_price=initial_price,
            n_simulations=n_simulations,
            n_days=n_days,
            engine=self.name,
            params=params,
            elapsed_seconds=elapsed,
            percentiles={
                f"p{p}": np.percentile(paths, p, axis=0)
                for p in percentile_levels
            },
        )

        logger.success(
            f"{self.name} simulation complete",
            elapsed=f"{elapsed:.2f}s",
            mean_final=f"{result.mean_final_price:.4f}",
            var_95=f"{result.var(0.95):.4f}",
        )
        return result

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def validate_params(self, params: Dict[str, Any]) -> None:
        """
        Check all required parameters are present.
        Override in subclasses for deeper validation.

        Raises:
            ValueError if any required param is missing
        """
        required = self.get_required_params()
        missing = [p for p in required if p not in params]
        if missing:
            raise ValueError(
                f"{self.name} missing required params: {missing}. "
                f"Required: {required}"
            )

    @staticmethod
    def _validate_inputs(
        initial_price: float,
        n_simulations: int,
        n_days: int,
    ) -> None:
        """Basic sanity checks on run() inputs."""
        if initial_price <= 0:
            raise ValueError(f"initial_price must be > 0, got {initial_price}")
        if n_simulations < 1:
            raise ValueError(f"n_simulations must be >= 1, got {n_simulations}")
        if n_days < 1:
            raise ValueError(f"n_days must be >= 1, got {n_days}")

    # ------------------------------------------------------------------
    # RNG helpers available to all subclasses
    # ------------------------------------------------------------------

    def _standard_normals(self, shape: Tuple[int, ...]) -> np.ndarray:
        """Draw standard normal samples using this engine's RNG."""
        return self._rng.standard_normal(shape)

    def _reset_rng(self) -> None:
        """Reset RNG to the original seed (for reproducibility)."""
        self._rng = np.random.default_rng(self.seed)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} engine='{self.name}' seed={self.seed}>"