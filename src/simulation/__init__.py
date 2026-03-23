"""
Simulation Package
Stochastic simulation engines for Monte Carlo stock price forecasting.

Engines
-------
GBMEngine            – Geometric Brownian Motion (exact log-normal)
JumpDiffusionEngine  – Merton jump diffusion (GBM + compound Poisson jumps)
HestonEngine         – Heston stochastic volatility (mean-reverting variance)

Orchestration
-------------
MonteCarloEngine     – Master orchestrator; routes to engines, integrates
                       ModelEnsemble for ML-enhanced parameters, supports
                       multi-engine comparison and sensitivity analysis.

Supporting types
----------------
BaseSimulator        – Abstract base all engines inherit from
SimulationResult     – Standardised output container with built-in
                       VaR, CVaR, percentile paths, and summary stats

Typical usage:

    from src.simulation import MonteCarloEngine

    mc = MonteCarloEngine(seed=42)
    result = mc.simulate_from_data(
        data=clean_df,
        model_type='gbm',      # 'gbm' | 'jump' | 'heston' | 'ensemble'
        n_simulations=10000,
        n_days=90,
    )
    print(result.summary())

With ML ensemble:

    from src.models import ModelEnsemble

    ensemble = ModelEnsemble()
    ensemble.train(clean_df)

    mc = MonteCarloEngine(seed=42)
    mc.attach_ensemble(ensemble)

    result = mc.simulate_from_data(clean_df, model_type='gbm', use_ensemble=True)
"""

from src.simulation.base_simulator import BaseSimulator, SimulationResult
from src.simulation.gbm_engine import GBMEngine
from src.simulation.jump_diffusion import JumpDiffusionEngine
from src.simulation.stochastic_vol import HestonEngine
from src.simulation.monte_carlo_engine import MonteCarloEngine, MODEL_TYPES

__all__ = [
    # Base
    "BaseSimulator",
    "SimulationResult",
    # Engines
    "GBMEngine",
    "JumpDiffusionEngine",
    "HestonEngine",
    # Orchestrator
    "MonteCarloEngine",
    "MODEL_TYPES",
]