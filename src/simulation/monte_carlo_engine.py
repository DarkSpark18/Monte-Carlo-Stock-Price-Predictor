"""
Monte Carlo Engine
Master orchestrator that ties every simulation engine together with
the ML model ensemble to produce the final price path forecasts.

This is the single entry point for the Streamlit app and scripts.
It selects the engine, fetches ML-enhanced parameters from the ensemble,
applies regime switching, and returns a SimulationResult.

Usage:
    from src.simulation.monte_carlo_engine import MonteCarloEngine

    engine = MonteCarloEngine()

    # Quick run with auto-detected parameters from data
    result = engine.simulate_from_data(
        data=processed_df,
        model_type='gbm',           # 'gbm' | 'jump' | 'heston' | 'ensemble'
        n_simulations=10000,
        n_days=90,
    )

    # Or manual parameter override
    result = engine.simulate(
        initial_price=150.0,
        n_simulations=10000,
        n_days=90,
        drift=0.08,
        volatility=0.22,
        model_type='jump',
    )
"""

import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.simulation.base_simulator import SimulationResult
from src.simulation.gbm_engine import GBMEngine
from src.simulation.jump_diffusion import JumpDiffusionEngine
from src.simulation.stochastic_vol import HestonEngine
from src.utils import get_logger, get_config, timer

logger = get_logger(__name__)

# Supported model type strings
MODEL_TYPES = ("gbm", "jump", "heston", "ensemble")


class MonteCarloEngine:
    """
    Master Monte Carlo orchestrator.

    Responsibilities:
    1. Accept a model_type string and route to the right engine
    2. Auto-derive parameters from historical data when none are supplied
    3. Optionally integrate ModelEnsemble for ML-enhanced σ and μ
    4. Apply regime-switching multipliers
    5. Support parallel multi-engine comparison runs

    Attributes:
        gbm:       GBMEngine instance
        jump:      JumpDiffusionEngine instance
        heston:    HestonEngine instance
        ensemble:  Optional ModelEnsemble (set via attach_ensemble)
        cfg:       SimulationConfig from global config
        seed:      Random seed forwarded to all engines
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Args:
            seed: Master random seed – forwarded to all engines for
                  fully reproducible runs.

        Example:
            engine = MonteCarloEngine(seed=42)
        """
        self.seed = seed
        self.cfg  = get_config().simulation
        self.ensemble = None    # attach via attach_ensemble()

        # Instantiate all engines once
        self.gbm    = GBMEngine(seed=seed)
        self.jump   = JumpDiffusionEngine(seed=seed)
        self.heston = HestonEngine(seed=seed)

        self._engines: Dict[str, Any] = {
            "gbm":    self.gbm,
            "jump":   self.jump,
            "heston": self.heston,
        }

        logger.info("MonteCarloEngine initialised", seed=seed)

    # ------------------------------------------------------------------
    # Ensemble integration
    # ------------------------------------------------------------------

    def attach_ensemble(self, ensemble) -> None:
        """
        Attach a trained ModelEnsemble so simulate_from_data() can use
        ML-derived volatility and drift.

        Args:
            ensemble: Trained ModelEnsemble instance

        Example:
            mc = MonteCarloEngine()
            mc.attach_ensemble(trained_ensemble)
        """
        self.ensemble = ensemble
        logger.info("ModelEnsemble attached to MonteCarloEngine")

    # ------------------------------------------------------------------
    # Primary simulation entry points
    # ------------------------------------------------------------------

    def simulate_from_data(
        self,
        data: pd.DataFrame,
        model_type: str = "gbm",
        n_simulations: Optional[int] = None,
        n_days: Optional[int] = None,
        use_ensemble: bool = True,
        **param_overrides,
    ) -> SimulationResult:
        """
        Full pipeline: derive parameters from data, then simulate.

        Steps:
        1. Extract initial price from the last row of `data`
        2. If ensemble is attached & use_ensemble=True, get ML params
        3. Otherwise fall back to historical statistics
        4. Apply regime multipliers
        5. Route to the correct engine and return SimulationResult

        Args:
            data:            Processed DataFrame (output of DataProcessor)
            model_type:      'gbm' | 'jump' | 'heston' | 'ensemble'
            n_simulations:   Override config default (default 10 000)
            n_days:          Forecast horizon in trading days (default 90)
            use_ensemble:    Use ML ensemble params if available
            **param_overrides: Override any auto-derived parameter

        Returns:
            SimulationResult

        Example:
            result = mc.simulate_from_data(
                data=clean_df,
                model_type='jump',
                n_days=60,
            )
        """
        n_sim  = n_simulations or self.cfg.monte_carlo.default_simulations
        n_days = n_days        or self.cfg.monte_carlo.default_days

        initial_price = float(data["Close"].iloc[-1])

        # Derive simulation parameters
        params = self._derive_params(
            data=data,
            model_type=model_type,
            use_ensemble=use_ensemble,
        )

        # Apply any manual overrides
        params.update(param_overrides)

        logger.info(
            "simulate_from_data",
            model_type=model_type,
            initial_price=initial_price,
            n_simulations=n_sim,
            n_days=n_days,
            derived_drift=f"{params.get('drift', 'n/a')}",
            derived_vol=f"{params.get('volatility', 'n/a')}",
        )

        return self.simulate(
            initial_price=initial_price,
            n_simulations=n_sim,
            n_days=n_days,
            model_type=model_type,
            **params,
        )

    def simulate(
        self,
        initial_price: float,
        n_simulations: int,
        n_days: int,
        model_type: str = "gbm",
        drift: float = 0.08,
        volatility: float = 0.20,
        **engine_params,
    ) -> SimulationResult:
        """
        Run a simulation with fully explicit parameters.

        Args:
            initial_price: S₀
            n_simulations: Number of Monte Carlo paths
            n_days:        Forecast horizon in trading days
            model_type:    'gbm' | 'jump' | 'heston'
            drift:         Annualised drift μ
            volatility:    Annualised volatility σ  (used by GBM/Jump)
            **engine_params: Additional engine-specific params
                             (jump_intensity, jump_mean, jump_std,
                              v0, theta, kappa, xi, rho)

        Returns:
            SimulationResult

        Example:
            result = mc.simulate(
                initial_price=150.0,
                n_simulations=10000,
                n_days=90,
                model_type='gbm',
                drift=0.08,
                volatility=0.22,
            )
        """
        self._validate_model_type(model_type)
        self._validate_n_simulations(n_simulations)

        # For 'ensemble' model type: pick engine based on regime
        if model_type == "ensemble":
            model_type = self._pick_engine_for_regime(
                engine_params.get("regime", "sideways")
            )

        engine = self._engines[model_type]

        # Build complete params dict for this engine
        all_params = {"drift": drift, "volatility": volatility, **engine_params}

        # For Heston: derive v0 from volatility if not supplied
        if model_type == "heston" and "v0" not in all_params:
            all_params["v0"] = volatility ** 2
            all_params.setdefault("theta", volatility ** 2)
            all_params.setdefault("kappa", 2.0)
            all_params.setdefault("xi",    0.3)
            all_params.setdefault("rho",   -0.7)

        return engine.run(
            initial_price=initial_price,
            n_simulations=n_simulations,
            n_days=n_days,
            **all_params,
        )

    # ------------------------------------------------------------------
    # Multi-engine comparison
    # ------------------------------------------------------------------

    def compare_engines(
        self,
        data: pd.DataFrame,
        n_simulations: Optional[int] = None,
        n_days: Optional[int] = None,
        engines: Optional[List[str]] = None,
    ) -> Dict[str, SimulationResult]:
        """
        Run all (or selected) engines with the same parameters and
        return results for side-by-side comparison.

        Args:
            data:          Processed DataFrame
            n_simulations: Override default
            n_days:        Override default
            engines:       Subset of engines to run (default: all three)

        Returns:
            Dict mapping engine name → SimulationResult

        Example:
            results = mc.compare_engines(clean_df, n_days=90)
            for name, res in results.items():
                print(name, res.summary())
        """
        engines = engines or ["gbm", "jump", "heston"]
        results: Dict[str, SimulationResult] = {}

        for engine_name in engines:
            try:
                with timer(f"compare_engines: {engine_name}"):
                    results[engine_name] = self.simulate_from_data(
                        data=data,
                        model_type=engine_name,
                        n_simulations=n_simulations,
                        n_days=n_days,
                    )
                logger.info(f"Engine {engine_name} complete")
            except Exception as e:
                logger.warning(f"Engine {engine_name} failed: {e}")

        return results

    def run_sensitivity_analysis(
        self,
        initial_price: float,
        base_drift: float,
        base_volatility: float,
        n_simulations: int = 5000,
        n_days: int = 90,
        vol_range: tuple = (0.10, 0.50),
        n_steps: int = 5,
    ) -> Dict[str, SimulationResult]:
        """
        Run GBM across a range of volatilities to show sensitivity.

        Args:
            initial_price:   S₀
            base_drift:      Fixed drift μ
            base_volatility: Centre point (not used as input, just for reference)
            n_simulations:   Paths per run
            n_days:          Horizon
            vol_range:       (min_vol, max_vol) tuple
            n_steps:         Number of volatility steps

        Returns:
            Dict mapping f"vol_{v:.2f}" → SimulationResult

        Example:
            sensitivity = mc.run_sensitivity_analysis(150.0, 0.08, 0.22)
        """
        vols = np.linspace(vol_range[0], vol_range[1], n_steps)
        results: Dict[str, SimulationResult] = {}

        for vol in vols:
            key = f"vol_{vol:.2f}"
            results[key] = self.simulate(
                initial_price=initial_price,
                n_simulations=n_simulations,
                n_days=n_days,
                model_type="gbm",
                drift=base_drift,
                volatility=float(vol),
            )

        logger.info(
            "Sensitivity analysis complete",
            n_scenarios=len(results),
        )
        return results

    # ------------------------------------------------------------------
    # Parameter derivation
    # ------------------------------------------------------------------

    def _derive_params(
        self,
        data: pd.DataFrame,
        model_type: str,
        use_ensemble: bool,
    ) -> Dict[str, Any]:
        """
        Derive simulation parameters from historical data.

        Priority:
        1. ML ensemble (if attached and use_ensemble=True)
        2. Historical statistics fallback

        For Heston, also derives v0, theta, kappa, xi from vol history.
        """
        params: Dict[str, Any] = {}

        # ── ML ensemble path ────────────────────────────────────────────
        if use_ensemble and self.ensemble is not None and self.ensemble.is_trained:
            try:
                sim_params = self.ensemble.get_simulation_params(data)
                params["drift"]      = sim_params.drift
                params["volatility"] = sim_params.volatility
                params["regime"]     = sim_params.regime

                logger.info(
                    "Using ensemble params",
                    drift=f"{params['drift']:.4f}",
                    volatility=f"{params['volatility']:.4f}",
                    regime=params["regime"],
                )
                # Heston extension — calibrate from vol history
                if model_type == "heston":
                    params.update(
                        self._derive_heston_params(data, params["volatility"])
                    )
                return params
            except Exception as e:
                logger.warning(f"Ensemble param derivation failed: {e}. Using historical.")

        # ── Historical fallback ─────────────────────────────────────────
        log_ret = np.log(data["Close"] / data["Close"].shift(1)).dropna()

        params["drift"]      = float(log_ret.mean() * 252)
        params["volatility"] = float(log_ret.std()  * np.sqrt(252))

        logger.info(
            "Using historical params",
            drift=f"{params['drift']:.4f}",
            volatility=f"{params['volatility']:.4f}",
        )

        # Jump diffusion: use config defaults (engine has its own fallbacks)
        if model_type == "jump":
            cfg_j = self.cfg.jump_diffusion
            params.setdefault("jump_intensity", cfg_j.jump_probability)
            params.setdefault("jump_mean",      cfg_j.jump_mean)
            params.setdefault("jump_std",       cfg_j.jump_std)

        # Heston: calibrate variance process from rolling vol history
        if model_type == "heston":
            params.update(
                self._derive_heston_params(data, params["volatility"])
            )

        return params

    def _derive_heston_params(
        self,
        data: pd.DataFrame,
        current_vol: float,
    ) -> Dict[str, float]:
        """
        Calibrate Heston v0/theta/kappa/xi from rolling realised vol.
        Falls back to sensible defaults if calibration fails.
        """
        try:
            log_ret = np.log(data["Close"] / data["Close"].shift(1)).dropna()
            rolling_vol = log_ret.rolling(20).std() * np.sqrt(252)
            rolling_vol = rolling_vol.dropna().values

            calib = self.heston.calibrate_from_history(rolling_vol)
            calib["rho"] = -0.7       # typical equity negative correlation

            # Sanity clamps
            calib["kappa"] = np.clip(calib["kappa"], 0.1, 20.0)
            calib["xi"]    = np.clip(calib["xi"],    0.05, 2.0)

            logger.info("Heston params calibrated from history", **{k: f"{v:.4f}" for k, v in calib.items()})
            return calib
        except Exception as e:
            logger.warning(f"Heston calibration failed: {e}. Using defaults.")
            v = current_vol ** 2
            return {"v0": v, "theta": v, "kappa": 2.0, "xi": 0.3, "rho": -0.7}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_engine_for_regime(regime: str) -> str:
        """
        Route to the richer engine during volatile regimes.

        Bear → JumpDiffusion (captures crash risk)
        Bull → GBM (clean trending)
        Sideways → GBM (stable)
        """
        return "jump" if regime == "bear" else "gbm"

    @staticmethod
    def _validate_model_type(model_type: str) -> None:
        valid = MODEL_TYPES
        if model_type not in valid:
            raise ValueError(
                f"Unknown model_type '{model_type}'. Choose from {valid}."
            )

    def _validate_n_simulations(self, n: int) -> None:
        cfg = self.cfg.monte_carlo
        if n < cfg.min_simulations:
            raise ValueError(
                f"n_simulations ({n}) below minimum ({cfg.min_simulations})"
            )
        if n > cfg.max_simulations:
            raise ValueError(
                f"n_simulations ({n}) above maximum ({cfg.max_simulations}). "
                f"Reduce or increase max_simulations in config."
            )

    def get_engine_info(self) -> Dict[str, str]:
        """Return a summary of available engines."""
        return {name: repr(eng) for name, eng in self._engines.items()}


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor

    print("=" * 60)
    print("MonteCarloEngine – smoke test")
    print("=" * 60)

    fetcher   = StockDataFetcher()
    raw       = fetcher.fetch("AAPL", period="2y")
    processor = DataProcessor()
    clean     = processor.process(raw, "AAPL")

    mc = MonteCarloEngine(seed=42)
    print(f"\nEngine: {mc}")
    print(f"Available engines: {list(mc._engines.keys())}")

    # --- GBM run ---
    print("\n[1] GBM simulation (10k paths, 90 days)…")
    result_gbm = mc.simulate_from_data(
        clean, model_type="gbm", n_simulations=10_000, n_days=90
    )
    print(f"  Mean final : ${result_gbm.mean_final_price:.2f}")
    print(f"  95% VaR    : ${result_gbm.var(0.95):.2f}")
    print(f"  P(profit)  : {result_gbm.probability_of_profit():.3f}")
    print(f"  Elapsed    : {result_gbm.elapsed_seconds:.3f}s")

    # --- Jump Diffusion ---
    print("\n[2] Jump Diffusion (10k paths, 90 days)…")
    result_jump = mc.simulate_from_data(
        clean, model_type="jump", n_simulations=10_000, n_days=90
    )
    print(f"  Mean final : ${result_jump.mean_final_price:.2f}")
    print(f"  95% VaR    : ${result_jump.var(0.95):.2f}")

    # --- Heston ---
    print("\n[3] Heston (10k paths, 90 days)…")
    result_heston = mc.simulate_from_data(
        clean, model_type="heston", n_simulations=10_000, n_days=90
    )
    print(f"  Mean final : ${result_heston.mean_final_price:.2f}")
    print(f"  95% VaR    : ${result_heston.var(0.95):.2f}")

    # --- Compare all engines ---
    print("\n[4] Engine comparison…")
    comparison = mc.compare_engines(clean, n_simulations=5_000, n_days=90)
    print("\n  Engine comparison summary:")
    for name, res in comparison.items():
        s = res.summary()
        print(f"  {name:12s}  mean=${s['mean_final']:.2f}  "
              f"VaR95=${s['var_95']:.2f}  elapsed={s['elapsed_seconds']:.3f}s")

    # --- Sensitivity analysis ---
    print("\n[5] Volatility sensitivity analysis…")
    initial = float(clean["Close"].iloc[-1])
    sensitivity = mc.run_sensitivity_analysis(
        initial_price=initial,
        base_drift=0.08,
        base_volatility=0.22,
        n_simulations=3_000,
        n_days=90,
        vol_range=(0.10, 0.50),
        n_steps=5,
    )
    print(f"\n  Vol sensitivity ({len(sensitivity)} scenarios):")
    for label, res in sensitivity.items():
        print(f"  {label}  mean=${res.mean_final_price:.2f}  VaR95=${res.var(0.95):.2f}")

    print("\n✓ MonteCarloEngine working correctly!")