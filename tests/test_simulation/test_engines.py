"""
Tests for all Monte Carlo simulation engines:
GBMEngine, JumpDiffusionEngine, HestonEngine, MonteCarloEngine.
"""

import numpy as np
import pytest

from src.simulation.base_simulator import SimulationResult
from src.simulation.gbm_engine import GBMEngine
from src.simulation.jump_diffusion import JumpDiffusionEngine
from src.simulation.stochastic_vol import HestonEngine
from src.simulation.monte_carlo_engine import MonteCarloEngine

# ── Shared parameters ────────────────────────────────────────────────────────
S0     = 150.0
N_SIMS = 500      # small for speed
N_DAYS = 30
DRIFT  = 0.08
VOL    = 0.20
SEED   = 42


# ============================================================================
# SimulationResult contract tests
# ============================================================================

class TestSimulationResult:

    def test_paths_shape(self, simulation_result):
        r = simulation_result
        assert r.paths.shape == (r.n_simulations, r.n_days + 1)

    def test_first_column_equals_initial_price(self, simulation_result):
        np.testing.assert_allclose(
            simulation_result.paths[:, 0],
            simulation_result.initial_price,
        )

    def test_final_prices_match_last_column(self, simulation_result):
        np.testing.assert_array_equal(
            simulation_result.final_prices,
            simulation_result.paths[:, -1],
        )

    def test_mean_path_shape(self, simulation_result):
        assert simulation_result.mean_path.shape == (simulation_result.n_days + 1,)

    def test_percentiles_present(self, simulation_result):
        for key in ["p5", "p25", "p50", "p75", "p95"]:
            assert key in simulation_result.percentiles

    def test_var_positive(self, simulation_result):
        assert simulation_result.var(0.95) >= 0

    def test_cvar_gte_var(self, simulation_result):
        assert simulation_result.cvar(0.95) >= simulation_result.var(0.95)

    def test_prob_of_profit_in_range(self, simulation_result):
        p = simulation_result.probability_of_profit()
        assert 0.0 <= p <= 1.0

    def test_probability_above_price(self, simulation_result):
        p = simulation_result.probability_above(S0 * 1.5)
        assert 0.0 <= p <= 1.0

    def test_returns_shape(self, simulation_result):
        assert simulation_result.returns.shape == (simulation_result.n_simulations,)

    def test_summary_keys(self, simulation_result):
        s = simulation_result.summary()
        for k in ["engine", "n_simulations", "n_days", "mean_final",
                  "var_95", "prob_of_profit", "elapsed_seconds"]:
            assert k in s


# ============================================================================
# GBMEngine
# ============================================================================

class TestGBMEngine:

    @pytest.fixture
    def engine(self):
        return GBMEngine(seed=SEED)

    def test_required_params(self, engine):
        assert "drift" in engine.get_required_params()
        assert "volatility" in engine.get_required_params()

    def test_missing_params_raises(self, engine):
        with pytest.raises(ValueError, match="missing required params"):
            engine.run(S0, N_SIMS, N_DAYS, drift=DRIFT)  # missing volatility

    def test_paths_shape(self, engine):
        result = engine.run(S0, N_SIMS, N_DAYS, drift=DRIFT, volatility=VOL)
        assert result.paths.shape == (N_SIMS, N_DAYS + 1)

    def test_all_prices_positive(self, engine):
        result = engine.run(S0, N_SIMS, N_DAYS, drift=DRIFT, volatility=VOL)
        assert (result.paths > 0).all()

    def test_seed_reproducibility(self):
        e1 = GBMEngine(seed=0)
        e2 = GBMEngine(seed=0)
        r1 = e1.run(S0, N_SIMS, N_DAYS, drift=DRIFT, volatility=VOL)
        r2 = e2.run(S0, N_SIMS, N_DAYS, drift=DRIFT, volatility=VOL)
        np.testing.assert_array_equal(r1.paths, r2.paths)

    def test_different_seeds_differ(self):
        e1 = GBMEngine(seed=0)
        e2 = GBMEngine(seed=99)
        r1 = e1.run(S0, N_SIMS, N_DAYS, drift=DRIFT, volatility=VOL)
        r2 = e2.run(S0, N_SIMS, N_DAYS, drift=DRIFT, volatility=VOL)
        assert not np.allclose(r1.paths, r2.paths)

    def test_analytical_mean_convergence(self):
        """Simulated mean should converge to analytical mean with many paths."""
        engine = GBMEngine(seed=SEED)
        n_sims = 20_000
        result = engine.run(S0, n_sims, N_DAYS, drift=DRIFT, volatility=VOL)
        analytic = engine.analytical_mean(S0, DRIFT, N_DAYS)
        rel_error = abs(result.mean_final_price - analytic) / analytic
        assert rel_error < 0.02, f"Rel error {rel_error:.4f} > 2%"

    def test_higher_vol_wider_distribution(self):
        engine = GBMEngine(seed=SEED)
        r_lo = engine.run(S0, N_SIMS, N_DAYS, drift=DRIFT, volatility=0.10)
        r_hi = engine.run(S0, N_SIMS, N_DAYS, drift=DRIFT, volatility=0.50)
        assert r_hi.final_prices.std() > r_lo.final_prices.std()

    def test_invalid_inputs_raise(self, engine):
        with pytest.raises(ValueError):
            engine.run(0.0, N_SIMS, N_DAYS, drift=DRIFT, volatility=VOL)  # S0=0
        with pytest.raises(ValueError):
            engine.run(S0, 0, N_DAYS, drift=DRIFT, volatility=VOL)          # n_sims=0
        with pytest.raises(ValueError):
            engine.run(S0, N_SIMS, 0, drift=DRIFT, volatility=VOL)          # n_days=0


# ============================================================================
# JumpDiffusionEngine
# ============================================================================

class TestJumpDiffusionEngine:

    @pytest.fixture
    def engine(self):
        return JumpDiffusionEngine(seed=SEED)

    def test_required_params(self, engine):
        assert "drift" in engine.get_required_params()
        assert "volatility" in engine.get_required_params()

    def test_paths_shape(self, engine):
        result = engine.run(S0, N_SIMS, N_DAYS,
                            drift=DRIFT, volatility=VOL,
                            jump_intensity=0.02, jump_mean=-0.05, jump_std=0.08)
        assert result.paths.shape == (N_SIMS, N_DAYS + 1)

    def test_all_prices_positive(self, engine):
        result = engine.run(S0, N_SIMS, N_DAYS,
                            drift=DRIFT, volatility=VOL)
        assert (result.paths > 0).all()

    def test_jump_widens_distribution_vs_gbm(self):
        """Jump diffusion should have fatter tails than GBM."""
        gbm   = GBMEngine(seed=SEED)
        jd    = JumpDiffusionEngine(seed=SEED)
        r_gbm = gbm.run(S0, 5_000, N_DAYS, drift=DRIFT, volatility=VOL)
        r_jd  = jd.run(S0, 5_000, N_DAYS, drift=DRIFT, volatility=VOL,
                        jump_intensity=0.10, jump_mean=-0.05, jump_std=0.08)
        # Jump diffusion should have higher std
        assert r_jd.final_prices.std() > r_gbm.final_prices.std()

    def test_invalid_jump_std_raises(self, engine):
        with pytest.raises(ValueError):
            engine.run(S0, N_SIMS, N_DAYS,
                       drift=DRIFT, volatility=VOL, jump_std=-0.1)

    def test_effective_vol_formula(self, engine):
        eff = engine.effective_total_volatility(VOL, 0.05, -0.05, 0.08)
        assert eff > VOL   # jumps add variance

    def test_zero_intensity_matches_gbm_distribution(self):
        """With λ=0 the jump model collapses to GBM."""
        gbm = GBMEngine(seed=SEED)
        jd  = JumpDiffusionEngine(seed=SEED)
        r_gbm = gbm.run(S0, 5_000, N_DAYS, drift=DRIFT, volatility=VOL)
        r_jd  = jd.run(S0, 5_000, N_DAYS, drift=DRIFT, volatility=VOL,
                        jump_intensity=0.0)
        # means should be very close
        assert abs(r_jd.mean_final_price - r_gbm.mean_final_price) / S0 < 0.05


# ============================================================================
# HestonEngine
# ============================================================================

class TestHestonEngine:

    @pytest.fixture
    def engine(self):
        return HestonEngine(seed=SEED)

    def test_required_params(self, engine):
        for p in ["drift", "v0", "theta", "kappa", "xi", "rho"]:
            assert p in engine.get_required_params()

    def test_paths_shape(self, engine):
        result = engine.run(S0, N_SIMS, N_DAYS,
                            drift=DRIFT, v0=VOL**2, theta=VOL**2,
                            kappa=2.0, xi=0.3, rho=-0.7)
        assert result.paths.shape == (N_SIMS, N_DAYS + 1)

    def test_all_prices_positive(self, engine):
        result = engine.run(S0, N_SIMS, N_DAYS,
                            drift=DRIFT, v0=VOL**2, theta=VOL**2,
                            kappa=2.0, xi=0.3, rho=-0.7)
        assert (result.paths > 0).all()

    def test_feller_condition_check(self, engine):
        ok, lhs, rhs = engine.feller_condition(kappa=2.0, theta=0.04, xi=0.3)
        assert isinstance(ok, bool)
        assert abs(lhs - 2 * 2.0 * 0.04) < 1e-10
        assert abs(rhs - 0.3**2) < 1e-10

    def test_feller_satisfied_for_default_params(self, engine):
        ok, lhs, rhs = engine.feller_condition(kappa=2.0, theta=0.04, xi=0.3)
        assert ok, f"Default params should satisfy Feller: 2κθ={lhs} > ξ²={rhs}"

    def test_invalid_rho_raises(self, engine):
        with pytest.raises(ValueError):
            engine.run(S0, N_SIMS, N_DAYS,
                       drift=DRIFT, v0=0.04, theta=0.04,
                       kappa=2.0, xi=0.3, rho=1.5)  # rho > 1

    def test_long_run_vol_conversion(self, engine):
        assert abs(engine.long_run_volatility(0.04) - 0.20) < 1e-10

    def test_vol_to_variance_conversion(self):
        assert abs(HestonEngine.vol_to_variance(0.20) - 0.04) < 1e-10

    def test_calibrate_from_history(self, engine):
        vols = np.abs(np.random.default_rng(42).normal(0.20, 0.05, 252))
        params = engine.calibrate_from_history(vols)
        for key in ["v0", "theta", "kappa", "xi"]:
            assert key in params
            assert params[key] > 0


# ============================================================================
# MonteCarloEngine
# ============================================================================

class TestMonteCarloEngine:

    @pytest.fixture
    def mc(self):
        return MonteCarloEngine(seed=SEED)

    def test_all_engines_available(self, mc):
        assert "gbm"    in mc._engines
        assert "jump"   in mc._engines
        assert "heston" in mc._engines

    def test_simulate_returns_result(self, mc):
        result = mc.simulate(S0, N_SIMS, N_DAYS,
                             model_type="gbm",
                             drift=DRIFT, volatility=VOL)
        assert isinstance(result, SimulationResult)

    def test_invalid_model_type_raises(self, mc):
        with pytest.raises(ValueError, match="Unknown model_type"):
            mc.simulate(S0, N_SIMS, N_DAYS,
                        model_type="nonexistent",
                        drift=DRIFT, volatility=VOL)

    def test_n_sims_below_min_raises(self, mc):
        from src.utils import get_config
        min_sims = get_config().simulation.monte_carlo.min_simulations
        with pytest.raises(ValueError):
            mc.simulate(S0, min_sims - 1, N_DAYS,
                        model_type="gbm", drift=DRIFT, volatility=VOL)

    def test_simulate_from_data_gbm(self, mc, ohlcv_df):
        result = mc.simulate_from_data(
            ohlcv_df, model_type="gbm",
            n_simulations=N_SIMS, n_days=N_DAYS
        )
        assert isinstance(result, SimulationResult)
        assert result.engine == "GBM"

    def test_simulate_from_data_jump(self, mc, ohlcv_df):
        result = mc.simulate_from_data(
            ohlcv_df, model_type="jump",
            n_simulations=N_SIMS, n_days=N_DAYS
        )
        assert result.engine == "JumpDiffusion"

    def test_simulate_from_data_heston(self, mc, ohlcv_df):
        result = mc.simulate_from_data(
            ohlcv_df, model_type="heston",
            n_simulations=N_SIMS, n_days=N_DAYS
        )
        assert result.engine == "Heston"

    def test_compare_engines_returns_all(self, mc, ohlcv_df):
        results = mc.compare_engines(
            ohlcv_df, n_simulations=N_SIMS, n_days=N_DAYS
        )
        assert set(results.keys()) == {"gbm", "jump", "heston"}

    def test_sensitivity_analysis_returns_dict(self, mc):
        sens = mc.run_sensitivity_analysis(
            S0, DRIFT, VOL,
            n_simulations=N_SIMS, n_days=N_DAYS,
            vol_range=(0.10, 0.40), n_steps=3,
        )
        assert len(sens) == 3
        for result in sens.values():
            assert isinstance(result, SimulationResult)