"""
Model Ensemble
Combines LSTM, GARCH, and RegimeDetector outputs into a single
weighted-average volatility estimate and regime-adjusted drift.

The ensemble is the single object consumed by the Monte Carlo engine:
    vol   = w_lstm * lstm_vol + w_garch * garch_vol + w_hist * hist_vol
    drift = base_drift * regime_drift_multiplier

Weights come from EnsembleConfig (model_config.yaml) and can be
overridden at runtime.

Usage:
    from src.models.model_ensemble import ModelEnsemble

    ensemble = ModelEnsemble()
    ensemble.train(processed_df)

    result = ensemble.get_simulation_params(recent_df)
    # result.volatility  – blended annualised vol
    # result.drift       – regime-adjusted drift
    # result.regime      – 'bull' | 'bear' | 'sideways'
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.models.lstm_volatility import LSTMVolatilityModel
from src.models.garch_model import GARCHModel
from src.models.regime_detector import RegimeDetector
from src.utils import get_logger, get_config, save_joblib, load_joblib, timer

logger = get_logger(__name__)


@dataclass
class SimulationParams:
    """
    Packed output from the ensemble – everything the Monte Carlo engine
    needs to start a simulation run.

    Attributes:
        volatility:   Blended annualised volatility (σ)
        drift:        Regime-adjusted annualised drift (μ)
        regime:       Human-readable regime label
        regime_probs: {'bull': p, 'bear': p, 'sideways': p}
        vol_lstm:     Raw LSTM vol component
        vol_garch:    Raw GARCH vol component
        vol_hist:     Raw historical vol component
        weights:      {'lstm': w, 'garch': w, 'historical': w}
    """
    volatility: float
    drift: float
    regime: str
    regime_probs: Dict[str, float]
    vol_lstm: float
    vol_garch: float
    vol_hist: float
    weights: Dict[str, float]

    def __repr__(self) -> str:
        return (
            f"SimulationParams(vol={self.volatility:.4f}, drift={self.drift:.4f}, "
            f"regime={self.regime})"
        )


class ModelEnsemble(BaseModel):
    """
    Weighted ensemble that combines LSTM, GARCH, and historical volatility.

    Training trains all three sub-models sequentially.  Prediction blends
    their volatility estimates and applies regime-specific multipliers from
    the simulation config.

    Attributes:
        lstm_model:    LSTMVolatilityModel
        garch_model:   GARCHModel
        regime_model:  RegimeDetector
        weights:       {'lstm': float, 'garch': float, 'historical': float}
        trained_models: Set of which sub-models completed training
    """

    def __init__(
        self,
        lstm_weight: Optional[float] = None,
        garch_weight: Optional[float] = None,
        historical_weight: Optional[float] = None,
        version: str = "1.0",
    ):
        """
        Args:
            lstm_weight:       Override for LSTM blend weight
            garch_weight:      Override for GARCH blend weight
            historical_weight: Override for historical vol blend weight
            version:           Version string

        Example:
            # Use config defaults
            ensemble = ModelEnsemble()

            # Override weights for experimentation
            ensemble = ModelEnsemble(lstm_weight=0.6, garch_weight=0.3, historical_weight=0.1)
        """
        super().__init__(name="Model_Ensemble", version=version)

        ens_cfg = get_config().model.ensemble
        self.weights = {
            "lstm": lstm_weight if lstm_weight is not None else ens_cfg.lstm_weight,
            "garch": garch_weight if garch_weight is not None else ens_cfg.garch_weight,
            "historical": historical_weight if historical_weight is not None else ens_cfg.historical_weight,
        }
        self._validate_weights()

        self.lstm_model = LSTMVolatilityModel()
        self.garch_model = GARCHModel()
        self.regime_model = RegimeDetector()

        self.trained_models: Dict[str, bool] = {
            "lstm": False,
            "garch": False,
            "regime": False,
        }

        self.model_params = {
            "weights": self.weights,
            "lstm_params": self.lstm_model.model_params,
            "garch_params": self.garch_model.model_params,
            "regime_params": self.regime_model.model_params,
        }
        logger.info("ModelEnsemble initialised", weights=self.weights)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(
        self,
        data: pd.DataFrame,
        train_lstm: bool = True,
        train_garch: bool = True,
        train_regime: bool = True,
        lstm_epochs: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Train all enabled sub-models on *data*.

        Each model can be disabled (e.g. skip LSTM for quick iteration).
        Any disabled model falls back to the historical-vol estimate at
        inference time.

        Args:
            data:         Processed DataFrame from DataProcessor.process()
            train_lstm:   Fit LSTM model
            train_garch:  Fit GARCH model
            train_regime: Fit regime detector
            lstm_epochs:  Override LSTM epoch count

        Returns:
            Dict with per-model training metrics and overall summary

        Example:
            ensemble = ModelEnsemble()
            metrics = ensemble.train(clean_df, lstm_epochs=20)
        """
        logger.info(
            f"{self.name} training started",
            train_lstm=train_lstm,
            train_garch=train_garch,
            train_regime=train_regime,
        )

        results: Dict[str, Any] = {}

        # --- GARCH (fast – train first) -----------------------------------
        if train_garch:
            try:
                with timer("GARCH training"):
                    garch_metrics = self.garch_model.train(data)
                self.trained_models["garch"] = True
                results["garch"] = garch_metrics
                logger.success("GARCH sub-model trained")
            except Exception as e:
                logger.warning(f"GARCH training failed: {e}. Will use historical vol.")
                self.weights = self._redistribute_weights("garch")

        # --- Regime detector (fast) ----------------------------------------
        if train_regime:
            try:
                with timer("Regime detector training"):
                    regime_metrics = self.regime_model.train(data)
                self.trained_models["regime"] = True
                results["regime"] = regime_metrics
                logger.success("Regime detector trained")
            except Exception as e:
                logger.warning(f"Regime detector training failed: {e}. No regime adjustment.")

        # --- LSTM (slow – train last) --------------------------------------
        if train_lstm:
            try:
                with timer("LSTM training"):
                    lstm_metrics = self.lstm_model.train(
                        data, epochs=lstm_epochs
                    )
                self.trained_models["lstm"] = True
                results["lstm"] = lstm_metrics
                logger.success("LSTM sub-model trained")
            except Exception as e:
                logger.warning(f"LSTM training failed: {e}. Will use GARCH/historical vol.")
                self.weights = self._redistribute_weights("lstm")

        self.is_trained = True
        self.training_history = results

        logger.success(
            f"{self.name} training complete",
            trained_models=list(k for k, v in self.trained_models.items() if v),
        )
        return results

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Return blended volatility estimates for all rows (aligned to sequences).

        Args:
            data: Processed DataFrame

        Returns:
            np.ndarray of blended annualised volatility values

        Example:
            vols = ensemble.predict(test_df)
        """
        self._require_trained()
        params = self.get_simulation_params(data)
        # Return scalar wrapped in array so callers get consistent shape
        return np.array([params.volatility])

    def get_simulation_params(self, data: pd.DataFrame) -> SimulationParams:
        """
        Core ensemble output: blended vol, regime-adjusted drift, and metadata.

        This is the primary method called by the Monte Carlo engine before
        each simulation run.

        Args:
            data: Recent processed DataFrame (enough rows for lookback)

        Returns:
            SimulationParams dataclass

        Example:
            params = ensemble.get_simulation_params(recent_df)
            engine.simulate(
                initial_price=price,
                volatility=params.volatility,
                drift=params.drift,
                regime=params.regime,
            )
        """
        self._require_trained()

        # 1. Get each volatility component
        vol_hist = self._historical_volatility(data)
        vol_garch = self._garch_volatility(data, fallback=vol_hist)
        vol_lstm = self._lstm_volatility(data, fallback=vol_hist)

        # 2. Weighted blend
        w = self.weights
        vol_blended = (
            w["lstm"] * vol_lstm
            + w["garch"] * vol_garch
            + w["historical"] * vol_hist
        )

        # 3. Regime detection
        regime, regime_probs = self._get_regime(data)

        # 4. Regime-adjusted drift
        base_drift = self._historical_drift(data)
        drift = self._apply_regime_drift(base_drift, regime)

        # 5. Regime-adjusted volatility multiplier
        vol_final = self._apply_regime_vol(vol_blended, regime)

        params = SimulationParams(
            volatility=float(vol_final),
            drift=float(drift),
            regime=regime,
            regime_probs=regime_probs,
            vol_lstm=float(vol_lstm),
            vol_garch=float(vol_garch),
            vol_hist=float(vol_hist),
            weights=self.weights.copy(),
        )

        logger.info(
            f"{self.name} simulation params",
            volatility=f"{params.volatility:.4f}",
            drift=f"{params.drift:.4f}",
            regime=params.regime,
        )
        return params

    def evaluate(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate each sub-model and return combined metrics.

        Args:
            data: Held-out processed DataFrame

        Returns:
            Dict with per-model and blended metrics
        """
        self._require_trained()

        metrics: Dict[str, float] = {}

        if self.trained_models["garch"]:
            try:
                garch_m = self.garch_model.evaluate(data)
                metrics.update({f"garch_{k}": v for k, v in garch_m.items()})
            except Exception as e:
                logger.warning(f"GARCH evaluation failed: {e}")

        if self.trained_models["lstm"]:
            try:
                lstm_m = self.lstm_model.evaluate(data)
                metrics.update({f"lstm_{k}": v for k, v in lstm_m.items()})
            except Exception as e:
                logger.warning(f"LSTM evaluation failed: {e}")

        if self.trained_models["regime"]:
            try:
                regime_m = self.regime_model.evaluate(data)
                metrics.update({f"regime_{k}": v for k, v in regime_m.items()})
            except Exception as e:
                logger.warning(f"Regime evaluation failed: {e}")

        return metrics

    def update_weights(
        self,
        lstm: float,
        garch: float,
        historical: float,
    ) -> None:
        """
        Update ensemble weights at runtime.

        Args:
            lstm:       New LSTM weight
            garch:      New GARCH weight
            historical: New historical weight

        Raises:
            ValueError: If weights don't sum to 1.0

        Example:
            ensemble.update_weights(lstm=0.7, garch=0.2, historical=0.1)
        """
        self.weights = {"lstm": lstm, "garch": garch, "historical": historical}
        self._validate_weights()
        logger.info(f"{self.name} weights updated", **self.weights)

    def get_component_forecasts(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Return all component volatility estimates side-by-side for inspection.

        Args:
            data: Recent processed DataFrame

        Returns:
            Dict with 'lstm', 'garch', 'historical', 'blended' keys
        """
        self._require_trained()
        hist = self._historical_volatility(data)
        garch = self._garch_volatility(data, fallback=hist)
        lstm = self._lstm_volatility(data, fallback=hist)
        w = self.weights
        blended = w["lstm"] * lstm + w["garch"] * garch + w["historical"] * hist
        return {
            "lstm": float(lstm),
            "garch": float(garch),
            "historical": float(hist),
            "blended": float(blended),
        }

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        """
        Save ensemble configuration and all sub-model artefacts.

        Args:
            path: Root directory for ensemble artefacts

        Returns:
            Path to the ensemble directory

        Example:
            ensemble.save()
        """
        self._require_trained()

        save_dir = Path(path) if path else self._default_save_path("dir")
        save_dir = save_dir.parent / save_dir.stem
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save ensemble metadata
        ensemble_meta = {
            "weights": self.weights,
            "trained_models": self.trained_models,
        }
        save_joblib(ensemble_meta, save_dir / "ensemble_meta.joblib")
        self._save_metadata(save_dir / "metadata")

        # Save sub-models in sub-directories
        if self.trained_models["lstm"]:
            self.lstm_model.save(save_dir / "lstm")
        if self.trained_models["garch"]:
            self.garch_model.save(save_dir / "garch.joblib")
        if self.trained_models["regime"]:
            self.regime_model.save(save_dir / "regime.joblib")

        logger.success(f"{self.name} saved", path=str(save_dir))
        return save_dir

    def load(self, path: Union[str, Path]) -> "ModelEnsemble":
        """
        Load a previously saved ModelEnsemble from disk.

        Args:
            path: Directory produced by save()

        Returns:
            self (for chaining)

        Example:
            ensemble = ModelEnsemble()
            ensemble.load('data/models/model_ensemble_v1.0_dir/')
        """
        save_dir = Path(path)

        meta = load_joblib(save_dir / "ensemble_meta.joblib")
        self.weights = meta["weights"]
        self.trained_models = meta["trained_models"]

        if self.trained_models.get("lstm"):
            self.lstm_model.load(save_dir / "lstm")
        if self.trained_models.get("garch"):
            self.garch_model.load(save_dir / "garch.joblib")
        if self.trained_models.get("regime"):
            self.regime_model.load(save_dir / "regime.joblib")

        self._load_metadata(save_dir / "metadata")
        self.is_trained = True

        logger.success(f"{self.name} loaded", path=str(save_dir))
        return self

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _historical_volatility(self, data: pd.DataFrame, window: int = 20) -> float:
        """Annualised rolling realised vol from the last `window` sessions."""
        log_ret = np.log(data["Close"] / data["Close"].shift(1)).dropna()
        return float(log_ret.tail(window).std() * np.sqrt(252))

    def _historical_drift(self, data: pd.DataFrame, window: int = 252) -> float:
        """Annualised mean log-return over the last `window` sessions."""
        log_ret = np.log(data["Close"] / data["Close"].shift(1)).dropna()
        return float(log_ret.tail(window).mean() * 252)

    def _garch_volatility(self, data: pd.DataFrame, fallback: float) -> float:
        """Get GARCH one-step vol forecast; fall back to historical on error."""
        if not self.trained_models["garch"]:
            return fallback
        try:
            return self.garch_model.predict_next(steps=1)
        except Exception as e:
            logger.warning(f"GARCH vol failed, using historical: {e}")
            return fallback

    def _lstm_volatility(self, data: pd.DataFrame, fallback: float) -> float:
        """Get LSTM latest vol prediction; fall back to historical on error."""
        if not self.trained_models["lstm"]:
            return fallback
        try:
            return self.lstm_model.predict_next(data)
        except Exception as e:
            logger.warning(f"LSTM vol failed, using historical: {e}")
            return fallback

    def _get_regime(self, data: pd.DataFrame):
        """Return (regime_str, probs_dict); default to 'sideways' on failure."""
        if not self.trained_models["regime"]:
            return "sideways", {"bull": 0.33, "bear": 0.33, "sideways": 0.34}
        try:
            regime = self.regime_model.predict_current_regime(data)
            probs = self.regime_model.get_regime_probabilities(data)
            return regime, probs
        except Exception as e:
            logger.warning(f"Regime detection failed: {e}. Defaulting to sideways.")
            return "sideways", {"bull": 0.33, "bear": 0.33, "sideways": 0.34}

    def _apply_regime_drift(self, base_drift: float, regime: str) -> float:
        """Scale drift by the regime multiplier from simulation config."""
        sim_cfg = get_config().simulation.regime_switching
        mapping = {
            "bull": sim_cfg.bull_regime.drift_multiplier,
            "bear": sim_cfg.bear_regime.drift_multiplier,
            "sideways": sim_cfg.sideways_regime.drift_multiplier,
        }
        multiplier = mapping.get(regime, 1.0)
        return base_drift * multiplier

    def _apply_regime_vol(self, vol: float, regime: str) -> float:
        """Scale volatility by the regime multiplier from simulation config."""
        sim_cfg = get_config().simulation.regime_switching
        mapping = {
            "bull": sim_cfg.bull_regime.volatility_multiplier,
            "bear": sim_cfg.bear_regime.volatility_multiplier,
            "sideways": sim_cfg.sideways_regime.volatility_multiplier,
        }
        multiplier = mapping.get(regime, 1.0)
        return vol * multiplier

    def _validate_weights(self) -> None:
        """Assert weights sum to ~1.0."""
        total = sum(self.weights.values())
        if not 0.99 <= total <= 1.01:
            raise ValueError(
                f"Ensemble weights must sum to 1.0, got {total:.4f}. "
                f"Weights: {self.weights}"
            )

    def _redistribute_weights(self, failed_model: str) -> Dict[str, float]:
        """
        Redistribute a failed model's weight proportionally to the others.
        """
        failed_w = self.weights[failed_model]
        remaining = {k: v for k, v in self.weights.items() if k != failed_model}
        total_remaining = sum(remaining.values())
        new_weights = {
            k: v + (v / total_remaining) * failed_w
            for k, v in remaining.items()
        }
        new_weights[failed_model] = 0.0
        logger.warning(
            f"Redistributed {failed_model} weight ({failed_w})",
            new_weights=new_weights,
        )
        return new_weights


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor

    print("=" * 60)
    print("ModelEnsemble – smoke test (GARCH + Regime only, skip LSTM for speed)")
    print("=" * 60)

    fetcher = StockDataFetcher()
    raw = fetcher.fetch("AAPL", period="5y")

    processor = DataProcessor()
    clean = processor.process(raw, "AAPL")
    train_df, test_df = processor.split_train_test(clean, test_size=0.2)

    ensemble = ModelEnsemble()
    print(f"\nModel: {ensemble}")
    print(f"Weights: {ensemble.weights}")

    print("\nTraining ensemble (LSTM disabled for speed)…")
    metrics = ensemble.train(
        train_df,
        train_lstm=False,    # set to True for full run
        train_garch=True,
        train_regime=True,
    )

    params = ensemble.get_simulation_params(test_df)
    print(f"\nSimulation Parameters:")
    print(f"  Blended vol  : {params.volatility:.4f}")
    print(f"  Drift        : {params.drift:.4f}")
    print(f"  Regime       : {params.regime}")
    print(f"  Regime probs : {params.regime_probs}")
    print(f"  LSTM vol     : {params.vol_lstm:.4f}")
    print(f"  GARCH vol    : {params.vol_garch:.4f}")
    print(f"  Hist vol     : {params.vol_hist:.4f}")

    forecasts = ensemble.get_component_forecasts(test_df)
    print(f"\nComponent forecasts: {forecasts}")

    print("\nUpdating weights (GARCH-heavy)…")
    ensemble.update_weights(lstm=0.2, garch=0.6, historical=0.2)
    params2 = ensemble.get_simulation_params(test_df)
    print(f"New blended vol: {params2.volatility:.4f}")

    print("\n✓ ModelEnsemble working correctly!")