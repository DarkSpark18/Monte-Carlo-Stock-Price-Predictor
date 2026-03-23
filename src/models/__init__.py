"""
Models Package
Machine learning models for volatility prediction and regime detection.

Components
----------
BaseModel        – Abstract base class; all models inherit from this
LSTMVolatility   – Stacked LSTM that forecasts annualised realised volatility
GARCHModel       – ARCH-family conditional volatility model
RegimeDetector   – XGBoost multi-class classifier (bull/sideways/bear)
ModelEnsemble    – Weighted blend of the above + SimulationParams output

Typical usage in the simulation layer:

    from src.models import ModelEnsemble

    ensemble = ModelEnsemble()
    ensemble.train(clean_df)

    params = ensemble.get_simulation_params(recent_df)
    # params.volatility  – blended σ (annualised)
    # params.drift       – regime-adjusted μ (annualised)
    # params.regime      – 'bull' | 'bear' | 'sideways'
"""

from src.models.base_model import BaseModel, ModelNotTrainedError
from src.models.lstm_volatility import LSTMVolatilityModel
from src.models.garch_model import GARCHModel
from src.models.regime_detector import RegimeDetector, REGIME_LABELS, REGIME_CODES
from src.models.model_ensemble import ModelEnsemble, SimulationParams

__all__ = [
    # Base
    "BaseModel",
    "ModelNotTrainedError",
    # Individual models
    "LSTMVolatilityModel",
    "GARCHModel",
    "RegimeDetector",
    # Regime label helpers
    "REGIME_LABELS",
    "REGIME_CODES",
    # Ensemble
    "ModelEnsemble",
    "SimulationParams",
]