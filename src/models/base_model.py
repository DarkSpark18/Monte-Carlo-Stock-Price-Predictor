"""
Base Model Module
Abstract base class that all ML models in this project must inherit from.

Defines the common interface for training, prediction, saving, and loading,
ensuring every model is interchangeable within the ensemble.

Usage:
    from src.models.base_model import BaseModel

    class MyModel(BaseModel):
        def train(self, data, **kwargs): ...
        def predict(self, data): ...
"""

import abc
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.utils import get_logger, get_model_dir, save_joblib, load_joblib

logger = get_logger(__name__)


class ModelNotTrainedError(Exception):
    """Raised when predict() is called before train()."""
    pass


class BaseModel(abc.ABC):
    """
    Abstract base class for all volatility / regime models.

    Every concrete model must implement:
        - train(data, **kwargs) -> training history or metrics dict
        - predict(data) -> np.ndarray of predictions
        - save(path)
        - load(path)

    Optionally override:
        - evaluate(data) -> metrics dict
        - get_feature_importance() -> pd.Series
    """

    def __init__(self, name: str, version: str = "1.0"):
        """
        Args:
            name:    Human-readable model name (e.g. 'LSTM_Volatility')
            version: Version string for saved artefacts
        """
        self.name = name
        self.version = version
        self.is_trained: bool = False
        self.training_history: Dict[str, Any] = {}
        self.model_params: Dict[str, Any] = {}
        self._model: Any = None          # Underlying framework model
        logger.info(f"{self.name} v{self.version} initialised")

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def train(
        self,
        data: pd.DataFrame,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Fit the model on historical data.

        Args:
            data:   Processed DataFrame (output of DataProcessor.process)
            kwargs: Model-specific hyper-parameter overrides

        Returns:
            Dict of training metrics / history
        """

    @abc.abstractmethod
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions.

        Args:
            data: DataFrame with the same schema as training data

        Returns:
            1-D numpy array of predictions
        """

    @abc.abstractmethod
    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        """
        Persist model artefacts to disk.

        Args:
            path: Override default model directory

        Returns:
            Path where artefacts were saved
        """

    @abc.abstractmethod
    def load(self, path: Union[str, Path]) -> "BaseModel":
        """
        Load model artefacts from disk.

        Args:
            path: Path to saved artefact

        Returns:
            self (for chaining)
        """

    # ------------------------------------------------------------------
    # Optional hooks with sensible defaults
    # ------------------------------------------------------------------

    def evaluate(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate the model on held-out data.

        Default implementation calls predict() and computes MAE/RMSE.
        Override for model-specific metrics.

        Args:
            data: DataFrame with a 'Close' column for ground truth

        Returns:
            Dict of metric name -> value
        """
        self._require_trained()

        predictions = self.predict(data)
        actuals = data["Close"].values[-len(predictions):]

        mae = float(np.mean(np.abs(predictions - actuals)))
        rmse = float(np.sqrt(np.mean((predictions - actuals) ** 2)))
        mape = float(np.mean(np.abs((predictions - actuals) / actuals)) * 100)

        metrics = {"MAE": mae, "RMSE": rmse, "MAPE": mape}
        logger.info(f"{self.name} evaluation", **metrics)
        return metrics

    def get_feature_importance(self) -> Optional[pd.Series]:
        """
        Return feature importances if the model supports it.
        Override in tree-based models (XGBoost).

        Returns:
            pd.Series indexed by feature name, or None
        """
        return None

    def get_summary(self) -> Dict[str, Any]:
        """
        Return a human-readable summary of the model state.

        Returns:
            Dict with name, version, is_trained, params, history
        """
        return {
            "name": self.name,
            "version": self.version,
            "is_trained": self.is_trained,
            "model_params": self.model_params,
            "training_history": self.training_history,
        }

    # ------------------------------------------------------------------
    # Helpers shared by all subclasses
    # ------------------------------------------------------------------

    def _require_trained(self) -> None:
        """Raise ModelNotTrainedError if the model has not been trained."""
        if not self.is_trained:
            raise ModelNotTrainedError(
                f"{self.name} has not been trained. Call train() first."
            )

    def _default_save_path(self, extension: str = "joblib") -> Path:
        """Build the default save path: <model_dir>/<name>_v<version>.<ext>"""
        safe_name = self.name.replace(" ", "_").lower()
        return get_model_dir() / f"{safe_name}_v{self.version}.{extension}"

    def _save_metadata(self, base_path: Path) -> None:
        """Save model metadata (params, history) alongside the artefact."""
        meta_path = base_path.with_suffix(".meta.joblib")
        metadata = {
            "name": self.name,
            "version": self.version,
            "model_params": self.model_params,
            "training_history": self.training_history,
        }
        save_joblib(metadata, meta_path)
        logger.info(f"Metadata saved", path=str(meta_path))

    def _load_metadata(self, base_path: Path) -> None:
        """Restore metadata from disk after loading an artefact."""
        meta_path = base_path.with_suffix(".meta.joblib")
        if meta_path.exists():
            metadata = load_joblib(meta_path)
            self.model_params = metadata.get("model_params", {})
            self.training_history = metadata.get("training_history", {})
            logger.info(f"Metadata loaded", path=str(meta_path))

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "untrained"
        return f"<{self.__class__.__name__} name='{self.name}' v{self.version} [{status}]>"