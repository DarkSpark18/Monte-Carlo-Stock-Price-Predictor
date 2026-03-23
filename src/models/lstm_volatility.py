"""
LSTM Volatility Model
Predict future volatility using a stacked LSTM network trained on
technical-indicator-enriched sequences.

The model forecasts *realised volatility* (annualised) one step ahead.
Those forecasts are fed directly into the Monte Carlo simulation engine
as dynamic σ estimates, replacing the naive historical-average σ.

Usage:
    from src.models.lstm_volatility import LSTMVolatilityModel

    model = LSTMVolatilityModel()
    model.train(processed_df)
    vol_forecast = model.predict(recent_df)   # shape (n,)
"""

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import tensorflow as tf

# Access Keras via tf.keras to avoid Pylance submodule resolution issues
Sequential = tf.keras.models.Sequential
LSTM = tf.keras.layers.LSTM
Dense = tf.keras.layers.Dense
Dropout = tf.keras.layers.Dropout
Adam = tf.keras.optimizers.Adam
EarlyStopping = tf.keras.callbacks.EarlyStopping
ReduceLROnPlateau = tf.keras.callbacks.ReduceLROnPlateau

from src.models.base_model import BaseModel
from src.data.feature_engineering import FeatureEngineer
from src.utils import get_logger, get_config, save_joblib, load_joblib, timer

warnings.filterwarnings("ignore")
logger = get_logger(__name__)


class LSTMVolatilityModel(BaseModel):
    """
    Stacked LSTM for rolling volatility forecasting.

    Architecture
    ------------
    Input  →  LSTM(units[0])  →  Dropout  →  LSTM(units[1])  →
    Dropout  →  Dense(16, relu)  →  Dense(1, linear)

    Target
    ------
    Annualised rolling-20-day realised volatility, computed from
    log-returns of the 'Close' column.

    Attributes:
        cfg:        LSTMConfig pulled from global config
        engineer:   FeatureEngineer used to build sequences
        scaler:     MinMaxScaler fitted on training features (persisted)
        lookback:   Sequence length (timesteps fed to the LSTM)
        feature_cols: Feature columns used at training time
    """

    def __init__(self, version: str = "1.0"):
        super().__init__(name="LSTM_Volatility", version=version)

        cfg = get_config().model.lstm
        self.cfg = cfg
        self.engineer = FeatureEngineer()
        self.scaler = None
        self.lookback: int = cfg.lookback_period
        self.feature_cols: List[str] = []

        self.model_params = {
            "lookback": cfg.lookback_period,
            "units": cfg.units,
            "dropout": cfg.dropout,
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "learning_rate": cfg.learning_rate,
            "validation_split": cfg.validation_split,
        }
        logger.info("LSTMVolatilityModel initialised", **self.model_params)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(
        self,
        data: pd.DataFrame,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        verbose: int = 0,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Train the LSTM on processed stock data.

        Args:
            data:       Output of DataProcessor.process() – must contain 'Close'
            epochs:     Override config epochs
            batch_size: Override config batch size
            verbose:    Keras verbosity (0 = silent, 1 = progress bar, 2 = per-epoch)

        Returns:
            Dict with 'train_loss', 'val_loss', 'epochs_run', 'best_val_loss'

        Example:
            model = LSTMVolatilityModel()
            history = model.train(clean_df, epochs=50)
        """
        logger.info(f"{self.name} training started", rows=len(data))

        epochs = epochs or self.cfg.epochs
        batch_size = batch_size or self.cfg.batch_size

        # 1. Build features
        features_df = self.engineer.create_features(data)
        self.feature_cols = self._select_feature_cols(features_df)

        # 2. Build volatility target  (annualised rolling-20d realised vol)
        features_df = self._add_volatility_target(features_df)
        features_df = features_df.dropna()

        # 3. Create LSTM sequences  – reuse engineer helper
        X, y_price, self.scaler = self.engineer.create_lstm_sequences(
            features_df, self.feature_cols, lookback=self.lookback
        )

        # Override y with volatility target aligned to sequences
        vol_series = features_df["Volatility_Target"].values
        y = vol_series[self.lookback:]           # align with X

        logger.info("Sequences ready", X_shape=X.shape, y_shape=y.shape)

        # 4. Train / val split  (keep temporal order)
        split = int(len(X) * (1 - self.cfg.validation_split))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        # 5. Build Keras model
        self._model = self._build_keras_model(
            input_shape=(X.shape[1], X.shape[2]),
            units=self.cfg.units,
            dropout=self.cfg.dropout,
            learning_rate=self.cfg.learning_rate,
        )

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=get_config().model.training.early_stopping_patience,
                restore_best_weights=True,
                verbose=0,
            ),
            ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5, verbose=0
            ),
        ]

        # 6. Fit
        with timer(f"{self.name} Keras fit"):
            history = self._model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=verbose,
            )

        self.is_trained = True

        # 7. Summarise training
        val_losses = history.history.get("val_loss", [])
        train_losses = history.history.get("loss", [])
        epochs_run = len(train_losses)
        best_val = float(min(val_losses)) if val_losses else float("nan")

        self.training_history = {
            "train_loss": train_losses,
            "val_loss": val_losses,
            "epochs_run": epochs_run,
            "best_val_loss": best_val,
        }

        logger.success(
            f"{self.name} training complete",
            epochs_run=epochs_run,
            best_val_loss=f"{best_val:.6f}",
        )
        return self.training_history

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Forecast annualised volatility for each timestep in *data*.

        Args:
            data: Processed DataFrame (must have same features as training)

        Returns:
            np.ndarray of shape (n_predictions,) – annualised volatility values

        Example:
            vol = model.predict(recent_df)
            current_vol = vol[-1]   # latest volatility estimate
        """
        self._require_trained()

        features_df = self.engineer.create_features(data)

        # Ensure all required feature columns exist
        missing = [c for c in self.feature_cols if c not in features_df.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")

        feature_data = self.scaler.transform(features_df[self.feature_cols].values)

        # Build sequences
        X = np.array([
            feature_data[i - self.lookback: i]
            for i in range(self.lookback, len(feature_data))
        ])

        if len(X) == 0:
            logger.warning(
                "Not enough data for sequences",
                required=self.lookback,
                available=len(feature_data),
            )
            return np.array([])

        predictions = self._model.predict(X, verbose=0).flatten()
        logger.info(
            f"{self.name} predicted",
            predictions=len(predictions),
            latest=f"{predictions[-1]:.4f}",
        )
        return predictions

    def predict_next(self, data: pd.DataFrame) -> float:
        """
        Convenience method: return a single volatility forecast for the
        *next* period (scalar), using the most recent lookback window.

        Args:
            data: At least `lookback` rows of processed data

        Returns:
            float – annualised volatility forecast

        Example:
            sigma = model.predict_next(recent_df)
        """
        preds = self.predict(data)
        if len(preds) == 0:
            raise ValueError("Not enough data to produce a prediction.")
        return float(preds[-1])

    def evaluate(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate volatility forecasts against realised volatility.

        Args:
            data: Processed DataFrame with 'Close' column

        Returns:
            Dict with MAE, RMSE, MAPE, Directional_Accuracy
        """
        self._require_trained()

        features_df = self.engineer.create_features(data)
        features_df = self._add_volatility_target(features_df).dropna()

        predictions = self.predict(data)
        actuals = features_df["Volatility_Target"].values[self.lookback:]
        n = min(len(predictions), len(actuals))
        predictions, actuals = predictions[:n], actuals[:n]

        mae = float(np.mean(np.abs(predictions - actuals)))
        rmse = float(np.sqrt(np.mean((predictions - actuals) ** 2)))
        mape = float(np.mean(np.abs((predictions - actuals) / (actuals + 1e-10))) * 100)

        # Directional accuracy: did we get the direction of vol change right?
        pred_dir = np.sign(np.diff(predictions))
        act_dir = np.sign(np.diff(actuals))
        dir_acc = float(np.mean(pred_dir == act_dir) * 100)

        metrics = {
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "Directional_Accuracy": dir_acc,
        }
        logger.info(f"{self.name} evaluation", **{k: f"{v:.4f}" for k, v in metrics.items()})
        return metrics

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        """
        Save Keras model weights + scaler + feature list to disk.

        Args:
            path: Directory to save into (default: <model_dir>/lstm_volatility/)

        Returns:
            Path to the save directory

        Example:
            saved_path = model.save()
        """
        self._require_trained()

        save_dir = Path(path) if path else self._default_save_path("dir")
        save_dir = save_dir.parent / (save_dir.stem)   # strip extension
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save Keras model (SavedModel format)
        keras_path = save_dir / "keras_model"
        self._model.save(str(keras_path))

        # Save scaler + feature list
        artefacts = {
            "scaler": self.scaler,
            "feature_cols": self.feature_cols,
            "lookback": self.lookback,
        }
        save_joblib(artefacts, save_dir / "artefacts.joblib")
        self._save_metadata(save_dir / "metadata")

        logger.success(f"{self.name} saved", path=str(save_dir))
        return save_dir

    def load(self, path: Union[str, Path]) -> "LSTMVolatilityModel":
        """
        Load a previously saved LSTMVolatilityModel from disk.

        Args:
            path: Directory produced by save()

        Returns:
            self (for chaining)

        Example:
            model = LSTMVolatilityModel()
            model.load('data/models/lstm_volatility_v1.0_dir/')
        """
        save_dir = Path(path)

        keras_path = save_dir / "keras_model"
        self._model = tf.keras.models.load_model(str(keras_path))

        artefacts = load_joblib(save_dir / "artefacts.joblib")
        self.scaler = artefacts["scaler"]
        self.feature_cols = artefacts["feature_cols"]
        self.lookback = artefacts["lookback"]

        self._load_metadata(save_dir / "metadata")
        self.is_trained = True

        logger.success(f"{self.name} loaded", path=str(save_dir))
        return self

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_keras_model(
        input_shape: Tuple[int, int],
        units: List[int],
        dropout: float,
        learning_rate: float,
    ):
        """Build a stacked LSTM Keras model."""
        model = Sequential(name="lstm_volatility")

        # First LSTM layer – return sequences so the second layer gets a seq
        model.add(
            LSTM(
                units[0],
                input_shape=input_shape,
                return_sequences=len(units) > 1,
                name="lstm_1",
            )
        )
        model.add(Dropout(dropout, name="drop_1"))

        # Additional LSTM layers (all but last return sequences=False)
        for i, unit in enumerate(units[1:], start=2):
            return_seq = i < len(units)          # True for all but the last
            model.add(LSTM(unit, return_sequences=return_seq, name=f"lstm_{i}"))
            model.add(Dropout(dropout, name=f"drop_{i}"))

        # Output head
        model.add(Dense(16, activation="relu", name="dense_hidden"))
        model.add(Dense(1, activation="linear", name="output"))

        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss="huber",           # Robust to outlier vol spikes
            metrics=["mae"],
        )
        return model

    @staticmethod
    def _add_volatility_target(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """Compute annualised rolling realised vol and store as 'Volatility_Target'."""
        log_returns = np.log(df["Close"] / df["Close"].shift(1))
        df["Volatility_Target"] = log_returns.rolling(window).std() * np.sqrt(252)
        return df

    @staticmethod
    def _select_feature_cols(df: pd.DataFrame) -> List[str]:
        """
        Pick numeric feature columns, excluding raw OHLCV and known targets
        to avoid lookahead.
        """
        exclude = {
            "Open", "High", "Low", "Close", "Volume",
            "Returns", "Log_Returns", "Range", "Volatility_Target",
        }
        cols = [c for c in df.columns if c not in exclude and df[c].dtype != object]
        logger.info("Feature columns selected", n=len(cols), cols=cols)
        return cols


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor

    print("=" * 60)
    print("LSTMVolatilityModel – smoke test")
    print("=" * 60)

    fetcher = StockDataFetcher()
    raw = fetcher.fetch("AAPL", period="3y")

    processor = DataProcessor()
    clean = processor.process(raw, "AAPL")

    train_df, test_df = processor.split_train_test(clean, test_size=0.2)

    model = LSTMVolatilityModel()
    print(f"\nModel: {model}")

    print("\nTraining (this may take a minute)…")
    history = model.train(train_df, epochs=10, verbose=1)
    print(f"  epochs_run   : {history['epochs_run']}")
    print(f"  best_val_loss: {history['best_val_loss']:.6f}")

    preds = model.predict(test_df)
    print(f"\nPredictions shape : {preds.shape}")
    print(f"Latest vol forecast: {preds[-1]:.4f}  (annualised)")

    metrics = model.evaluate(test_df)
    print("\nEvaluation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    print(f"\nModel summary: {model.get_summary()['name']} – trained={model.is_trained}")
    print("\n✓ LSTMVolatilityModel working correctly!")