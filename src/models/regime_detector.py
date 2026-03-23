"""
Regime Detector Model
XGBoost multi-class classifier that labels each trading day as one of:
    0 – Bear  (sustained downtrend, high volatility)
    1 – Sideways (range-bound, moderate volatility)
    2 – Bull  (sustained uptrend, low-to-moderate volatility)

The predicted regime is consumed by the Monte Carlo engine to apply
regime-specific drift and volatility multipliers, making simulations
more realistic than a single stationary GBM.

Usage:
    from src.models.regime_detector import RegimeDetector

    detector = RegimeDetector()
    detector.train(processed_df)

    regime = detector.predict_current_regime(recent_df)
    # returns 'bull', 'bear', or 'sideways'
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

from src.models.base_model import BaseModel
from src.data.feature_engineering import FeatureEngineer
from src.utils import get_logger, get_config, save_joblib, load_joblib, timer

logger = get_logger(__name__)

# Integer ↔ human-readable label mapping
REGIME_LABELS: Dict[int, str] = {0: "bear", 1: "sideways", 2: "bull"}
REGIME_CODES: Dict[str, int] = {v: k for k, v in REGIME_LABELS.items()}


class RegimeDetector(BaseModel):
    """
    XGBoost market-regime classifier.

    Regime labels are generated from historical data using a rule-based
    heuristic (based on rolling returns and volatility), then the
    XGBoost model learns to identify regime signatures from technical
    features so it can label *unseen* periods.

    Attributes:
        cfg:          XGBoostConfig from global config
        engineer:     FeatureEngineer for building features
        label_encoder:LabelEncoder fitted on training labels
        feature_cols: Feature columns used at training time
        class_names:  ['bear', 'sideways', 'bull']
    """

    def __init__(self, version: str = "1.0"):
        super().__init__(name="Regime_Detector", version=version)

        cfg = get_config().model.xgboost
        self.cfg = cfg
        self.engineer = FeatureEngineer()
        self.label_encoder = LabelEncoder()
        self.feature_cols: List[str] = []
        self.class_names: List[str] = ["bear", "sideways", "bull"]

        self.model_params = {
            "n_estimators": cfg.n_estimators,
            "max_depth": cfg.max_depth,
            "learning_rate": cfg.learning_rate,
            "subsample": cfg.subsample,
            "colsample_bytree": cfg.colsample_bytree,
        }
        logger.info("RegimeDetector initialised", **self.model_params)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(
        self,
        data: pd.DataFrame,
        cv_folds: int = 3,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Train the XGBoost regime classifier.

        Regime labels are auto-generated from price history using a
        rolling-return / volatility heuristic, then XGBoost is fitted
        to learn those patterns from technical features.

        Args:
            data:     Processed DataFrame with 'Close' column
            cv_folds: Number of cross-validation folds for reporting

        Returns:
            Dict with 'train_accuracy', 'cv_accuracy', 'cv_std',
                       'classification_report'

        Example:
            detector = RegimeDetector()
            metrics = detector.train(clean_df)
            print(metrics['train_accuracy'])
        """
        from xgboost import XGBClassifier

        logger.info(f"{self.name} training started", rows=len(data))

        # 1. Build features
        features_df = self.engineer.create_features(data)
        self.feature_cols = self._select_feature_cols(features_df)

        # 2. Generate regime labels
        labels = self._generate_regime_labels(features_df)

        # Align features and labels (feature creation drops initial NaN rows)
        aligned_idx = features_df.index.intersection(labels.index)
        X = features_df.loc[aligned_idx, self.feature_cols].values
        y_raw = labels.loc[aligned_idx].values

        # Encode string labels → integers
        y = self.label_encoder.fit_transform(y_raw)

        logger.info(
            "Regime label distribution",
            bear=int((y_raw == "bear").sum()),
            sideways=int((y_raw == "sideways").sum()),
            bull=int((y_raw == "bull").sum()),
        )

        # 3. Build XGBoost classifier
        self._model = XGBClassifier(
            n_estimators=self.cfg.n_estimators,
            max_depth=self.cfg.max_depth,
            learning_rate=self.cfg.learning_rate,
            subsample=self.cfg.subsample,
            colsample_bytree=self.cfg.colsample_bytree,
            objective="multi:softprob",
            num_class=3,
            random_state=get_config().model.training.random_state,
            eval_metric="mlogloss",
            verbosity=0,
        )

        # 4. Fit
        with timer(f"{self.name} XGBoost fit"):
            self._model.fit(X, y)

        self.is_trained = True

        # 5. Metrics
        train_preds = self._model.predict(X)
        train_acc = float(accuracy_score(y, train_preds))

        # Time-series CV (walk-forward folds, no shuffle)
        from sklearn.model_selection import TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        cv_scores = cross_val_score(
            self._model, X, y, cv=tscv, scoring="accuracy"
        )

        report = classification_report(
            y, train_preds,
            target_names=self.label_encoder.classes_,
            output_dict=True,
        )

        self.training_history = {
            "train_accuracy": train_acc,
            "cv_accuracy": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "classification_report": report,
        }

        logger.success(
            f"{self.name} training complete",
            train_accuracy=f"{train_acc:.4f}",
            cv_accuracy=f"{cv_scores.mean():.4f}±{cv_scores.std():.4f}",
        )
        return self.training_history

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Predict integer regime codes for every row in *data*.

        Args:
            data: Processed DataFrame

        Returns:
            np.ndarray of integers (0=bear, 1=sideways, 2=bull)

        Example:
            codes = detector.predict(test_df)
        """
        self._require_trained()

        features_df = self.engineer.create_features(data)
        X = self._get_feature_matrix(features_df)
        return self._model.predict(X)

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities for every row.

        Args:
            data: Processed DataFrame

        Returns:
            np.ndarray of shape (n_rows, 3) – [P(bear), P(sideways), P(bull)]
        """
        self._require_trained()

        features_df = self.engineer.create_features(data)
        X = self._get_feature_matrix(features_df)
        return self._model.predict_proba(X)

    def predict_current_regime(self, data: pd.DataFrame) -> str:
        """
        Return the regime label for the most recent row in *data*.

        Args:
            data: Processed DataFrame (uses only the last window of rows)

        Returns:
            str: 'bull', 'bear', or 'sideways'

        Example:
            regime = detector.predict_current_regime(recent_df)
            if regime == 'bull':
                drift_mult = config.simulation.regime_switching.bull_regime.drift_multiplier
        """
        codes = self.predict(data)
        latest_code = int(codes[-1])
        label = REGIME_LABELS[latest_code]

        probs = self.predict_proba(data)[-1]
        logger.info(
            f"{self.name} current regime",
            regime=label,
            bear=f"{probs[REGIME_CODES['bear']]:.2f}",
            sideways=f"{probs[REGIME_CODES['sideways']]:.2f}",
            bull=f"{probs[REGIME_CODES['bull']]:.2f}",
        )
        return label

    def get_regime_probabilities(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Return a dict of regime probabilities for the *latest* period.

        Args:
            data: Processed DataFrame

        Returns:
            Dict: {'bull': 0.6, 'bear': 0.1, 'sideways': 0.3}

        Example:
            probs = detector.get_regime_probabilities(recent_df)
        """
        probs_array = self.predict_proba(data)[-1]
        return {
            label: float(probs_array[code])
            for label, code in REGIME_CODES.items()
        }

    def get_feature_importance(self) -> pd.Series:
        """
        Return XGBoost feature importances sorted descending.

        Returns:
            pd.Series indexed by feature name
        """
        self._require_trained()
        importances = self._model.feature_importances_
        return (
            pd.Series(importances, index=self.feature_cols)
            .sort_values(ascending=False)
        )

    def evaluate(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate classifier accuracy vs rule-based labels on held-out data.

        Args:
            data: Processed DataFrame

        Returns:
            Dict with accuracy, macro_f1, and per-class precision/recall
        """
        self._require_trained()
        from sklearn.metrics import f1_score

        features_df = self.engineer.create_features(data)
        true_labels = self._generate_regime_labels(features_df)
        aligned = features_df.index.intersection(true_labels.index)

        X = features_df.loc[aligned, self.feature_cols].values
        y_true = self.label_encoder.transform(true_labels.loc[aligned].values)
        y_pred = self._model.predict(X)

        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro"))

        report = classification_report(
            y_true, y_pred,
            target_names=self.label_encoder.classes_,
            output_dict=True,
        )

        metrics = {
            "accuracy": acc,
            "macro_f1": macro_f1,
            **{
                f"{cls}_precision": report[cls]["precision"]
                for cls in self.label_encoder.classes_
            },
            **{
                f"{cls}_recall": report[cls]["recall"]
                for cls in self.label_encoder.classes_
            },
        }
        logger.info(
            f"{self.name} evaluation",
            accuracy=f"{acc:.4f}",
            macro_f1=f"{macro_f1:.4f}",
        )
        return metrics

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        """
        Save XGBoost model + metadata to disk.

        Args:
            path: Override default save path

        Returns:
            Path where artefact was saved

        Example:
            model.save()
        """
        self._require_trained()

        save_path = Path(path) if path else self._default_save_path("joblib")
        artefacts = {
            "xgb_model": self._model,
            "label_encoder": self.label_encoder,
            "feature_cols": self.feature_cols,
            "class_names": self.class_names,
        }
        save_joblib(artefacts, save_path)
        self._save_metadata(save_path)

        logger.success(f"{self.name} saved", path=str(save_path))
        return save_path

    def load(self, path: Union[str, Path]) -> "RegimeDetector":
        """
        Load a saved RegimeDetector from disk.

        Args:
            path: Path produced by save()

        Returns:
            self (for chaining)

        Example:
            detector = RegimeDetector()
            detector.load('data/models/regime_detector_v1.0.joblib')
        """
        artefacts = load_joblib(Path(path))

        self._model = artefacts["xgb_model"]
        self.label_encoder = artefacts["label_encoder"]
        self.feature_cols = artefacts["feature_cols"]
        self.class_names = artefacts["class_names"]

        self._load_metadata(Path(path))
        self.is_trained = True

        logger.success(f"{self.name} loaded", path=str(path))
        return self

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_feature_matrix(self, features_df: pd.DataFrame) -> np.ndarray:
        """Safely extract feature matrix, raising on missing columns."""
        missing = [c for c in self.feature_cols if c not in features_df.columns]
        if missing:
            raise ValueError(f"Missing feature columns at predict time: {missing}")
        return features_df[self.feature_cols].values

    @staticmethod
    def _generate_regime_labels(
        df: pd.DataFrame,
        return_window: int = 20,
        vol_window: int = 20,
        bull_threshold: float = 0.05,
        bear_threshold: float = -0.05,
    ) -> pd.Series:
        """
        Rule-based regime labelling.

        Rules (applied to rolling 20-day metrics):
            Bull     – rolling return >  bull_threshold  AND vol < median vol
            Bear     – rolling return <  bear_threshold  OR  vol > 1.5× median vol
            Sideways – everything else

        Args:
            df:              DataFrame with 'Close'
            return_window:   Rolling window for return signal
            vol_window:      Rolling window for volatility
            bull_threshold:  Minimum rolling return for bull
            bear_threshold:  Maximum rolling return for bear

        Returns:
            pd.Series of 'bull' | 'bear' | 'sideways' labels
        """
        log_ret = np.log(df["Close"] / df["Close"].shift(1))
        rolling_ret = log_ret.rolling(return_window).sum()
        rolling_vol = log_ret.rolling(vol_window).std() * np.sqrt(252)
        median_vol = rolling_vol.median()

        conditions = [
            (rolling_ret > bull_threshold) & (rolling_vol < median_vol),
            (rolling_ret < bear_threshold) | (rolling_vol > 1.5 * median_vol),
        ]
        choices = ["bull", "bear"]
        labels = pd.Series(
            np.select(conditions, choices, default="sideways"),
            index=df.index,
        )
        return labels.dropna()

    @staticmethod
    def _select_feature_cols(df: pd.DataFrame) -> List[str]:
        """Exclude raw OHLCV and non-numeric columns."""
        exclude = {
            "Open", "High", "Low", "Close", "Volume",
            "Returns", "Log_Returns", "Range",
        }
        return [c for c in df.columns if c not in exclude and df[c].dtype != object]


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor

    print("=" * 60)
    print("RegimeDetector – smoke test")
    print("=" * 60)

    fetcher = StockDataFetcher()
    raw = fetcher.fetch("AAPL", period="5y")

    processor = DataProcessor()
    clean = processor.process(raw, "AAPL")
    train_df, test_df = processor.split_train_test(clean, test_size=0.2)

    detector = RegimeDetector()
    print(f"\nModel: {detector}")

    print("\nTraining XGBoost…")
    metrics = detector.train(train_df)
    print(f"  Train accuracy : {metrics['train_accuracy']:.4f}")
    print(f"  CV accuracy    : {metrics['cv_accuracy']:.4f} ± {metrics['cv_std']:.4f}")

    regime = detector.predict_current_regime(test_df)
    print(f"\nCurrent regime : {regime}")

    probs = detector.get_regime_probabilities(test_df)
    print(f"Probabilities  : {probs}")

    eval_metrics = detector.evaluate(test_df)
    print("\nEvaluation metrics:")
    for k, v in eval_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")

    importance = detector.get_feature_importance()
    print(f"\nTop 5 features:\n{importance.head()}")

    print("\n✓ RegimeDetector working correctly!")