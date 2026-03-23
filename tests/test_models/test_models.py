"""
Tests for ML models: GARCH, RegimeDetector, BaseModel contracts.
LSTM is excluded from unit tests (training is too slow for CI).
"""

import numpy as np
import pandas as pd
import pytest

from src.models.base_model import BaseModel, ModelNotTrainedError
from src.models.garch_model import GARCHModel
from src.models.regime_detector import RegimeDetector, REGIME_LABELS, REGIME_CODES


# ============================================================================
# BaseModel contract tests via a concrete stub
# ============================================================================

class _StubModel(BaseModel):
    """Minimal concrete implementation for testing the abstract base."""

    def train(self, data, **kwargs):
        self.is_trained = True
        self.training_history = {"loss": 0.01}
        return self.training_history

    def predict(self, data):
        self._require_trained()
        return np.ones(len(data))

    def save(self, path=None):
        return self._default_save_path("joblib")

    def load(self, path):
        self.is_trained = True
        return self


class TestBaseModel:

    def test_initialises_untrained(self):
        m = _StubModel("TestModel")
        assert m.is_trained is False

    def test_name_and_version(self):
        m = _StubModel("TestModel", version="2.0")
        assert m.name == "TestModel"
        assert m.version == "2.0"

    def test_predict_raises_before_train(self, ohlcv_df):
        m = _StubModel("TestModel")
        with pytest.raises(ModelNotTrainedError):
            m.predict(ohlcv_df)

    def test_train_sets_is_trained(self, ohlcv_df):
        m = _StubModel("TestModel")
        m.train(ohlcv_df)
        assert m.is_trained is True

    def test_get_summary_keys(self, ohlcv_df):
        m = _StubModel("TestModel")
        m.train(ohlcv_df)
        summary = m.get_summary()
        for key in ["name", "version", "is_trained", "model_params",
                    "training_history"]:
            assert key in summary

    def test_repr_contains_name(self):
        m = _StubModel("TestModel")
        assert "TestModel" in repr(m)

    def test_feature_importance_returns_none_by_default(self):
        m = _StubModel("TestModel")
        assert m.get_feature_importance() is None


# ============================================================================
# GARCHModel
# ============================================================================

class TestGARCHModel:

    @pytest.fixture(scope="class")
    def trained_garch(self, train_df):
        model = GARCHModel()
        model.train(train_df, disp="off")
        return model

    def test_init_model_params(self):
        m = GARCHModel()
        assert "p" in m.model_params
        assert "q" in m.model_params
        assert "vol_model" in m.model_params

    def test_train_returns_metrics(self, train_df):
        m = GARCHModel()
        metrics = m.train(train_df, disp="off")
        for key in ["aic", "bic", "log_likelihood", "converged"]:
            assert key in metrics

    def test_is_trained_after_fit(self, trained_garch):
        assert trained_garch.is_trained is True

    def test_conditional_vol_series(self, trained_garch):
        assert trained_garch.conditional_vol is not None
        assert (trained_garch.conditional_vol >= 0).all()

    def test_get_current_volatility_positive(self, trained_garch):
        vol = trained_garch.get_current_volatility()
        assert isinstance(vol, float)
        assert vol > 0

    def test_predict_next_positive(self, trained_garch):
        v = trained_garch.predict_next(steps=1)
        assert isinstance(v, float)
        assert v > 0

    def test_forecast_shape(self, trained_garch):
        fc = trained_garch.forecast_volatility(steps=30, method="analytic")
        assert fc.shape == (30,)
        assert (fc > 0).all()

    def test_evaluate_returns_dict(self, trained_garch, test_df):
        metrics = trained_garch.evaluate(test_df)
        for key in ["MAE", "RMSE", "QLIKE"]:
            assert key in metrics

    def test_predict_before_train_raises(self, ohlcv_df):
        m = GARCHModel()
        with pytest.raises(ModelNotTrainedError):
            m.predict_next()

    def test_save_load_roundtrip(self, trained_garch, tmp_path):
        save_path = tmp_path / "garch.joblib"
        trained_garch.save(path=save_path)

        loaded = GARCHModel()
        loaded.load(save_path)

        assert loaded.is_trained is True
        assert loaded.conditional_vol is not None


# ============================================================================
# RegimeDetector
# ============================================================================

class TestRegimeDetector:

    @pytest.fixture(scope="class")
    def trained_detector(self, train_df):
        det = RegimeDetector()
        det.train(train_df)
        return det

    def test_regime_labels_complete(self):
        assert set(REGIME_LABELS.values()) == {"bull", "bear", "sideways"}
        assert set(REGIME_CODES.keys())    == {"bull", "bear", "sideways"}

    def test_label_code_roundtrip(self):
        for code, label in REGIME_LABELS.items():
            assert REGIME_CODES[label] == code

    def test_train_returns_accuracy(self, trained_detector):
        assert "train_accuracy" in trained_detector.training_history
        acc = trained_detector.training_history["train_accuracy"]
        assert 0.0 <= acc <= 1.0

    def test_is_trained(self, trained_detector):
        assert trained_detector.is_trained is True

    def test_predict_returns_int_array(self, trained_detector, test_df):
        preds = trained_detector.predict(test_df)
        assert preds.dtype in [np.int32, np.int64, np.int_]
        assert set(preds).issubset({0, 1, 2})

    def test_predict_current_regime_valid(self, trained_detector, test_df):
        regime = trained_detector.predict_current_regime(test_df)
        assert regime in {"bull", "bear", "sideways"}

    def test_predict_proba_shape(self, trained_detector, test_df):
        proba = trained_detector.predict_proba(test_df)
        assert proba.shape[1] == 3
        # rows sum to ~1.0
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_get_regime_probabilities_keys(self, trained_detector, test_df):
        probs = trained_detector.get_regime_probabilities(test_df)
        assert set(probs.keys()) == {"bull", "bear", "sideways"}
        assert abs(sum(probs.values()) - 1.0) < 1e-5

    def test_feature_importance_series(self, trained_detector):
        imp = trained_detector.get_feature_importance()
        assert isinstance(imp, pd.Series)
        assert len(imp) > 0
        assert imp.iloc[0] >= imp.iloc[-1], "Should be sorted descending"

    def test_save_load_roundtrip(self, trained_detector, test_df, tmp_path):
        save_path = tmp_path / "regime.joblib"
        trained_detector.save(path=save_path)

        loaded = RegimeDetector()
        loaded.load(save_path)
        assert loaded.is_trained is True

        # predictions should match
        original = trained_detector.predict(test_df)
        reloaded = loaded.predict(test_df)
        np.testing.assert_array_equal(original, reloaded)

    def test_evaluate_accuracy_gt_zero(self, trained_detector, test_df):
        metrics = trained_detector.evaluate(test_df)
        assert "accuracy" in metrics
        assert metrics["accuracy"] >= 0.0