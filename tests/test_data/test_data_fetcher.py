"""
Tests for FeatureEngineer — technical indicators and LSTM sequences.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.feature_engineering import FeatureEngineer


@pytest.fixture(scope="module")
def engineer():
    return FeatureEngineer()


@pytest.fixture(scope="module")
def features(engineer, ohlcv_df):
    return engineer.create_features(ohlcv_df)


class TestFeatureEngineerInit:

    def test_indicators_list_not_empty(self, engineer):
        assert len(engineer.indicators) > 0

    def test_rolling_windows_present(self, engineer):
        assert len(engineer.rolling_windows) > 0


class TestCreateFeatures:

    def test_returns_dataframe(self, features):
        assert isinstance(features, pd.DataFrame)

    def test_no_nulls_after_create(self, features):
        assert features.isnull().sum().sum() == 0, \
            "create_features should dropna — no nulls expected"

    def test_rsi_column_present(self, features):
        assert "RSI" in features.columns

    def test_macd_column_present(self, features):
        assert "MACD" in features.columns

    def test_sma_columns_present(self, features):
        assert "SMA_20" in features.columns
        assert "SMA_50" in features.columns

    def test_rolling_ma_columns_present(self, features):
        for window in [5, 10, 20, 60]:
            assert f"MA_{window}" in features.columns, \
                f"MA_{window} missing from features"

    def test_rsi_range(self, features):
        """RSI must be bounded [0, 100]."""
        assert features["RSI"].between(0, 100).all()

    def test_feature_count_greater_than_ohlcv(self, ohlcv_df, features):
        assert len(features.columns) > len(ohlcv_df.columns)

    def test_fewer_rows_than_input(self, ohlcv_df, features):
        """dropna after indicator calculation removes early rows."""
        assert len(features) <= len(ohlcv_df)


class TestCreateLSTMSequences:

    def test_output_shapes(self, engineer, features):
        cols = [c for c in features.columns
                if c not in {"Open","High","Low","Close","Volume",
                             "Returns","Log_Returns","Range"}
                and features[c].dtype != object]
        lookback = 20
        X, y, scaler = engineer.create_lstm_sequences(features, cols, lookback=lookback)

        assert X.ndim == 3, "X must be 3-D (samples, timesteps, features)"
        assert y.ndim == 1, "y must be 1-D"
        assert X.shape[1] == lookback
        assert X.shape[2] == len(cols)
        assert X.shape[0] == y.shape[0]

    def test_scaler_fitted(self, engineer, features):
        cols = [c for c in features.columns
                if features[c].dtype != object
                and c not in {"Open","High","Low","Close","Volume"}][:5]
        _, _, scaler = engineer.create_lstm_sequences(features, cols, lookback=10)
        # fitted scaler has data_min_ attribute
        assert hasattr(scaler, "data_min_")


class TestCalculateVolatility:

    def test_returns_series(self, engineer, ohlcv_df):
        vol = engineer.calculate_volatility(ohlcv_df, window=20)
        assert isinstance(vol, pd.Series)

    def test_volatility_positive(self, engineer, ohlcv_df):
        vol = engineer.calculate_volatility(ohlcv_df, window=20).dropna()
        assert (vol >= 0).all()