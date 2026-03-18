"""
Feature Engineering Module
Create ML-ready features from stock data.

Usage:
    from src.data.feature_engineering import FeatureEngineer
    
    engineer = FeatureEngineer()
    features = engineer.create_features(data)
"""

import pandas as pd
import numpy as np
import pandas_ta as ta
from typing import Optional, List, Tuple
from sklearn.preprocessing import MinMaxScaler

from src.utils import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Create features for ML models."""
    
    def __init__(self):
        """Initialize engineer."""
        self.indicators = ['RSI', 'MACD', 'BB', 'SMA_20', 'SMA_50']
        self.rolling_windows = [5, 10, 20, 60]
        logger.info("FeatureEngineer initialized")
    
    def create_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create all features."""
        logger.info("Creating features")
        
        df = data.copy()
        
        # Technical indicators
        df = self._add_technical_indicators(df)
        
        # Rolling features
        df = self._add_rolling_features(df)
        
        # Remove NaN
        df = df.dropna()
        
        logger.success("Features created", features=len(df.columns))
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators."""
        # RSI
        df['RSI'] = ta.rsi(df['Close'], length=14)
        
        # MACD
        macd = ta.macd(df['Close'])
        if macd is not None:
            df['MACD'] = macd['MACD_12_26_9']
            df['MACD_Signal'] = macd['MACDs_12_26_9']
        
        # Bollinger Bands
        bb = ta.bbands(df['Close'], length=20)
        if bb is not None:
            df['BB_Upper'] = bb['BBU_20_2.0']
            df['BB_Lower'] = bb['BBL_20_2.0']
        
        # SMAs
        df['SMA_20'] = ta.sma(df['Close'], length=20)
        df['SMA_50'] = ta.sma(df['Close'], length=50)
        
        return df
    
    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling statistics."""
        for window in self.rolling_windows:
            df[f'MA_{window}'] = df['Close'].rolling(window).mean()
            df[f'Std_{window}'] = df['Close'].rolling(window).std()
        
        return df
    
    def create_lstm_sequences(
        self,
        data: pd.DataFrame,
        feature_cols: List[str],
        lookback: int = 60
    ) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler]:
        """
        Create LSTM sequences.
        
        Returns:
            (X, y, scaler)
        """
        logger.info("Creating LSTM sequences", lookback=lookback)
        
        # Extract and scale
        scaler = MinMaxScaler()
        feature_data = scaler.fit_transform(data[feature_cols].values)
        target_data = data['Close'].values
        
        # Create sequences
        X, y = [], []
        for i in range(lookback, len(feature_data)):
            X.append(feature_data[i-lookback:i])
            y.append(target_data[i])
        
        X = np.array(X)
        y = np.array(y)
        
        logger.success("Sequences created", X_shape=X.shape)
        return X, y, scaler
    
    def calculate_volatility(
        self, data: pd.DataFrame, window: int = 20
    ) -> pd.Series:
        """Calculate rolling volatility."""
        returns = data['Close'].pct_change()
        volatility = returns.rolling(window).std() * np.sqrt(252)
        return volatility


if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor
    
    fetcher = StockDataFetcher()
    raw = fetcher.fetch('AAPL', period='1y')
    
    processor = DataProcessor()
    clean = processor.process(raw)
    
    engineer = FeatureEngineer()
    features = engineer.create_features(clean)
    
    print(f"Created {len(features.columns)} features")
    print(f"Columns: {features.columns.tolist()}")