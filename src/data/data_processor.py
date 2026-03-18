"""
Data Processor Module  
Clean, validate, and transform stock market data.

Usage:
    from src.data.data_processor import DataProcessor
    
    processor = DataProcessor()
    clean_data = processor.process(raw_data)
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple

from src.utils import get_logger

logger = get_logger(__name__)


class DataProcessor:
    """Process and clean stock market data."""
    
    def __init__(
        self,
        handle_missing: str = 'ffill',
        handle_outliers: bool = True,
        outlier_threshold: float = 3.0
    ):
        """Initialize processor."""
        self.handle_missing = handle_missing
        self.handle_outliers = handle_outliers
        self.outlier_threshold = outlier_threshold
        
        logger.info("DataProcessor initialized")
    
    def process(self, data: pd.DataFrame, ticker: Optional[str] = None) -> pd.DataFrame:
        """Process raw data through cleaning pipeline."""
        ticker = ticker or "Unknown"
        logger.info(f"Processing {ticker}", rows=len(data))
        
        df = data.copy()
        
        # Remove duplicates
        df = df[~df.index.duplicated(keep='first')]
        
        # Sort by date
        df = df.sort_index()
        
        # Handle missing
        if self.handle_missing == 'drop':
            df = df.dropna()
        elif self.handle_missing == 'ffill':
            df = df.fillna(method='ffill')
        elif self.handle_missing == 'interpolate':
            df = df.interpolate()
        
        # Fill any remaining
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        # Handle outliers
        if self.handle_outliers:
            returns = df['Close'].pct_change()
            z_scores = np.abs((returns - returns.mean()) / returns.std())
            outliers = z_scores > self.outlier_threshold
            
            if outliers.sum() > 0:
                logger.warning(f"Detected {outliers.sum()} outliers")
                df.loc[outliers, ['Open', 'High', 'Low', 'Close']] = np.nan
                df = df.interpolate()
        
        # Add derived columns
        df['Returns'] = df['Close'].pct_change()
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        if all(c in df.columns for c in ['High', 'Low']):
            df['Range'] = df['High'] - df['Low']
        
        logger.success(f"Processed {ticker}", final_rows=len(df))
        return df
    
    def split_train_test(
        self, df: pd.DataFrame, test_size: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split into train/test."""
        split_idx = int(len(df) * (1 - test_size))
        return df.iloc[:split_idx], df.iloc[split_idx:]


if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    
    fetcher = StockDataFetcher()
    raw = fetcher.fetch('AAPL', period='1y')
    
    processor = DataProcessor()
    clean = processor.process(raw, 'AAPL')
    
    print(f"Processed {len(clean)} rows")
    print(f"Columns: {clean.columns.tolist()}")