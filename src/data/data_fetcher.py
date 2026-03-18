"""
Data Fetcher Module
Download and manage stock market data with intelligent caching and validation.

Usage:
    from src.data.data_fetcher import StockDataFetcher
    
    fetcher = StockDataFetcher()
    data = fetcher.fetch('AAPL', period='5y')
"""

import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Union, List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

from src.utils import (
    get_logger,
    get_data_dir,
    validate_ticker,
    validate_date_range,
    timer,
    retry
)

logger = get_logger(__name__)


class DataQualityError(Exception):
    """Raised when data quality checks fail"""
    pass


class StockDataFetcher:
    """
    Fetch stock market data with caching, validation, and error handling.
    """
    
    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        cache_enabled: bool = True,
        cache_expiry_days: int = 1,
        validate_data: bool = True
    ):
        """Initialize data fetcher."""
        self.cache_dir = cache_dir or get_data_dir('raw')
        self.cache_enabled = cache_enabled
        self.cache_expiry_days = cache_expiry_days
        self.validate_data = validate_data
        
        logger.info(
            "StockDataFetcher initialized",
            cache_dir=str(self.cache_dir),
            cache_enabled=cache_enabled
        )
    
    @retry(max_attempts=3, delay=2.0, exceptions=(Exception,))
    def fetch(
        self,
        ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        period: str = '5y',
        interval: str = '1d',
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        Fetch stock data for a single ticker.
        
        Returns:
            DataFrame with OHLCV data
        """
        ticker = ticker.upper().strip()
        if not validate_ticker(ticker):
            raise ValueError(f"Invalid ticker: {ticker}")
        
        logger.info(f"Fetching {ticker}")
        
        # Check cache
        if self.cache_enabled and not force_refresh:
            cached = self._load_from_cache(ticker, start, end, period, interval)
            if cached is not None:
                return cached
        
        # Download
        with timer(f"Downloading {ticker}"):
            stock = yf.Ticker(ticker)
            
            if start and end:
                data = stock.history(start=start, end=end, interval=interval,
                                   auto_adjust=True, actions=False)
            else:
                data = stock.history(period=period, interval=interval,
                                   auto_adjust=True, actions=False)
            
            if data.empty:
                raise ValueError(f"No data for {ticker}")
            
            logger.success(f"Downloaded {ticker}", rows=len(data))
        
        # Validate
        if self.validate_data:
            self._validate_data_quality(data, ticker)
        
        # Cache
        if self.cache_enabled:
            self._save_to_cache(data, ticker, start, end, period, interval)
        
        return data
    
    def fetch_multiple(
        self, tickers: List[str], **kwargs
    ) -> Dict[str, pd.DataFrame]:
        """Fetch multiple tickers."""
        results = {}
        for ticker in tickers:
            try:
                results[ticker] = self.fetch(ticker, **kwargs)
            except Exception as e:
                logger.warning(f"Failed {ticker}: {e}")
        return results
    
    def get_latest_price(self, ticker: str) -> Optional[float]:
        """Get latest price."""
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            price = info.get('currentPrice') or info.get('previousClose')
            return float(price) if price else None
        except:
            return None
    
    def calculate_basic_stats(self, data: pd.DataFrame) -> Dict:
        """Calculate statistics."""
        if data.empty:
            return {}
        
        returns = data['Close'].pct_change().dropna()
        
        return {
            'start_date': data.index[0].strftime('%Y-%m-%d'),
            'end_date': data.index[-1].strftime('%Y-%m-%d'),
            'num_days': len(data),
            'start_price': float(data['Close'].iloc[0]),
            'end_price': float(data['Close'].iloc[-1]),
            'total_return': float(data['Close'].iloc[-1] / data['Close'].iloc[0] - 1),
            'annual_return': float(returns.mean() * 252),
            'annual_volatility': float(returns.std() * np.sqrt(252))
        }
    
    def _load_from_cache(self, ticker, start, end, period, interval):
        """Load from cache."""
        cache_file = self._get_cache_filename(ticker, start, end, period, interval)
        
        if not cache_file.exists():
            return None
        
        # Check expiry
        if self.cache_expiry_days > 0:
            age_days = (datetime.now() - datetime.fromtimestamp(
                cache_file.stat().st_mtime)).days
            if age_days > self.cache_expiry_days:
                return None
        
        try:
            return pd.read_csv(cache_file, index_col=0, parse_dates=True)
        except:
            return None
    
    def _save_to_cache(self, data, ticker, start, end, period, interval):
        """Save to cache."""
        try:
            cache_file = self._get_cache_filename(ticker, start, end, period, interval)
            data.to_csv(cache_file)
        except Exception as e:
            logger.warning(f"Cache save failed: {e}")
    
    def _get_cache_filename(self, ticker, start, end, period, interval):
        """Generate cache filename."""
        if start and end:
            name = f"{ticker}_{start}_{end}_{interval}.csv"
        else:
            name = f"{ticker}_{period}_{interval}.csv"
        return self.cache_dir / name
    
    def _validate_data_quality(self, data, ticker):
        """Validate data quality."""
        issues = []
        
        if len(data) < 10:
            issues.append("Insufficient data")
        
        required = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing = [c for c in required if c not in data.columns]
        if missing:
            issues.append(f"Missing columns: {missing}")
        
        if issues:
            raise DataQualityError(f"{ticker}: {'; '.join(issues)}")


if __name__ == "__main__":
    fetcher = StockDataFetcher()
    data = fetcher.fetch('AAPL', period='1y')
    print(f"Downloaded {len(data)} rows")
    stats = fetcher.calculate_basic_stats(data)
    print(f"Return: {stats['total_return']*100:.2f}%")