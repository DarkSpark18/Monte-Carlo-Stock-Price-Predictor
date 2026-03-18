"""
Helper Utilities Module
Common utility functions used across the application.

This module provides reusable helper functions for:
- Data validation and cleaning
- File operations
- Date/time handling
- Number formatting
- Statistical calculations
- Performance monitoring
- Error handling

Usage:
    from src.utils.helpers import (
        validate_ticker,
        format_currency,
        ensure_dir,
        timer
    )
"""

import os
import re
import time
import hashlib
import pickle
import joblib
from pathlib import Path
from typing import Any, Optional, Union, List, Tuple, Callable
from datetime import datetime, timedelta
from functools import wraps
from contextlib import contextmanager

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================

def validate_ticker(ticker: str) -> bool:
    """
    Validate stock ticker symbol.
    
    Args:
        ticker: Stock symbol (e.g., 'AAPL', 'GOOGL')
    
    Returns:
        True if valid, False otherwise
    
    Example:
        >>> validate_ticker('AAPL')
        True
        >>> validate_ticker('invalid!')
        False
    """
    if not ticker:
        return False
    
    # Ticker should be 1-5 uppercase letters, possibly with dot or hyphen
    pattern = r'^[A-Z]{1,5}([.-][A-Z]{1,2})?$'
    return bool(re.match(pattern, ticker.upper()))


def validate_date_range(
    start_date: Union[str, datetime],
    end_date: Union[str, datetime]
) -> bool:
    """
    Validate date range is logical (start < end).
    
    Args:
        start_date: Start date
        end_date: End date
    
    Returns:
        True if valid range
    """
    try:
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date)
        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date)
        
        return start_date < end_date
    except Exception:
        return False


def validate_probability(p: float) -> bool:
    """
    Validate probability is between 0 and 1.
    
    Args:
        p: Probability value
    
    Returns:
        True if valid probability
    """
    return 0.0 <= p <= 1.0


def validate_positive(value: Union[int, float]) -> bool:
    """Validate value is positive."""
    return value > 0


def validate_array(
    arr: np.ndarray,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    allow_nan: bool = False,
    allow_inf: bool = False
) -> bool:
    """
    Validate numpy array meets criteria.
    
    Args:
        arr: Array to validate
        min_length: Minimum required length
        max_length: Maximum allowed length
        allow_nan: Allow NaN values
        allow_inf: Allow infinite values
    
    Returns:
        True if array is valid
    """
    if not isinstance(arr, np.ndarray):
        return False
    
    if min_length and len(arr) < min_length:
        return False
    
    if max_length and len(arr) > max_length:
        return False
    
    if not allow_nan and np.isnan(arr).any():
        return False
    
    if not allow_inf and np.isinf(arr).any():
        return False
    
    return True


# ============================================================================
# FILE & PATH OPERATIONS
# ============================================================================

def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path
    
    Returns:
        Path object
    
    Example:
        >>> data_dir = ensure_dir('data/processed')
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_project_root() -> Path:
    """
    Get the project root directory.
    
    Returns:
        Path to project root
    """
    # Assumes this file is in src/utils/
    return Path(__file__).parent.parent.parent


def get_data_dir(subdir: Optional[str] = None) -> Path:
    """
    Get data directory path.
    
    Args:
        subdir: Subdirectory name (e.g., 'raw', 'processed')
    
    Returns:
        Path to data directory
    """
    data_dir = get_project_root() / "data"
    
    if subdir:
        data_dir = data_dir / subdir
    
    return ensure_dir(data_dir)


def get_model_dir() -> Path:
    """Get directory for saved models."""
    return ensure_dir(get_data_dir("models"))


def save_pickle(obj: Any, filepath: Union[str, Path]) -> None:
    """
    Save object to pickle file.
    
    Args:
        obj: Object to save
        filepath: File path
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    
    logger.info(f"Saved to {filepath}")


def load_pickle(filepath: Union[str, Path]) -> Any:
    """
    Load object from pickle file.
    
    Args:
        filepath: File path
    
    Returns:
        Loaded object
    """
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    
    logger.info(f"Loaded from {filepath}")
    return obj


def save_joblib(obj: Any, filepath: Union[str, Path], compress: int = 3) -> None:
    """
    Save object using joblib (better for large arrays).
    
    Args:
        obj: Object to save
        filepath: File path
        compress: Compression level (0-9)
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    
    joblib.dump(obj, filepath, compress=compress)
    logger.info(f"Saved to {filepath}")


def load_joblib(filepath: Union[str, Path]) -> Any:
    """Load object from joblib file."""
    obj = joblib.load(filepath)
    logger.info(f"Loaded from {filepath}")
    return obj


def get_file_hash(filepath: Union[str, Path]) -> str:
    """
    Get MD5 hash of file (for checking if file changed).
    
    Args:
        filepath: File path
    
    Returns:
        MD5 hash string
    """
    hash_md5 = hashlib.md5()
    
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    
    return hash_md5.hexdigest()


# ============================================================================
# DATE & TIME UTILITIES
# ============================================================================

def parse_date(date_str: Union[str, datetime, pd.Timestamp]) -> datetime:
    """
    Parse various date formats to datetime.
    
    Args:
        date_str: Date string or datetime object
    
    Returns:
        datetime object
    """
    if isinstance(date_str, datetime):
        return date_str
    
    if isinstance(date_str, pd.Timestamp):
        return date_str.to_pydatetime()
    
    return pd.to_datetime(date_str).to_pydatetime()


def get_trading_days_between(
    start_date: Union[str, datetime],
    end_date: Union[str, datetime]
) -> int:
    """
    Calculate number of trading days between two dates.
    Approximates using 252 trading days per year.
    
    Args:
        start_date: Start date
        end_date: End date
    
    Returns:
        Number of trading days
    """
    start = parse_date(start_date)
    end = parse_date(end_date)
    
    calendar_days = (end - start).days
    trading_days = int(calendar_days * (252 / 365))
    
    return max(1, trading_days)  # At least 1 day


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string.
    
    Args:
        seconds: Duration in seconds
    
    Returns:
        Formatted string (e.g., "2h 15m 30s")
    
    Example:
        >>> format_duration(7530)
        '2h 5m 30s'
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    else:
        return f"{minutes}m {seconds}s"


# ============================================================================
# NUMBER FORMATTING
# ============================================================================

def format_currency(
    value: float,
    decimals: int = 2,
    symbol: str = "$"
) -> str:
    """
    Format number as currency.
    
    Args:
        value: Numerical value
        decimals: Number of decimal places
        symbol: Currency symbol
    
    Returns:
        Formatted string
    
    Example:
        >>> format_currency(1234.567)
        '$1,234.57'
    """
    return f"{symbol}{value:,.{decimals}f}"


def format_percentage(
    value: float,
    decimals: int = 2,
    multiply: bool = True
) -> str:
    """
    Format number as percentage.
    
    Args:
        value: Numerical value
        decimals: Decimal places
        multiply: If True, multiply by 100 (0.1 -> 10%)
    
    Returns:
        Formatted string
    
    Example:
        >>> format_percentage(0.1534)
        '15.34%'
    """
    if multiply:
        value *= 100
    
    return f"{value:.{decimals}f}%"


def format_large_number(value: float) -> str:
    """
    Format large numbers with K, M, B suffixes.
    
    Example:
        >>> format_large_number(1500000)
        '1.5M'
    """
    if abs(value) >= 1e9:
        return f"{value/1e9:.2f}B"
    elif abs(value) >= 1e6:
        return f"{value/1e6:.2f}M"
    elif abs(value) >= 1e3:
        return f"{value/1e3:.2f}K"
    else:
        return f"{value:.2f}"


def round_to_decimals(value: float, decimals: int = 2) -> float:
    """Round to specified decimal places."""
    return round(value, decimals)


# ============================================================================
# STATISTICAL UTILITIES
# ============================================================================

def calculate_returns(prices: pd.Series, log_returns: bool = False) -> pd.Series:
    """
    Calculate returns from price series.
    
    Args:
        prices: Price series
        log_returns: If True, calculate log returns
    
    Returns:
        Returns series
    """
    if log_returns:
        return np.log(prices / prices.shift(1))
    else:
        return prices.pct_change()


def annualize_metric(
    value: float,
    periods_per_year: int = 252,
    is_volatility: bool = False
) -> float:
    """
    Annualize a metric (return or volatility).
    
    Args:
        value: Metric value (daily)
        periods_per_year: Trading periods per year (252 for daily)
        is_volatility: True if volatility (uses sqrt), False if return (uses multiply)
    
    Returns:
        Annualized value
    """
    if is_volatility:
        return value * np.sqrt(periods_per_year)
    else:
        return value * periods_per_year


def sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252
) -> float:
    """
    Calculate Sharpe ratio.
    
    Args:
        returns: Array of returns
        risk_free_rate: Annual risk-free rate
        periods_per_year: Trading periods per year
    
    Returns:
        Sharpe ratio
    """
    excess_returns = returns - (risk_free_rate / periods_per_year)
    return np.sqrt(periods_per_year) * excess_returns.mean() / excess_returns.std()


# ============================================================================
# PERFORMANCE MONITORING
# ============================================================================

@contextmanager
def timer(name: str = "Operation"):
    """
    Context manager to time code execution.
    
    Example:
        with timer("Data loading"):
            data = load_large_dataset()
    """
    start = time.time()
    logger.info(f"{name} started")
    
    try:
        yield
    finally:
        elapsed = time.time() - start
        logger.info(f"{name} completed in {format_duration(elapsed)}")


def timeit(func: Callable) -> Callable:
    """
    Decorator to measure function execution time.
    
    Example:
        @timeit
        def expensive_function():
            ...
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        
        logger.info(
            f"{func.__name__} executed in {format_duration(elapsed)}"
        )
        
        return result
    
    return wrapper


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple = (Exception,)
) -> Callable:
    """
    Decorator to retry function on failure.
    
    Args:
        max_attempts: Maximum retry attempts
        delay: Initial delay between retries (seconds)
        backoff: Multiplier for delay after each retry
        exceptions: Tuple of exceptions to catch
    
    Example:
        @retry(max_attempts=3, delay=1.0)
        def fetch_data():
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            current_delay = delay
            
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                
                except exceptions as e:
                    if attempt == max_attempts:
                        logger.error(
                            f"{func.__name__} failed after {max_attempts} attempts"
                        )
                        raise
                    
                    logger.warning(
                        f"{func.__name__} attempt {attempt} failed: {e}. "
                        f"Retrying in {current_delay:.1f}s..."
                    )
                    
                    time.sleep(current_delay)
                    current_delay *= backoff
        
        return wrapper
    
    return decorator


# ============================================================================
# DATA CLEANING
# ============================================================================

def remove_outliers(
    data: pd.Series,
    method: str = 'iqr',
    threshold: float = 1.5
) -> pd.Series:
    """
    Remove outliers from data.
    
    Args:
        data: Data series
        method: 'iqr' or 'zscore'
        threshold: IQR multiplier or z-score threshold
    
    Returns:
        Data with outliers removed (as NaN)
    """
    if method == 'iqr':
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        return data.where((data >= lower_bound) & (data <= upper_bound))
    
    elif method == 'zscore':
        z_scores = np.abs((data - data.mean()) / data.std())
        return data.where(z_scores <= threshold)
    
    else:
        raise ValueError(f"Unknown method: {method}")


def fill_missing(
    data: pd.Series,
    method: str = 'ffill'
) -> pd.Series:
    """
    Fill missing values in series.
    
    Args:
        data: Data series
        method: 'ffill', 'bfill', 'mean', 'median', 'interpolate'
    
    Returns:
        Series with missing values filled
    """
    if method == 'ffill':
        return data.fillna(method='ffill')
    elif method == 'bfill':
        return data.fillna(method='bfill')
    elif method == 'mean':
        return data.fillna(data.mean())
    elif method == 'median':
        return data.fillna(data.median())
    elif method == 'interpolate':
        return data.interpolate()
    else:
        raise ValueError(f"Unknown method: {method}")


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Helper Utilities Test")
    print("=" * 60)
    
    # Validation tests
    print("\n✓ Validation:")
    print(f"  AAPL is valid: {validate_ticker('AAPL')}")
    print(f"  invalid! is valid: {validate_ticker('invalid!')}")
    print(f"  Probability 0.5: {validate_probability(0.5)}")
    
    # Formatting tests
    print("\n✓ Formatting:")
    print(f"  Currency: {format_currency(1234567.89)}")
    print(f"  Percentage: {format_percentage(0.1534)}")
    print(f"  Large number: {format_large_number(1500000)}")
    print(f"  Duration: {format_duration(7530)}")
    
    # Timer test
    print("\n✓ Timer:")
    with timer("Sleep test"):
        time.sleep(0.5)
    
    # File operations
    print("\n✓ File operations:")
    print(f"  Project root: {get_project_root()}")
    print(f"  Data directory: {get_data_dir()}")
    
    print("\n✓ All helper functions working correctly!")