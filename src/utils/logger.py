"""
Logger Module
Professional logging system using loguru with file rotation, colored output, and structured logging.

This module provides a centralized logging configuration for the entire application.
All modules should use this logger instead of print statements or basic logging.

Usage:
    from src.utils.logger import get_logger
    
    logger = get_logger(__name__)
    logger.info("Application started")
    logger.warning("Resource usage high", cpu=85.5, memory=2048)
    logger.error("Failed to fetch data", ticker="AAPL", error=str(e))
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
from loguru import logger
import json


class LoggerManager:
    """
    Manages application-wide logging configuration using loguru.
    
    Features:
    - Colored console output with different levels
    - File rotation (daily, size-based)
    - Structured logging (JSON support)
    - Performance tracking
    - Context enrichment
    - Error tracking with stack traces
    """
    
    _initialized = False
    _log_dir = Path("logs")
    
    @classmethod
    def setup(
        cls,
        log_level: str = "INFO",
        log_dir: Optional[Path] = None,
        enable_file_logging: bool = True,
        enable_json_logging: bool = False,
        enable_console: bool = True,
        rotation: str = "100 MB",
        retention: str = "30 days",
        compression: str = "zip"
    ) -> None:
        """
        Initialize the logging system.
        
        Args:
            log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_dir: Directory for log files (default: ./logs)
            enable_file_logging: Write logs to files
            enable_json_logging: Write structured JSON logs
            enable_console: Display logs in console
            rotation: When to rotate log files ("100 MB", "1 day", "00:00")
            retention: How long to keep old logs ("30 days", "1 week")
            compression: Compress rotated logs ("zip", "gz", None)
        
        Example:
            LoggerManager.setup(
                log_level="DEBUG",
                enable_file_logging=True,
                rotation="1 day"
            )
        """
        if cls._initialized:
            logger.warning("Logger already initialized. Skipping setup.")
            return
        
        # Set log directory
        if log_dir:
            cls._log_dir = Path(log_dir)
        cls._log_dir.mkdir(parents=True, exist_ok=True)
        
        # Remove default handler
        logger.remove()
        
        # Console handler (colored, formatted)
        if enable_console:
            console_format = (
                "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<level>{message}</level>"
            )
            
            logger.add(
                sys.stdout,
                format=console_format,
                level=log_level,
                colorize=True,
                backtrace=True,
                diagnose=True
            )
        
        # File handler - Standard logs (human-readable)
        if enable_file_logging:
            file_format = (
                "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
                "{name}:{function}:{line} | {message}"
            )
            
            logger.add(
                cls._log_dir / "app_{time:YYYY-MM-DD}.log",
                format=file_format,
                level=log_level,
                rotation=rotation,
                retention=retention,
                compression=compression,
                backtrace=True,
                diagnose=True
            )
            
            # Separate error log
            logger.add(
                cls._log_dir / "errors_{time:YYYY-MM-DD}.log",
                format=file_format,
                level="ERROR",
                rotation=rotation,
                retention=retention,
                compression=compression,
                backtrace=True,
                diagnose=True
            )
        
        # JSON handler - Structured logs for parsing/analysis
        if enable_json_logging:
            logger.add(
                cls._log_dir / "app_{time:YYYY-MM-DD}.json",
                format="{message}",
                level=log_level,
                rotation=rotation,
                retention=retention,
                compression=compression,
                serialize=True  # Output as JSON
            )
        
        cls._initialized = True
        logger.info(
            "Logger initialized",
            level=log_level,
            log_dir=str(cls._log_dir),
            file_logging=enable_file_logging,
            json_logging=enable_json_logging
        )
    
    @classmethod
    def get_log_dir(cls) -> Path:
        """Get the current log directory."""
        return cls._log_dir
    
    @classmethod
    def is_initialized(cls) -> bool:
        """Check if logger has been initialized."""
        return cls._initialized


def get_logger(name: str) -> {logger}:
    """
    Get a logger instance for a module.
    
    Args:
        name: Module name (use __name__)
    
    Returns:
        Logger instance
    
    Example:
        logger = get_logger(__name__)
        logger.info("Processing started")
    """
    # Initialize with defaults if not already done
    if not LoggerManager.is_initialized():
        LoggerManager.setup()
    
    return logger.bind(module=name)


def log_function_call(func):
    """
    Decorator to log function calls with arguments and execution time.
    
    Args:
        func: Function to decorate
    
    Example:
        @log_function_call
        def fetch_data(ticker: str):
            ...
    """
    from functools import wraps
    import time
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        func_logger = get_logger(func.__module__)
        
        # Log function entry
        func_logger.debug(
            f"Calling {func.__name__}",
            args=args,
            kwargs=kwargs
        )
        
        start_time = time.time()
        
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            
            # Log successful completion
            func_logger.debug(
                f"{func.__name__} completed",
                execution_time=f"{execution_time:.4f}s"
            )
            
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            
            # Log error
            func_logger.error(
                f"{func.__name__} failed",
                error=str(e),
                error_type=type(e).__name__,
                execution_time=f"{execution_time:.4f}s"
            )
            raise
    
    return wrapper


def log_execution_time(func):
    """
    Decorator to log only execution time (lighter than log_function_call).
    
    Example:
        @log_execution_time
        def heavy_computation():
            ...
    """
    from functools import wraps
    import time
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        execution_time = time.time() - start_time
        
        func_logger = get_logger(func.__module__)
        func_logger.info(
            f"{func.__name__} execution time: {execution_time:.4f}s"
        )
        
        return result
    
    return wrapper


class ProgressLogger:
    """
    Context manager for logging progress of long-running operations.
    
    Example:
        with ProgressLogger("Training model", total_steps=100) as progress:
            for i in range(100):
                # ... do work ...
                progress.update(i + 1, loss=0.5, accuracy=0.85)
    """
    
    def __init__(
        self,
        task_name: str,
        total_steps: Optional[int] = None,
        log_interval: int = 10
    ):
        """
        Args:
            task_name: Name of the task
            total_steps: Total number of steps (for percentage)
            log_interval: Log every N updates
        """
        self.task_name = task_name
        self.total_steps = total_steps
        self.log_interval = log_interval
        self.current_step = 0
        self.logger = get_logger("ProgressLogger")
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        self.logger.info(f"Started: {self.task_name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (datetime.now() - self.start_time).total_seconds()
        
        if exc_type is None:
            self.logger.info(
                f"Completed: {self.task_name}",
                total_steps=self.current_step,
                elapsed_time=f"{elapsed:.2f}s"
            )
        else:
            self.logger.error(
                f"Failed: {self.task_name}",
                error=str(exc_val),
                elapsed_time=f"{elapsed:.2f}s"
            )
    
    def update(self, step: int, **metrics):
        """
        Update progress.
        
        Args:
            step: Current step number
            **metrics: Additional metrics to log
        """
        self.current_step = step
        
        # Only log at intervals
        if step % self.log_interval == 0 or step == self.total_steps:
            log_data = {"step": step}
            
            if self.total_steps:
                percentage = (step / self.total_steps) * 100
                log_data["progress"] = f"{percentage:.1f}%"
            
            log_data.update(metrics)
            
            self.logger.info(f"Progress: {self.task_name}", **log_data)


# Initialize logger with sensible defaults when module is imported
# Can be reconfigured later with LoggerManager.setup()
LoggerManager.setup(
    log_level="INFO",
    enable_file_logging=True,
    enable_json_logging=False,
    enable_console=True
)


# Example usage and testing
if __name__ == "__main__":
    # Get logger for this module
    logger = get_logger(__name__)
    
    # Different log levels
    logger.debug("Debug message - verbose details")
    logger.info("Info message - general information")
    logger.warning("Warning message - something unusual")
    logger.error("Error message - something went wrong")
    
    # Structured logging with context
    logger.info(
        "Stock data fetched successfully",
        ticker="AAPL",
        records=1000,
        timeframe="2020-2024"
    )
    
    # Error with exception
    try:
        raise ValueError("Example error")
    except Exception as e:
        logger.exception("An error occurred while processing")
    
    # Using decorators
    @log_function_call
    def example_function(x: int, y: int):
        return x + y
    
    result = example_function(5, 10)
    
    # Progress logging
    with ProgressLogger("Training LSTM model", total_steps=100) as progress:
        for i in range(1, 101):
            # Simulate work
            import time
            time.sleep(0.01)
            
            if i % 20 == 0:
                progress.update(i, loss=1.0 - i/100, accuracy=i/100)
    
    logger.success("Logger demonstration complete! ✓")
    print(f"\nLogs saved to: {LoggerManager.get_log_dir()}")