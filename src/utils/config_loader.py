"""
Configuration Loader Module
Load and manage YAML configuration files with validation, environment variable substitution,
and type safety using Pydantic.

This module provides a centralized way to load all application configurations,
with support for environment-specific overrides and validation.

Usage:
    from src.utils.config_loader import ConfigLoader, get_config
    
    # Load all configs
    config = get_config()
    
    # Access specific configs
    print(config.model.lstm.lookback_period)
    print(config.simulation.monte_carlo.default_simulations)
    
    # Load single config file
    data_config = ConfigLoader.load('data_config.yaml')
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv
import re

from src.utils.logger import get_logger

# Load environment variables from .env file
load_dotenv()

logger = get_logger(__name__)


class LSTMConfig(BaseModel):
    """LSTM model configuration"""
    lookback_period: int = Field(60, ge=1, description="Number of days to look back")
    units: List[int] = Field([64, 32], description="LSTM layer sizes")
    dropout: float = Field(0.2, ge=0.0, le=1.0, description="Dropout rate")
    epochs: int = Field(100, ge=1, description="Training epochs")
    batch_size: int = Field(32, ge=1, description="Batch size")
    learning_rate: float = Field(0.001, gt=0.0, description="Learning rate")
    validation_split: float = Field(0.2, ge=0.0, le=1.0, description="Validation split")


class GARCHConfig(BaseModel):
    """GARCH model configuration"""
    p: int = Field(1, ge=0, description="GARCH order")
    q: int = Field(1, ge=0, description="ARCH order")
    mean_model: str = Field("Zero", description="Mean model type")
    vol_model: str = Field("GARCH", description="Volatility model")
    dist: str = Field("normal", description="Distribution assumption")


class XGBoostConfig(BaseModel):
    """XGBoost configuration"""
    n_estimators: int = Field(100, ge=1, description="Number of trees")
    max_depth: int = Field(5, ge=1, description="Maximum tree depth")
    learning_rate: float = Field(0.1, gt=0.0, description="Learning rate")
    subsample: float = Field(0.8, ge=0.0, le=1.0, description="Subsample ratio")
    colsample_bytree: float = Field(0.8, ge=0.0, le=1.0, description="Feature sampling")


class EnsembleConfig(BaseModel):
    """Ensemble weights configuration"""
    lstm_weight: float = Field(0.5, ge=0.0, le=1.0)
    garch_weight: float = Field(0.3, ge=0.0, le=1.0)
    historical_weight: float = Field(0.2, ge=0.0, le=1.0)
    
    @validator('historical_weight')
    def weights_sum_to_one(cls, v, values):
        """Ensure all weights sum to 1.0"""
        total = v + values.get('lstm_weight', 0) + values.get('garch_weight', 0)
        if not 0.99 <= total <= 1.01:  # Allow small floating point errors
            raise ValueError(f"Weights must sum to 1.0, got {total}")
        return v


class FeaturesConfig(BaseModel):
    """Feature engineering configuration"""
    technical_indicators: List[str] = Field(
        ['RSI', 'MACD', 'BB', 'SMA_20', 'SMA_50', 'EMA_12'],
        description="Technical indicators to calculate"
    )
    rolling_windows: List[int] = Field([5, 10, 20, 60], description="Rolling windows")


class TrainingConfig(BaseModel):
    """Training configuration"""
    test_size: float = Field(0.2, ge=0.0, le=1.0, description="Test set size")
    random_state: int = Field(42, description="Random seed")
    early_stopping_patience: int = Field(10, ge=1, description="Early stopping patience")


class ModelConfig(BaseModel):
    """Complete model configuration"""
    lstm: LSTMConfig = LSTMConfig()
    garch: GARCHConfig = GARCHConfig()
    xgboost: XGBoostConfig = XGBoostConfig()
    ensemble: EnsembleConfig = EnsembleConfig()
    features: FeaturesConfig = FeaturesConfig()
    training: TrainingConfig = TrainingConfig()


class MonteCarloConfig(BaseModel):
    """Monte Carlo simulation configuration"""
    default_simulations: int = Field(10000, ge=100, description="Default simulations")
    max_simulations: int = Field(50000, ge=100, description="Max simulations")
    min_simulations: int = Field(100, ge=1, description="Min simulations")
    default_days: int = Field(90, ge=1, description="Default forecast days")
    max_days: int = Field(365, ge=1, description="Max forecast days")
    parallel_processing: bool = Field(True, description="Use multiprocessing")
    n_jobs: int = Field(-1, description="CPU cores (-1 = all)")


class GBMConfig(BaseModel):
    """Geometric Brownian Motion configuration"""
    dt: float = Field(0.003968254, gt=0.0, description="Time step (1/252)")
    trading_days_per_year: int = Field(252, ge=1, description="Trading days/year")


class JumpDiffusionConfig(BaseModel):
    """Jump diffusion configuration"""
    enabled: bool = Field(True, description="Enable jump diffusion")
    jump_probability: float = Field(0.02, ge=0.0, le=1.0, description="Jump probability")
    jump_mean: float = Field(-0.05, description="Mean jump size")
    jump_std: float = Field(0.08, gt=0.0, description="Jump std dev")


class RegimeConfig(BaseModel):
    """Regime-specific configuration"""
    drift_multiplier: float = Field(1.0, description="Drift multiplier")
    volatility_multiplier: float = Field(1.0, gt=0.0, description="Volatility multiplier")


class RegimeSwitchingConfig(BaseModel):
    """Regime switching configuration"""
    enabled: bool = Field(True, description="Enable regime detection")
    bull_regime: RegimeConfig = RegimeConfig(drift_multiplier=1.2, volatility_multiplier=0.8)
    bear_regime: RegimeConfig = RegimeConfig(drift_multiplier=-0.5, volatility_multiplier=1.5)
    sideways_regime: RegimeConfig = RegimeConfig(drift_multiplier=0.2, volatility_multiplier=1.0)


class RiskMetricsConfig(BaseModel):
    """Risk metrics configuration"""
    confidence_levels: List[float] = Field([0.5, 0.75, 0.95, 0.99], description="Confidence intervals")
    var_confidence: float = Field(0.95, ge=0.0, le=1.0, description="VaR confidence")
    risk_free_rate: float = Field(0.045, ge=0.0, description="Risk-free rate")


class VisualizationConfig(BaseModel):
    """Visualization configuration"""
    max_paths_to_plot: int = Field(100, ge=1, description="Max paths to display")
    color_scheme: str = Field("blue", description="Color scheme")
    show_confidence_bands: bool = Field(True, description="Show confidence bands")
    percentiles: List[int] = Field([5, 25, 50, 75, 95], description="Percentiles for fan chart")


class SimulationConfig(BaseModel):
    """Complete simulation configuration"""
    monte_carlo: MonteCarloConfig = MonteCarloConfig()
    gbm: GBMConfig = GBMConfig()
    jump_diffusion: JumpDiffusionConfig = JumpDiffusionConfig()
    regime_switching: RegimeSwitchingConfig = RegimeSwitchingConfig()
    risk_metrics: RiskMetricsConfig = RiskMetricsConfig()
    visualization: VisualizationConfig = VisualizationConfig()


class DataConfig(BaseModel):
    """Data fetching and processing configuration"""
    default_period: str = Field("5y", description="Default data period")
    data_source: str = Field("yfinance", description="Data source")
    cache_data: bool = Field(True, description="Cache downloaded data")
    cache_expiry_days: int = Field(1, ge=0, description="Cache expiry in days")
    validate_data: bool = Field(True, description="Validate data quality")


class AppConfig(BaseModel):
    """Streamlit app configuration"""
    title: str = Field("Monte Carlo Stock Predictor", description="App title")
    page_icon: str = Field("📈", description="Page icon")
    layout: str = Field("wide", description="Page layout")
    default_ticker: str = Field("AAPL", description="Default stock ticker")


class Config(BaseModel):
    """Master configuration containing all sub-configurations"""
    model: ModelConfig = ModelConfig()
    simulation: SimulationConfig = SimulationConfig()
    data: DataConfig = DataConfig()
    app: AppConfig = AppConfig()


class ConfigLoader:
    """
    Configuration loader with YAML support, validation, and environment variables.
    """
    
    _config_cache: Dict[str, Any] = {}
    _config_dir = Path(__file__).parent.parent.parent / "configs"
    
    @classmethod
    def set_config_dir(cls, config_dir: Union[str, Path]) -> None:
        """Set custom config directory"""
        cls._config_dir = Path(config_dir)
        logger.info(f"Config directory set to: {cls._config_dir}")
    
    @classmethod
    def load_yaml(cls, filename: str, use_cache: bool = True) -> Dict[str, Any]:
        """
        Load a YAML configuration file.
        
        Args:
            filename: Name of YAML file (e.g., 'model_config.yaml')
            use_cache: Use cached version if available
        
        Returns:
            Dictionary containing configuration
        
        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML is malformed
        """
        # Check cache
        if use_cache and filename in cls._config_cache:
            logger.debug(f"Using cached config: {filename}")
            return cls._config_cache[filename]
        
        # Build file path
        filepath = cls._config_dir / filename
        
        if not filepath.exists():
            logger.error(f"Config file not found: {filepath}")
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        
        try:
            with open(filepath, 'r') as f:
                config_text = f.read()
            
            # Substitute environment variables
            config_text = cls._substitute_env_vars(config_text)
            
            # Parse YAML
            config = yaml.safe_load(config_text)
            
            # Cache it
            cls._config_cache[filename] = config
            
            logger.info(f"Loaded config: {filename}")
            return config
            
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML in {filename}: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading config {filename}: {e}")
            raise
    
    @classmethod
    def _substitute_env_vars(cls, text: str) -> str:
        """
        Replace ${VAR_NAME} with environment variable values.
        
        Example:
            api_key: ${API_KEY}  -> api_key: actual_key_value
        """
        pattern = r'\$\{([^}]+)\}'
        
        def replacer(match):
            var_name = match.group(1)
            # Check for default value: ${VAR_NAME:default}
            if ':' in var_name:
                var_name, default = var_name.split(':', 1)
            else:
                default = None
            
            value = os.getenv(var_name, default)
            
            if value is None:
                logger.warning(f"Environment variable not found: {var_name}")
                return match.group(0)  # Return original ${VAR}
            
            return value
        
        return re.sub(pattern, replacer, text)
    
    @classmethod
    def load_all(cls) -> Config:
        """
        Load all configuration files and return structured Config object.
        
        Returns:
            Config object with all configurations
        """
        try:
            # Load individual config files
            model_cfg = cls.load_yaml('model_config.yaml')
            simulation_cfg = cls.load_yaml('simulation_config.yaml')
            
            # Try to load optional configs
            try:
                data_cfg = cls.load_yaml('data_config.yaml')
            except FileNotFoundError:
                logger.warning("data_config.yaml not found, using defaults")
                data_cfg = {}
            
            try:
                app_cfg = cls.load_yaml('app_config.yaml')
            except FileNotFoundError:
                logger.warning("app_config.yaml not found, using defaults")
                app_cfg = {}
            
            # Construct Config object (Pydantic will validate)
            config = Config(
                model=ModelConfig(**model_cfg) if model_cfg else ModelConfig(),
                simulation=SimulationConfig(**simulation_cfg) if simulation_cfg else SimulationConfig(),
                data=DataConfig(**data_cfg) if data_cfg else DataConfig(),
                app=AppConfig(**app_cfg) if app_cfg else AppConfig()
            )
            
            logger.success("All configurations loaded and validated successfully")
            return config
            
        except Exception as e:
            logger.error(f"Error loading configurations: {e}")
            raise
    
    @classmethod
    def clear_cache(cls) -> None:
        """Clear the configuration cache"""
        cls._config_cache.clear()
        logger.info("Configuration cache cleared")
    
    @classmethod
    def reload(cls) -> Config:
        """Reload all configurations (clears cache first)"""
        cls.clear_cache()
        return cls.load_all()


# Global config instance (lazy loaded)
_global_config: Optional[Config] = None


def get_config(reload: bool = False) -> Config:
    """
    Get the global configuration object.
    
    Args:
        reload: Force reload from disk
    
    Returns:
        Config object
    
    Example:
        config = get_config()
        lookback = config.model.lstm.lookback_period
    """
    global _global_config
    
    if _global_config is None or reload:
        _global_config = ConfigLoader.load_all()
    
    return _global_config


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("Configuration Loader Test")
    print("=" * 60)
    
    # Load all configurations
    config = get_config()
    
    # Access model config
    print("\n📊 Model Configuration:")
    print(f"  LSTM Lookback: {config.model.lstm.lookback_period}")
    print(f"  LSTM Units: {config.model.lstm.units}")
    print(f"  GARCH Order: ({config.model.garch.p}, {config.model.garch.q})")
    print(f"  XGBoost Estimators: {config.model.xgboost.n_estimators}")
    
    # Access simulation config
    print("\n🎲 Simulation Configuration:")
    print(f"  Default Simulations: {config.simulation.monte_carlo.default_simulations:,}")
    print(f"  Default Days: {config.simulation.monte_carlo.default_days}")
    print(f"  Jump Diffusion: {config.simulation.jump_diffusion.enabled}")
    print(f"  Regime Switching: {config.simulation.regime_switching.enabled}")
    
    # Access risk metrics
    print("\n📈 Risk Metrics:")
    print(f"  Confidence Levels: {config.simulation.risk_metrics.confidence_levels}")
    print(f"  VaR Confidence: {config.simulation.risk_metrics.var_confidence}")
    print(f"  Risk-Free Rate: {config.simulation.risk_metrics.risk_free_rate:.1%}")
    
    # Access ensemble weights
    print("\n🔄 Ensemble Weights:")
    print(f"  LSTM: {config.model.ensemble.lstm_weight}")
    print(f"  GARCH: {config.model.ensemble.garch_weight}")
    print(f"  Historical: {config.model.ensemble.historical_weight}")
    
    print("\n✓ Configuration loaded and validated successfully!")
    print(f"\nConfig directory: {ConfigLoader._config_dir}")