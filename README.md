
# Monte Carlo Stock Price Predictor 📈🎲

An advanced Monte Carlo simulation framework for stock price prediction with machine learning-enhanced volatility modeling and multiple stochastic processes.

## 🌟 Features

- **Multiple Stochastic Models**: GBM, Jump Diffusion, Heston Stochastic Volatility
- **ML-Enhanced Volatility**: LSTM and GARCH models for dynamic volatility prediction
- **Market Regime Detection**: XGBoost-based regime classifier
- **Comprehensive Risk Metrics**: VaR, CVaR, Sharpe Ratio, Maximum Drawdown
- **Backtesting Framework**: Validate predictions against historical data
- **Interactive Dashboard**: Streamlit-based web application
- **Modular Architecture**: Easy to extend and customize

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/monte-carlo-stock-predictor.git
cd monte-carlo-stock-predictor

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## 🚀 Quick Start

```python
from src.data.data_fetcher import StockDataFetcher
from src.simulation.monte_carlo_engine import MonteCarloEngine

# Fetch stock data
fetcher = StockDataFetcher()
data = fetcher.fetch('AAPL', start_date='2020-01-01')

# Run Monte Carlo simulation
engine = MonteCarloEngine()
results = engine.simulate(
    initial_price=data['Close'][-1],
    num_simulations=10000,
    num_days=252,
    model_type='gbm'
)

# Analyze results
print(f"Expected Price: ${results.mean_price:.2f}")
print(f"95% VaR: ${results.var_95:.2f}")
```

## 🎯 Usage

### Run Streamlit App
```bash
streamlit run app.py
```

### Train Models
```bash
python scripts/train_models.py --ticker AAPL
```

### Run Backtesting
```bash
python scripts/run_backtest.py --ticker AAPL --start 2020-01-01
```

## 📊 Project Structure

See full structure in the repository. Key components:
- `src/data/`: Data fetching and preprocessing
- `src/models/`: ML models for volatility and regime detection
- `src/simulation/`: Monte Carlo simulation engines
- `src/analysis/`: Risk metrics and backtesting
- `src/visualization/`: Plotting and dashboard components

## 🧮 Methodology

### Geometric Brownian Motion (GBM)
```
dS = μS dt + σS dW
```

### Jump Diffusion Model
```
dS = μS dt + σS dW + S dJ
```

### Heston Stochastic Volatility
```
dS = μS dt + √V S dW₁
dV = κ(θ - V)dt + ξ√V dW₂
```

## 📈 Risk Metrics

- **Value at Risk (VaR)**: Maximum expected loss at given confidence level
- **Conditional VaR (CVaR)**: Expected loss beyond VaR threshold
- **Sharpe Ratio**: Risk-adjusted return metric
- **Maximum Drawdown**: Largest peak-to-trough decline

## 🧪 Testing

```bash
pytest tests/ -v --cov=src
```

## 📝 License

MIT License - see LICENSE file

## ⚠️ Disclaimer

This software is for educational and research purposes only. It should not be used as the sole basis for investment decisions. Past performance and simulations do not guarantee future results.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or feedback, please open an issue on GitHub.