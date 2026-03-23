"""
Analysis Package
Statistical analysis, risk metrics, backtesting, and performance evaluation.

Modules
-------
statistics          – Pure functions: returns, volatility, drawdowns,
                      distribution tests, autocorrelation, CRPS
risk_metrics        – RiskMetrics class: VaR, CVaR, Sharpe, Sortino,
                      Omega, Calmar, beta, alpha, information ratio
backtester          – Backtester class: walk-forward coverage/calibration
                      tests; BacktestReport and BacktestWindow dataclasses
performance         – PerformanceAnalyzer: engine comparison table,
                      ensemble vs baseline, rolling metrics, full report

Typical usage:

    from src.analysis import RiskMetrics, Backtester, PerformanceAnalyzer

    # Risk metrics from a simulation
    rm = RiskMetrics()
    metrics = rm.from_simulation(result)

    # Walk-forward backtest
    bt = Backtester()
    report = bt.run(clean_df, model_type='gbm', n_windows=10, n_days=30)

    # Full performance report
    analyzer = PerformanceAnalyzer()
    full = analyzer.full_report(clean_df, result, {'gbm': report})
"""

from src.analysis.statistics import (
    log_returns,
    simple_returns,
    cumulative_return,
    annualised_return,
    rolling_volatility,
    historical_volatility,
    parkinson_volatility,
    compute_drawdowns,
    maximum_drawdown,
    drawdown_duration,
    calmar_ratio,
    tail_statistics,
    jarque_bera_test,
    autocorrelation,
    rolling_correlation,
    beta,
    simulation_confidence_intervals,
    path_statistics,
)

from src.analysis.risk_metrics import RiskMetrics

from src.analysis.backtester import (
    Backtester,
    BacktestReport,
    BacktestWindow,
)

from src.analysis.performance import PerformanceAnalyzer

__all__ = [
    # Statistics functions
    "log_returns",
    "simple_returns",
    "cumulative_return",
    "annualised_return",
    "rolling_volatility",
    "historical_volatility",
    "parkinson_volatility",
    "compute_drawdowns",
    "maximum_drawdown",
    "drawdown_duration",
    "calmar_ratio",
    "tail_statistics",
    "jarque_bera_test",
    "autocorrelation",
    "rolling_correlation",
    "beta",
    "simulation_confidence_intervals",
    "path_statistics",
    # Risk metrics
    "RiskMetrics",
    # Backtester
    "Backtester",
    "BacktestReport",
    "BacktestWindow",
    # Performance
    "PerformanceAnalyzer",
]