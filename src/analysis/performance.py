"""
Performance Module
Evaluate and compare the performance of simulation models and ML components.

Answers three questions:
    1. How accurate are the simulated price distributions vs realised outcomes?
    2. How do different engines (GBM / Jump / Heston) compare?
    3. Did the ML ensemble improve predictions over the baseline?

This module produces the final performance report consumed by the
Streamlit dashboard and generate_report.py script.

Usage:
    from src.analysis.performance import PerformanceAnalyzer

    analyzer = PerformanceAnalyzer()
    report   = analyzer.full_report(clean_df, mc_engine, backtest_reports)
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.analysis.statistics import (
    log_returns,
    annualised_return,
    historical_volatility,
    rolling_volatility,
    tail_statistics,
    simulation_confidence_intervals,
)
from src.analysis.risk_metrics import RiskMetrics
from src.analysis.backtester import BacktestReport
from src.simulation.base_simulator import SimulationResult
from src.utils import get_logger

logger = get_logger(__name__)


class PerformanceAnalyzer:
    """
    Analyse and compare simulation model performance.

    Combines backtesting results with statistical tests to give a
    comprehensive picture of how well each engine captures real price
    dynamics, and whether the ML ensemble adds value over naive inputs.

    Attributes:
        risk: RiskMetrics instance
    """

    def __init__(self):
        self.risk = RiskMetrics()
        logger.info("PerformanceAnalyzer initialised")

    # ------------------------------------------------------------------
    # Primary entry points
    # ------------------------------------------------------------------

    def simulation_accuracy(
        self,
        result: SimulationResult,
        realised_prices: pd.Series,
    ) -> Dict[str, float]:
        """
        Measure how well a simulation matched the subsequent realised prices.

        Args:
            result:          SimulationResult from a past simulation run
            realised_prices: Actual prices over the same horizon

        Returns:
            Dict with coverage, calibration, and forecast accuracy metrics

        Example:
            accuracy = analyzer.simulation_accuracy(result, test_df['Close'])
        """
        ip = result.initial_price
        fp = result.final_prices
        realised_final = float(realised_prices.iloc[-1])

        # Coverage: did realised price fall inside intervals?
        coverage = {}
        for level in [0.50, 0.75, 0.95, 0.99]:
            tail = (1 - level) / 2
            lo = float(np.percentile(fp, tail * 100))
            hi = float(np.percentile(fp, (1 - tail) * 100))
            coverage[f"coverage_{level}"] = float(lo <= realised_final <= hi)

        # Point forecast error (median vs realised)
        median_forecast = result.median_final_price
        error = median_forecast - realised_final
        pct_error = error / realised_final

        # Rank of realised price in simulated distribution
        rank = float((fp <= realised_final).mean())   # should be ~Uniform[0,1]

        # Continuous Ranked Probability Score (CRPS) — proper scoring rule
        crps = self._crps(fp, realised_final)

        metrics = {
            **coverage,
            "median_forecast":  median_forecast,
            "realised_final":   realised_final,
            "forecast_error":   error,
            "forecast_pct_err": pct_error,
            "realised_rank":    rank,        # should be ~0.5 if well-calibrated
            "crps":             crps,        # lower is better
        }

        logger.info(
            "Simulation accuracy computed",
            coverage_95=f"{coverage.get('coverage_0.95', 'n/a')}",
            pct_err=f"{pct_error:.4f}",
        )
        return metrics

    def compare_engines(
        self,
        backtest_reports: Dict[str, BacktestReport],
    ) -> pd.DataFrame:
        """
        Build a comparison table across multiple engine backtest reports.

        Args:
            backtest_reports: Dict of model_type → BacktestReport
                              (output of Backtester.compare_models())

        Returns:
            pd.DataFrame with one row per engine and key metrics as columns

        Example:
            table = analyzer.compare_engines(reports)
            print(table.to_string())
        """
        rows = []
        for model_type, report in backtest_reports.items():
            s = report.summary()
            rows.append({
                "Model":              model_type.upper(),
                "Coverage 50%":       s["coverage_50%"],
                "Coverage 95%":       s["coverage_95%"],
                "VaR Breach Rate":    s["var_breach_rate"],
                "MAE":                s["MAE"],
                "RMSE":               s["RMSE"],
                "MAPE %":             s["MAPE_%"],
                "Direction Acc.":     s["direction_accuracy"],
                "Calibration Score":  s["calibration_score"],
            })

        df = pd.DataFrame(rows).set_index("Model")

        # Add a score column (lower is better for most metrics)
        df["Overall Score"] = self._compute_overall_score(df)
        df = df.sort_values("Overall Score")

        logger.info("Engine comparison table built", engines=list(df.index))
        return df

    def ensemble_vs_baseline(
        self,
        baseline_result: SimulationResult,
        ensemble_result: SimulationResult,
        realised_prices: pd.Series,
    ) -> Dict[str, Any]:
        """
        Compare ML ensemble simulation vs naive historical-parameter simulation.

        Args:
            baseline_result:  SimulationResult using historical vol/drift only
            ensemble_result:  SimulationResult using ML ensemble params
            realised_prices:  Actual prices over the same horizon

        Returns:
            Dict with per-model accuracy, improvement metrics, and winner

        Example:
            comparison = analyzer.ensemble_vs_baseline(
                baseline_result, ensemble_result, test_df['Close']
            )
            print(comparison['winner'])
        """
        baseline_acc = self.simulation_accuracy(baseline_result, realised_prices)
        ensemble_acc = self.simulation_accuracy(ensemble_result, realised_prices)

        # CRPS improvement (negative = ensemble is better)
        crps_improvement = ensemble_acc["crps"] - baseline_acc["crps"]
        coverage_improvement = (
            ensemble_acc["coverage_0.95"] - baseline_acc["coverage_0.95"]
        )

        winner = "ensemble" if crps_improvement < 0 else "baseline"

        result = {
            "baseline": baseline_acc,
            "ensemble": ensemble_acc,
            "crps_improvement":     crps_improvement,
            "coverage_improvement": coverage_improvement,
            "winner":               winner,
        }

        logger.info(
            "Ensemble vs baseline comparison",
            winner=winner,
            crps_delta=f"{crps_improvement:.6f}",
        )
        return result

    def rolling_performance(
        self,
        prices: pd.Series,
        window: int = 252,
    ) -> pd.DataFrame:
        """
        Compute rolling risk metrics over a sliding window.

        Useful for visualising how risk profile evolves over time.

        Args:
            prices: Historical price series
            window: Rolling window size in trading days

        Returns:
            pd.DataFrame with columns:
            rolling_vol, rolling_sharpe, rolling_sortino, rolling_max_dd

        Example:
            rolling = analyzer.rolling_performance(clean_df['Close'])
        """
        lr = log_returns(prices)

        # Rolling vol
        rv = rolling_volatility(prices, window=window)

        # Rolling Sharpe  (annualised)
        risk_free_daily = self.risk.risk_free_rate / 252
        excess = lr - risk_free_daily
        rolling_sharpe = (
            excess.rolling(window).mean()
            / excess.rolling(window).std()
            * np.sqrt(252)
        )

        # Rolling Sortino
        def _sortino_window(ret_window):
            excess_w = ret_window - risk_free_daily
            downside = ret_window[ret_window < 0]
            if len(downside) < 2:
                return np.nan
            dd_vol = np.sqrt((downside ** 2).mean())
            return float(excess_w.mean() / dd_vol * np.sqrt(252))

        rolling_sortino = lr.rolling(window).apply(_sortino_window, raw=False)

        # Rolling max drawdown
        def _max_dd_window(price_window):
            cummax = price_window.cummax()
            dd = (price_window - cummax) / cummax
            return float(dd.min())

        rolling_mdd = prices.rolling(window).apply(_max_dd_window, raw=False)

        df = pd.DataFrame({
            "rolling_vol":     rv,
            "rolling_sharpe":  rolling_sharpe,
            "rolling_sortino": rolling_sortino,
            "rolling_max_dd":  rolling_mdd,
        }).dropna()

        logger.info("Rolling performance computed", rows=len(df), window=window)
        return df

    def volatility_forecast_accuracy(
        self,
        predicted_vols: np.ndarray,
        realised_vols: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate LSTM / GARCH volatility forecast accuracy against
        realised rolling volatility.

        Args:
            predicted_vols: Array of predicted annualised volatilities
            realised_vols:  Array of realised annualised volatilities

        Returns:
            Dict with MAE, RMSE, MAPE, QLIKE, directional_accuracy

        Example:
            vol_acc = analyzer.volatility_forecast_accuracy(lstm_preds, realised)
        """
        n = min(len(predicted_vols), len(realised_vols))
        pred = predicted_vols[:n]
        real = realised_vols[:n]

        eps = 1e-10
        mae  = float(np.abs(pred - real).mean())
        rmse = float(np.sqrt(((pred - real) ** 2).mean()))
        mape = float((np.abs(pred - real) / (real + eps)).mean() * 100)

        # QLIKE: quasi-likelihood loss (Patton 2011)
        pred_var = pred ** 2
        real_var = real ** 2
        qlike = float(np.mean(real_var / (pred_var + eps) - np.log(real_var / (pred_var + eps)) - 1))

        # Directional accuracy on vol changes
        pred_dir = np.sign(np.diff(pred))
        real_dir = np.sign(np.diff(real))
        dir_acc  = float((pred_dir == real_dir).mean() * 100)

        metrics = {
            "MAE":                mae,
            "RMSE":               rmse,
            "MAPE":               mape,
            "QLIKE":              qlike,
            "directional_accuracy": dir_acc,
        }
        logger.info("Vol forecast accuracy", **{k: f"{v:.4f}" for k, v in metrics.items()})
        return metrics

    def full_report(
        self,
        data: pd.DataFrame,
        simulation_result: SimulationResult,
        backtest_reports: Optional[Dict[str, BacktestReport]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive performance report combining all analyses.

        Args:
            data:              Processed historical DataFrame
            simulation_result: Latest simulation result
            backtest_reports:  Optional engine comparison reports

        Returns:
            Dict with sections: 'historical', 'simulation', 'comparison'

        Example:
            report = analyzer.full_report(clean_df, result, bt_reports)
        """
        logger.info("Generating full performance report")

        # Historical section
        historical = self.risk.from_history(data["Close"])
        rolling    = self.rolling_performance(data["Close"])

        # Simulation section
        sim_metrics = self.risk.from_simulation(simulation_result)

        # Distribution section
        lr = log_returns(data["Close"])
        dist_stats = tail_statistics(lr.values)

        report = {
            "historical":    historical,
            "simulation":    sim_metrics,
            "distribution":  dist_stats,
            "rolling_tail": {
                "latest_vol":     float(rolling["rolling_vol"].iloc[-1]),
                "latest_sharpe":  float(rolling["rolling_sharpe"].iloc[-1]),
                "latest_sortino": float(rolling["rolling_sortino"].iloc[-1]),
                "latest_max_dd":  float(rolling["rolling_max_dd"].iloc[-1]),
            },
        }

        # Engine comparison section (optional)
        if backtest_reports:
            report["engine_comparison"] = self.compare_engines(
                backtest_reports
            ).to_dict()

        logger.success(
            "Full report generated",
            sections=list(report.keys()),
        )
        return report

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _crps(
        forecast_samples: np.ndarray,
        realised: float,
    ) -> float:
        """
        Continuous Ranked Probability Score (CRPS).

        CRPS = E|X - y| - 0.5 E|X - X'|
        where X, X' are independent draws from the forecast distribution.

        Lower CRPS = better calibrated distribution.

        Args:
            forecast_samples: Simulated terminal prices
            realised:         Actual terminal price

        Returns:
            float – CRPS (lower is better)
        """
        n = len(forecast_samples)
        # E|X - y|
        term1 = float(np.abs(forecast_samples - realised).mean())
        # 0.5 E|X - X'|  ≈ mean absolute difference of random pairs
        # Efficient approximation: sort and use sum formula
        sorted_samples = np.sort(forecast_samples)
        weights = 2 * np.arange(1, n + 1) - n - 1
        term2 = float(np.abs(weights * sorted_samples).sum()) / (n * n)
        return term1 - term2

    @staticmethod
    def _compute_overall_score(df: pd.DataFrame) -> pd.Series:
        """
        Compute a composite score across engine comparison metrics.

        Normalises each metric column to [0,1] and takes a weighted sum.
        Lower overall score = better performing engine.
        """
        weights = {
            "Coverage 95%":       -2.0,  # higher is better (negative weight)
            "VaR Breach Rate":     1.0,  # lower is better
            "MAE":                 1.5,
            "MAPE %":              1.5,
            "Calibration Score":   1.0,
            "Direction Acc.":     -1.0,  # higher is better
        }

        score = pd.Series(0.0, index=df.index)
        for col, w in weights.items():
            if col in df.columns:
                col_min = df[col].min()
                col_max = df[col].max()
                rng = col_max - col_min
                if rng > 1e-10:
                    normalised = (df[col] - col_min) / rng
                else:
                    normalised = pd.Series(0.0, index=df.index)
                score += w * normalised
        return score


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor
    from src.simulation.monte_carlo_engine import MonteCarloEngine
    from src.analysis.backtester import Backtester

    print("=" * 60)
    print("PerformanceAnalyzer – smoke test")
    print("=" * 60)

    fetcher   = StockDataFetcher()
    raw       = fetcher.fetch("AAPL", period="5y")
    processor = DataProcessor()
    clean     = processor.process(raw, "AAPL")

    train_df = clean.iloc[:-90]
    test_df  = clean.iloc[-90:]

    mc = MonteCarloEngine(seed=42)
    result = mc.simulate_from_data(
        train_df, model_type="gbm", n_simulations=10_000, n_days=90
    )

    analyzer = PerformanceAnalyzer()

    print("\n[1] Simulation accuracy:")
    acc = analyzer.simulation_accuracy(result, test_df["Close"])
    for k, v in acc.items():
        print(f"  {k:28s}: {round(v, 6) if isinstance(v, float) else v}")

    print("\n[2] Rolling performance (last 5 rows):")
    rolling = analyzer.rolling_performance(clean["Close"])
    print(rolling.tail())

    print("\n[3] Engine comparison via backtest:")
    bt = Backtester(n_simulations_per_window=2000)
    reports = bt.compare_models(clean, n_windows=5, n_days=30)
    table = analyzer.compare_engines(reports)
    print(table.to_string())

    print("\n[4] Full report sections:")
    full = analyzer.full_report(clean, result, reports)
    print(f"  Sections: {list(full.keys())}")
    print(f"  Sharpe (hist): {full['historical']['sharpe']:.4f}")
    print(f"  VaR 95% (sim): {full['simulation'].get('var_0.95', 'n/a')}")

    print("\n✓ PerformanceAnalyzer working correctly!")