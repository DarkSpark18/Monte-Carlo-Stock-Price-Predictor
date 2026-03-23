"""
Backtester Module
Walk-forward backtesting framework that validates Monte Carlo simulation
accuracy against historical price data.

Rather than testing a trading strategy, this backtester answers:
    "How well did our simulation *predict the distribution* of future prices?"

It uses two complementary approaches:
    1. Coverage test  – did realised prices fall within predicted intervals?
    2. Calibration    – were predicted probabilities well-calibrated?

Usage:
    from src.analysis.backtester import Backtester

    bt = Backtester()
    report = bt.run(
        data=clean_df,
        engine=mc_engine,
        n_windows=10,
        n_days=30,
    )
    print(report.summary())
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.analysis.statistics import log_returns, historical_volatility
from src.analysis.risk_metrics import RiskMetrics
from src.simulation.monte_carlo_engine import MonteCarloEngine
from src.simulation.base_simulator import SimulationResult
from src.utils import get_logger, get_config, timer

logger = get_logger(__name__)


@dataclass
class BacktestWindow:
    """
    Result for a single walk-forward window.

    Attributes:
        window_id:      Sequential window index
        train_start:    Start of training period
        train_end:      End of training period (= simulation start)
        test_end:       End of test / realisation period
        initial_price:  Price at train_end (simulation start)
        realised_price: Actual price at test_end
        realised_return: Actual return over the horizon
        simulation:     SimulationResult for this window
        in_ci_50:       Realised price fell inside 50% CI
        in_ci_95:       Realised price fell inside 95% CI
        var_breach:     Realised loss exceeded 95% VaR
        predicted_proba_profit: Simulation-derived P(profit)
    """
    window_id:             int
    train_start:           pd.Timestamp
    train_end:             pd.Timestamp
    test_end:              pd.Timestamp
    initial_price:         float
    realised_price:        float
    realised_return:       float
    simulation:            SimulationResult
    in_ci_50:              bool
    in_ci_95:              bool
    var_breach:            bool
    predicted_proba_profit: float


@dataclass
class BacktestReport:
    """
    Aggregated results across all walk-forward windows.

    Attributes:
        windows:         List of individual BacktestWindow results
        model_type:      Engine used (gbm / jump / heston)
        n_windows:       Number of walk-forward windows
        n_days:          Forecast horizon used
        coverage_50:     Fraction of windows where realised price was in 50% CI
        coverage_95:     Fraction of windows where realised price was in 95% CI
        var_breach_rate: Fraction of windows with a VaR breach
        mae:             Mean absolute error of median forecast vs realised
        rmse:            Root mean squared error
        mape:            Mean absolute percentage error
        calibration:     Brier-score-like probability calibration metric
        direction_accuracy: Fraction of windows where direction was correct
    """
    windows:            List[BacktestWindow]
    model_type:         str
    n_windows:          int
    n_days:             int
    coverage_50:        float
    coverage_95:        float
    var_breach_rate:    float
    mae:                float
    rmse:               float
    mape:               float
    calibration:        float
    direction_accuracy: float
    extra_metrics:      Dict[str, float] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        """Return a compact summary dict suitable for display."""
        return {
            "model_type":         self.model_type,
            "n_windows":          self.n_windows,
            "n_days":             self.n_days,
            "coverage_50%":       round(self.coverage_50,        4),
            "coverage_95%":       round(self.coverage_95,        4),
            "ideal_coverage_50%": 0.50,
            "ideal_coverage_95%": 0.95,
            "var_breach_rate":    round(self.var_breach_rate,    4),
            "ideal_var_breach":   0.05,
            "MAE":                round(self.mae,                4),
            "RMSE":               round(self.rmse,               4),
            "MAPE_%":             round(self.mape * 100,         4),
            "direction_accuracy": round(self.direction_accuracy, 4),
            "calibration_score":  round(self.calibration,        6),
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Convert window results to a DataFrame for plotting."""
        rows = []
        for w in self.windows:
            sim = w.simulation
            rows.append({
                "window_id":        w.window_id,
                "train_end":        w.train_end,
                "test_end":         w.test_end,
                "initial_price":    w.initial_price,
                "realised_price":   w.realised_price,
                "realised_return":  w.realised_return,
                "median_forecast":  sim.median_final_price,
                "p5_forecast":      sim.percentiles["p5"][-1],
                "p95_forecast":     sim.percentiles["p95"][-1],
                "in_ci_50":         w.in_ci_50,
                "in_ci_95":         w.in_ci_95,
                "var_breach":       w.var_breach,
                "prob_profit":      w.predicted_proba_profit,
                "realised_profit":  w.realised_return > 0,
            })
        return pd.DataFrame(rows)


class Backtester:
    """
    Walk-forward backtesting framework.

    Each walk-forward window:
        1. Trains (or updates) the simulation parameters on data[:train_end]
        2. Runs a Monte Carlo simulation from train_end for n_days
        3. Compares the simulated distribution to the actual realised price
           at train_end + n_days

    This answers: "Was the predicted price distribution well-calibrated?"

    Attributes:
        mc_engine:  MonteCarloEngine used for all simulations
        risk:       RiskMetrics for per-window metric computation
        n_sims:     Simulations per window (lower than production for speed)
    """

    def __init__(
        self,
        mc_engine: Optional[MonteCarloEngine] = None,
        n_simulations_per_window: int = 5000,
    ):
        """
        Args:
            mc_engine:                  Optional pre-configured engine
                                        (default: new MonteCarloEngine)
            n_simulations_per_window:   Paths per backtest window
                                        (5k is enough for calibration)

        Example:
            bt = Backtester(n_simulations_per_window=5000)
        """
        self.mc_engine = mc_engine or MonteCarloEngine(seed=42)
        self.risk      = RiskMetrics()
        self.n_sims    = n_simulations_per_window

        logger.info(
            "Backtester initialised",
            n_simulations_per_window=n_simulations_per_window,
        )

    # ------------------------------------------------------------------
    # Primary entry point
    # ------------------------------------------------------------------

    def run(
        self,
        data: pd.DataFrame,
        model_type: str = "gbm",
        n_windows: int = 10,
        n_days: int = 30,
        min_train_size: int = 252,
    ) -> BacktestReport:
        """
        Execute a full walk-forward backtest.

        Args:
            data:           Processed DataFrame from DataProcessor.process()
            model_type:     Engine to use: 'gbm' | 'jump' | 'heston'
            n_windows:      Number of walk-forward windows
            n_days:         Forecast horizon per window (trading days)
            min_train_size: Minimum training rows before first window

        Returns:
            BacktestReport with per-window and aggregate statistics

        Example:
            report = bt.run(clean_df, model_type='gbm', n_windows=10, n_days=30)
            print(report.summary())
        """
        logger.info(
            "Backtest starting",
            model_type=model_type,
            n_windows=n_windows,
            n_days=n_days,
            total_rows=len(data),
        )

        windows_results: List[BacktestWindow] = []
        window_indices = self._build_window_indices(
            data, n_windows, n_days, min_train_size
        )

        for i, (train_end_idx, test_end_idx) in enumerate(window_indices):
            try:
                window = self._run_single_window(
                    data=data,
                    window_id=i,
                    train_end_idx=train_end_idx,
                    test_end_idx=test_end_idx,
                    model_type=model_type,
                    n_days=n_days,
                )
                windows_results.append(window)
                logger.info(
                    f"Window {i+1}/{n_windows} complete",
                    realised_return=f"{window.realised_return:.4f}",
                    in_ci_95=window.in_ci_95,
                )
            except Exception as e:
                logger.warning(f"Window {i} failed: {e}")

        if not windows_results:
            raise RuntimeError("All backtest windows failed.")

        report = self._build_report(windows_results, model_type, n_days)

        logger.success(
            "Backtest complete",
            n_windows=len(windows_results),
            coverage_95=f"{report.coverage_95:.4f}",
            mae=f"{report.mae:.4f}",
        )
        return report

    def compare_models(
        self,
        data: pd.DataFrame,
        n_windows: int = 10,
        n_days: int = 30,
        models: Optional[List[str]] = None,
    ) -> Dict[str, BacktestReport]:
        """
        Run the backtest across multiple model types and return reports
        for side-by-side comparison.

        Args:
            data:     Processed DataFrame
            n_windows: Windows per model
            n_days:   Horizon per window
            models:   List of model types (default: all three)

        Returns:
            Dict mapping model_type → BacktestReport

        Example:
            reports = bt.compare_models(clean_df, n_windows=8)
            for name, r in reports.items():
                print(name, r.summary())
        """
        models = models or ["gbm", "jump", "heston"]
        reports: Dict[str, BacktestReport] = {}

        for model in models:
            logger.info(f"Backtesting model: {model}")
            try:
                with timer(f"Backtest {model}"):
                    reports[model] = self.run(
                        data, model_type=model,
                        n_windows=n_windows, n_days=n_days
                    )
            except Exception as e:
                logger.warning(f"Backtest for {model} failed: {e}")

        return reports

    # ------------------------------------------------------------------
    # Window helpers
    # ------------------------------------------------------------------

    def _build_window_indices(
        self,
        data: pd.DataFrame,
        n_windows: int,
        n_days: int,
        min_train_size: int,
    ) -> List[Tuple[int, int]]:
        """
        Generate (train_end_idx, test_end_idx) pairs evenly spaced
        across the available data.
        """
        total = len(data)
        max_train_end = total - n_days - 1

        if max_train_end <= min_train_size:
            raise ValueError(
                f"Not enough data for {n_windows} windows with "
                f"min_train_size={min_train_size} and n_days={n_days}. "
                f"Available rows: {total}"
            )

        train_ends = np.linspace(
            min_train_size, max_train_end, n_windows, dtype=int
        )
        return [(int(te), int(te) + n_days) for te in train_ends]

    def _run_single_window(
        self,
        data: pd.DataFrame,
        window_id: int,
        train_end_idx: int,
        test_end_idx: int,
        model_type: str,
        n_days: int,
    ) -> BacktestWindow:
        """Execute simulation and realisation comparison for one window."""

        train_data  = data.iloc[:train_end_idx]
        test_price  = float(data["Close"].iloc[test_end_idx])
        initial_price = float(train_data["Close"].iloc[-1])
        realised_return = (test_price - initial_price) / initial_price

        # Run simulation
        simulation = self.mc_engine.simulate_from_data(
            data=train_data,
            model_type=model_type,
            n_simulations=self.n_sims,
            n_days=n_days,
            use_ensemble=False,     # historical params only in backtest
        )

        # Coverage checks
        fp = simulation.final_prices
        p25  = float(np.percentile(fp, 25))
        p75  = float(np.percentile(fp, 75))
        p2_5 = float(np.percentile(fp, 2.5))
        p97_5= float(np.percentile(fp, 97.5))

        in_ci_50 = p25  <= test_price <= p75
        in_ci_95 = p2_5 <= test_price <= p97_5

        # VaR breach: realised loss > 95% VaR
        var_95 = self.risk.value_at_risk(fp, initial_price, 0.95)
        var_breach = (initial_price - test_price) > var_95

        return BacktestWindow(
            window_id=window_id,
            train_start=data.index[0],
            train_end=data.index[train_end_idx - 1],
            test_end=data.index[min(test_end_idx, len(data) - 1)],
            initial_price=initial_price,
            realised_price=test_price,
            realised_return=realised_return,
            simulation=simulation,
            in_ci_50=in_ci_50,
            in_ci_95=in_ci_95,
            var_breach=var_breach,
            predicted_proba_profit=simulation.probability_of_profit(),
        )

    # ------------------------------------------------------------------
    # Report aggregation
    # ------------------------------------------------------------------

    def _build_report(
        self,
        windows: List[BacktestWindow],
        model_type: str,
        n_days: int,
    ) -> BacktestReport:
        """Aggregate per-window results into a BacktestReport."""

        n = len(windows)

        # Coverage
        coverage_50 = float(sum(w.in_ci_50 for w in windows) / n)
        coverage_95 = float(sum(w.in_ci_95 for w in windows) / n)
        var_breach  = float(sum(w.var_breach for w in windows) / n)

        # Point forecast accuracy (median forecast vs realised)
        realised  = np.array([w.realised_price       for w in windows])
        forecasts = np.array([w.simulation.median_final_price for w in windows])
        initials  = np.array([w.initial_price         for w in windows])

        errors = forecasts - realised
        mae    = float(np.abs(errors).mean())
        rmse   = float(np.sqrt((errors ** 2).mean()))
        mape   = float((np.abs(errors / realised)).mean())

        # Directional accuracy
        pred_dir = np.sign(forecasts - initials)
        act_dir  = np.sign(realised  - initials)
        dir_acc  = float((pred_dir == act_dir).mean())

        # Probability calibration (Brier-like score)
        # Did P(profit) predict actual profitability?
        pred_proba = np.array([w.predicted_proba_profit for w in windows])
        actual_bin = (realised > initials).astype(float)
        calibration = float(np.mean((pred_proba - actual_bin) ** 2))

        return BacktestReport(
            windows=windows,
            model_type=model_type,
            n_windows=n,
            n_days=n_days,
            coverage_50=coverage_50,
            coverage_95=coverage_95,
            var_breach_rate=var_breach,
            mae=mae,
            rmse=rmse,
            mape=mape,
            calibration=calibration,
            direction_accuracy=dir_acc,
        )


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor

    print("=" * 60)
    print("Backtester – smoke test")
    print("=" * 60)

    fetcher   = StockDataFetcher()
    raw       = fetcher.fetch("AAPL", period="5y")
    processor = DataProcessor()
    clean     = processor.process(raw, "AAPL")

    bt = Backtester(n_simulations_per_window=3000)

    print("\n[1] Single model backtest (GBM, 8 windows, 30 days)…")
    report = bt.run(clean, model_type="gbm", n_windows=8, n_days=30)
    print("\nSummary:")
    for k, v in report.summary().items():
        print(f"  {k:28s}: {v}")

    print("\n[2] Model comparison…")
    reports = bt.compare_models(clean, n_windows=5, n_days=30)
    print("\n  Coverage @ 95% CI:")
    for name, r in reports.items():
        s = r.summary()
        print(f"  {name:12s}  coverage={s['coverage_95%']:.4f}  "
              f"MAE={s['MAE']:.4f}  dir_acc={s['direction_accuracy']:.4f}")

    print("\n[3] Window DataFrame:")
    df = report.to_dataframe()
    print(df[["window_id", "realised_return",
              "in_ci_95", "var_breach", "prob_profit"]].to_string())

    print("\n✓ Backtester working correctly!")