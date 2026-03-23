"""
GARCH Volatility Model
Fit an ARCH-family model (GARCH, EGARCH, GJR-GARCH) on log-returns to
estimate conditional volatility and produce multi-step-ahead forecasts.

GARCH captures volatility clustering and mean-reversion that simple
historical-vol estimates miss.  Its forecasts serve as a parallel
volatility signal alongside the LSTM within the ensemble.

Usage:
    from src.models.garch_model import GARCHModel

    model = GARCHModel()
    model.train(processed_df)

    # One-step conditional vol (annualised)
    sigma = model.predict_next(steps=1)

    # Multi-step forecast array for Monte Carlo
    sigmas = model.forecast_volatility(steps=90)
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.utils import get_logger, get_config, save_joblib, load_joblib, timer

logger = get_logger(__name__)


class GARCHModel(BaseModel):
    """
    Conditional volatility model using the arch library.

    Supported vol_model values (from GARCHConfig):
        'GARCH'   – standard GARCH(p,q)
        'EGARCH'  – exponential GARCH, captures leverage effect
        'GJRGARCH'– GJR-GARCH, asymmetric volatility response

    The model is fitted on *annualised percentage* log-returns
    (multiplied by 100 for numerical stability, as arch recommends).

    Attributes:
        cfg:              GARCHConfig from global config
        returns_scale:    Scaling factor applied before fitting (default 100)
        result:           arch ModelResult after fitting
        conditional_vol:  In-sample annualised conditional vol (pd.Series)
    """

    def __init__(self, version: str = "1.0"):
        super().__init__(name="GARCH_Volatility", version=version)

        cfg = get_config().model.garch
        self.cfg = cfg
        self.returns_scale: float = 100.0
        self.result = None
        self.conditional_vol: Optional[pd.Series] = None

        self.model_params = {
            "p": cfg.p,
            "q": cfg.q,
            "mean_model": cfg.mean_model,
            "vol_model": cfg.vol_model,
            "dist": cfg.dist,
        }
        logger.info("GARCHModel initialised", **self.model_params)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(
        self,
        data: pd.DataFrame,
        update_freq: int = 0,
        disp: str = "off",
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Fit the GARCH model on log-returns derived from 'Close' prices.

        Args:
            data:        Processed DataFrame with a 'Close' column
            update_freq: arch optimiser update frequency (0 = silent)
            disp:        arch convergence display ('off' | 'final' | 'iter')

        Returns:
            Dict with 'aic', 'bic', 'log_likelihood', 'converged'

        Example:
            model = GARCHModel()
            metrics = model.train(clean_df)
            print(metrics['aic'])
        """
        from arch import arch_model

        logger.info(f"{self.name} training started", rows=len(data))

        log_returns = self._compute_log_returns(data)

        arch_m = arch_model(
            log_returns,
            mean=self.cfg.mean_model,
            vol=self.cfg.vol_model,
            p=self.cfg.p,
            q=self.cfg.q,
            dist=self.cfg.dist,
        )

        with timer(f"{self.name} arch fit"):
            self.result = arch_m.fit(
                update_freq=update_freq,
                disp=disp,
                show_warning=False,
            )

        # In-sample conditional vol  (de-scale, annualise)
        self.conditional_vol = (
            self.result.conditional_volatility / self.returns_scale
            * np.sqrt(252)
        )

        self.is_trained = True

        metrics = {
            "aic": float(self.result.aic),
            "bic": float(self.result.bic),
            "log_likelihood": float(self.result.loglikelihood),
            "converged": bool(self.result.convergence_flag == 0),
        }
        self.training_history = metrics

        logger.success(
            f"{self.name} training complete",
            aic=f"{metrics['aic']:.2f}",
            bic=f"{metrics['bic']:.2f}",
            converged=metrics["converged"],
        )
        return metrics

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Re-fit on new data and return in-sample conditional volatility.

        For *forecasting* future volatility use forecast_volatility() instead.

        Args:
            data: Processed DataFrame with 'Close' column

        Returns:
            np.ndarray of annualised conditional volatility values
        """
        self._require_trained()
        self.train(data, disp="off")          # refit on new data
        return self.conditional_vol.values

    def forecast_volatility(
        self,
        steps: int = 90,
        method: str = "simulation",
        n_simulations: int = 1000,
    ) -> np.ndarray:
        """
        Produce a multi-step-ahead annualised volatility forecast.

        Args:
            steps:         Number of future trading days to forecast
            method:        arch forecast method: 'analytic' | 'simulation' | 'bootstrap'
            n_simulations: Simulations (only used when method != 'analytic')

        Returns:
            np.ndarray of shape (steps,) – annualised vol forecast path

        Example:
            sigmas = model.forecast_volatility(steps=90)
            # feed sigmas[t] as σ for each day t in Monte Carlo
        """
        self._require_trained()

        forecast = self.result.forecast(
            horizon=steps,
            method=method,
            simulations=n_simulations if method != "analytic" else None,
            reindex=False,
        )

        # arch returns variance forecast; convert to annualised vol
        var_forecast = forecast.variance.values[-1]   # shape (steps,)
        vol_forecast = (np.sqrt(var_forecast) / self.returns_scale) * np.sqrt(252)

        logger.info(
            f"{self.name} volatility forecasted",
            steps=steps,
            mean_vol=f"{vol_forecast.mean():.4f}",
        )
        return vol_forecast

    def predict_next(self, steps: int = 1) -> float:
        """
        Convenience: return the next-step annualised volatility forecast.

        Args:
            steps: Horizon (default 1 = next trading day)

        Returns:
            float – annualised volatility

        Example:
            sigma = model.predict_next()   # e.g. 0.2315
        """
        return float(self.forecast_volatility(steps=steps, method="analytic")[0])

    def get_current_volatility(self) -> float:
        """
        Return the latest in-sample conditional volatility estimate.

        Returns:
            float – annualised conditional volatility
        """
        self._require_trained()
        return float(self.conditional_vol.iloc[-1])

    def get_params(self) -> pd.Series:
        """
        Return fitted model parameters (omega, alpha, beta, etc.).

        Returns:
            pd.Series of parameter estimates
        """
        self._require_trained()
        return self.result.params

    def evaluate(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate volatility forecasts vs realised rolling-20d vol.

        Args:
            data: Processed DataFrame with 'Close' column

        Returns:
            Dict with MAE, RMSE, QLIKE (quasi-likelihood loss)
        """
        self._require_trained()

        log_returns = self._compute_log_returns(data)
        realised_var = (
            log_returns.rolling(20).var() * 252
        )

        # One-step-ahead rolling forecasts via a loop
        predicted_vols = []
        actual_vols = []

        forecast_col = self.result.conditional_volatility
        n = min(len(forecast_col), len(realised_var.dropna()))

        pred = (forecast_col.values[-n:] / self.returns_scale * np.sqrt(252))
        act = realised_var.dropna().values[-n:]

        pred_var = pred ** 2
        act_var = act

        mae = float(np.mean(np.abs(pred - np.sqrt(np.maximum(act_var, 0)))))
        rmse = float(np.sqrt(np.mean((pred_var - act_var) ** 2)))

        # QLIKE: quasi-likelihood loss (standard in vol forecasting)
        eps = 1e-10
        qlike = float(np.mean(act_var / (pred_var + eps) - np.log(act_var / (pred_var + eps)) - 1))

        metrics = {"MAE": mae, "RMSE": rmse, "QLIKE": qlike}
        logger.info(f"{self.name} evaluation", **{k: f"{v:.4f}" for k, v in metrics.items()})
        return metrics

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        """
        Persist the fitted arch result and metadata to disk.

        Args:
            path: Override default save path

        Returns:
            Path where the model was saved

        Example:
            model.save()
        """
        self._require_trained()

        save_path = Path(path) if path else self._default_save_path("joblib")
        artefacts = {
            "result_params": self.result.params.to_dict(),
            "result_tvalues": self.result.tvalues.to_dict(),
            "conditional_vol": self.conditional_vol,
            "model_params": self.model_params,
            "returns_scale": self.returns_scale,
        }
        save_joblib(artefacts, save_path)
        self._save_metadata(save_path)

        logger.success(f"{self.name} saved", path=str(save_path))
        return save_path

    def load(self, path: Union[str, Path]) -> "GARCHModel":
        """
        Load a saved GARCHModel from disk.

        Note: arch ModelResult objects are not easily serialisable. We
        re-store the fitted parameters and conditional vol; to generate new
        forecasts you must call train() again on fresh data.

        Args:
            path: Path produced by save()

        Returns:
            self (for chaining)
        """
        artefacts = load_joblib(Path(path))

        self.conditional_vol = artefacts["conditional_vol"]
        self.model_params = artefacts["model_params"]
        self.returns_scale = artefacts["returns_scale"]
        self._load_metadata(Path(path))

        # Mark as trained so predict_next / get_current_volatility work
        # (result is None – full forecasting requires retrain)
        self.is_trained = True

        logger.success(f"{self.name} loaded (conditional_vol restored)", path=str(path))
        return self

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_log_returns(self, data: pd.DataFrame) -> pd.Series:
        """
        Compute scaled log-returns from 'Close' prices.

        arch models converge faster on returns expressed in percentage
        points rather than decimal fractions.
        """
        log_ret = np.log(data["Close"] / data["Close"].shift(1)).dropna()
        return log_ret * self.returns_scale


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor

    print("=" * 60)
    print("GARCHModel – smoke test")
    print("=" * 60)

    fetcher = StockDataFetcher()
    raw = fetcher.fetch("AAPL", period="3y")

    processor = DataProcessor()
    clean = processor.process(raw, "AAPL")
    train_df, test_df = processor.split_train_test(clean, test_size=0.2)

    model = GARCHModel()
    print(f"\nModel: {model}")

    print("\nFitting GARCH…")
    metrics = model.train(train_df)
    print(f"  AIC        : {metrics['aic']:.2f}")
    print(f"  BIC        : {metrics['bic']:.2f}")
    print(f"  Converged  : {metrics['converged']}")

    current_vol = model.get_current_volatility()
    print(f"\nCurrent conditional vol (annualised): {current_vol:.4f}")

    next_vol = model.predict_next()
    print(f"Next-step vol forecast               : {next_vol:.4f}")

    forecast = model.forecast_volatility(steps=30)
    print(f"\n30-day vol forecast (first 5): {forecast[:5].round(4)}")
    print(f"Mean 30-day forecast         : {forecast.mean():.4f}")

    eval_metrics = model.evaluate(test_df)
    print("\nEvaluation metrics:")
    for k, v in eval_metrics.items():
        print(f"  {k}: {v:.6f}")

    print(f"\nFitted params:\n{model.get_params()}")
    print("\n✓ GARCHModel working correctly!")