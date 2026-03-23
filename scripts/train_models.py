"""
Train Models Script
Fetch stock data, engineer features, train all ML models
(LSTM, GARCH, XGBoost regime detector, and the full ensemble),
then save artefacts to disk.

Run from the project root:
    python scripts/train_models.py --ticker AAPL
    python scripts/train_models.py --ticker AAPL --period 5y --epochs 100
    python scripts/train_models.py --ticker AAPL --skip-lstm        # fast run
    python scripts/train_models.py --ticker MSFT --no-ensemble      # individual models only

Saved artefacts land in:
    data/models/lstm_volatility_v1.0_dir/
    data/models/garch_volatility_v1.0.joblib
    data/models/regime_detector_v1.0.joblib
    data/models/model_ensemble_v1.0_dir/
"""

import argparse
import sys
import time
from pathlib import Path

# ── ensure project root is on sys.path ──────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_fetcher import StockDataFetcher
from src.data.data_processor import DataProcessor
from src.models.lstm_volatility import LSTMVolatilityModel
from src.models.garch_model import GARCHModel
from src.models.regime_detector import RegimeDetector
from src.models.model_ensemble import ModelEnsemble
from src.utils import get_logger, get_config, format_duration

logger = get_logger(__name__)


# ============================================================================
# CLI argument parser
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train ML models for the Monte Carlo Stock Predictor.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Data ──────────────────────────────────────────────────────────────
    data_group = parser.add_argument_group("Data")
    data_group.add_argument(
        "--ticker", "-t",
        type=str, default="AAPL",
        help="Stock ticker symbol to train on",
    )
    data_group.add_argument(
        "--period", "-p",
        type=str, default="5y",
        choices=["1y", "2y", "3y", "5y", "10y"],
        help="Historical data lookback period",
    )

    # ── Model selection ───────────────────────────────────────────────────
    model_group = parser.add_argument_group("Model Selection")
    model_group.add_argument(
        "--skip-lstm",
        action="store_true",
        help="Skip LSTM training (much faster, uses GARCH + historical vol)",
    )
    model_group.add_argument(
        "--skip-garch",
        action="store_true",
        help="Skip GARCH training",
    )
    model_group.add_argument(
        "--skip-regime",
        action="store_true",
        help="Skip XGBoost regime detector training",
    )
    model_group.add_argument(
        "--no-ensemble",
        action="store_true",
        help="Train individual models only, skip ensemble packaging",
    )

    # ── LSTM overrides ────────────────────────────────────────────────────
    lstm_group = parser.add_argument_group("LSTM Overrides")
    lstm_group.add_argument(
        "--epochs",
        type=int, default=None,
        help="Override LSTM training epochs (default: from model_config.yaml)",
    )

    # ── Output ────────────────────────────────────────────────────────────
    out_group = parser.add_argument_group("Output")
    out_group.add_argument(
        "--save-dir",
        type=str, default=None,
        help="Override model save directory (default: data/models/)",
    )
    out_group.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-download data even if a cached copy exists",
    )

    return parser


# ============================================================================
# Core training pipeline
# ============================================================================

def run_training(args: argparse.Namespace) -> int:
    """
    Execute the full training pipeline.

    Returns:
        0 on success, 1 on failure
    """
    t_start = time.time()
    cfg = get_config()

    logger.info(
        "Training pipeline starting",
        ticker=args.ticker,
        period=args.period,
        skip_lstm=args.skip_lstm,
        skip_garch=args.skip_garch,
        skip_regime=args.skip_regime,
    )

    # ── 1. Fetch & process data ───────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Monte Carlo Stock Predictor — Model Training")
    print(f"  Ticker : {args.ticker}  |  Period : {args.period}")
    print(f"{'='*60}\n")

    print("[1/5] Fetching historical data…")
    try:
        fetcher = StockDataFetcher(
            cache_enabled=cfg.data.cache_data,
            cache_expiry_days=cfg.data.cache_expiry_days,
            validate_data=cfg.data.validate_data,
        )
        raw = fetcher.fetch(
            args.ticker,
            period=args.period,
            force_refresh=args.force_refresh,
        )
        stats = fetcher.calculate_basic_stats(raw)
        print(f"    ✓ {len(raw):,} rows  |  "
              f"{stats['start_date']} → {stats['end_date']}  |  "
              f"Total return: {stats['total_return']*100:+.2f}%")
    except Exception as e:
        logger.error(f"Data fetch failed: {e}")
        print(f"\n  ✗ Failed to fetch data for {args.ticker}: {e}")
        return 1

    print("\n[2/5] Processing data…")
    processor = DataProcessor()
    clean = processor.process(raw, args.ticker)
    train_df, test_df = processor.split_train_test(
        clean, test_size=cfg.model.training.test_size
    )
    print(f"    ✓ Train: {len(train_df):,} rows  |  Test: {len(test_df):,} rows")

    # ── 2. Train GARCH ────────────────────────────────────────────────────
    garch_model = None
    if not args.skip_garch:
        print("\n[3/5] Training GARCH volatility model…")
        try:
            garch_model = GARCHModel()
            metrics = garch_model.train(train_df)
            save_path = garch_model.save(
                Path(args.save_dir) / "garch_volatility_v1.0.joblib"
                if args.save_dir else None
            )
            print(f"    ✓ AIC={metrics['aic']:.2f}  "
                  f"BIC={metrics['bic']:.2f}  "
                  f"Converged={metrics['converged']}")
            print(f"    ✓ Saved → {save_path}")
        except Exception as e:
            logger.warning(f"GARCH training failed: {e}")
            print(f"    ⚠  GARCH failed: {e}")
    else:
        print("\n[3/5] GARCH — skipped")

    # ── 3. Train Regime Detector ──────────────────────────────────────────
    regime_model = None
    if not args.skip_regime:
        print("\n[4/5] Training XGBoost regime detector…")
        try:
            regime_model = RegimeDetector()
            metrics = regime_model.train(train_df)
            save_path = regime_model.save(
                Path(args.save_dir) / "regime_detector_v1.0.joblib"
                if args.save_dir else None
            )
            regime = regime_model.predict_current_regime(test_df)
            print(f"    ✓ Train accuracy={metrics['train_accuracy']:.4f}  "
                  f"CV={metrics['cv_accuracy']:.4f}±{metrics['cv_std']:.4f}")
            print(f"    ✓ Current regime: {regime.upper()}")
            print(f"    ✓ Saved → {save_path}")

            # Top 5 features
            importance = regime_model.get_feature_importance()
            print(f"    ✓ Top features: "
                  f"{', '.join(importance.head(5).index.tolist())}")
        except Exception as e:
            logger.warning(f"Regime detector training failed: {e}")
            print(f"    ⚠  Regime detector failed: {e}")
    else:
        print("\n[4/5] Regime Detector — skipped")

    # ── 4. Train LSTM ─────────────────────────────────────────────────────
    lstm_model = None
    if not args.skip_lstm:
        print("\n[4/5] Training LSTM volatility model…")
        print("    (this may take several minutes depending on epochs)")
        try:
            lstm_model = LSTMVolatilityModel()
            history = lstm_model.train(
                train_df,
                epochs=args.epochs,
                verbose=1,
            )
            save_path = lstm_model.save(
                Path(args.save_dir) if args.save_dir else None
            )
            eval_metrics = lstm_model.evaluate(test_df)
            print(f"    ✓ Epochs run : {history['epochs_run']}")
            print(f"    ✓ Best val loss: {history['best_val_loss']:.6f}")
            print(f"    ✓ MAE={eval_metrics['MAE']:.4f}  "
                  f"RMSE={eval_metrics['RMSE']:.4f}  "
                  f"Dir.acc={eval_metrics['Directional_Accuracy']:.2f}%")
            print(f"    ✓ Saved → {save_path}")
        except Exception as e:
            logger.warning(f"LSTM training failed: {e}")
            print(f"    ⚠  LSTM failed: {e}")
    else:
        print("\n[4/5] LSTM — skipped (use --skip-lstm to re-enable)")

    # ── 5. Train & save Ensemble ──────────────────────────────────────────
    if not args.no_ensemble:
        print("\n[5/5] Packaging Model Ensemble…")
        try:
            ensemble = ModelEnsemble()

            # Re-use already-trained sub-models if available
            if lstm_model and lstm_model.is_trained:
                ensemble.lstm_model = lstm_model
                ensemble.trained_models["lstm"] = True
            if garch_model and garch_model.is_trained:
                ensemble.garch_model = garch_model
                ensemble.trained_models["garch"] = True
            if regime_model and regime_model.is_trained:
                ensemble.regime_model = regime_model
                ensemble.trained_models["regime"] = True

            # Train any sub-models that weren't trained individually
            train_lstm_now   = not ensemble.trained_models["lstm"]   and not args.skip_lstm
            train_garch_now  = not ensemble.trained_models["garch"]  and not args.skip_garch
            train_regime_now = not ensemble.trained_models["regime"] and not args.skip_regime

            if train_lstm_now or train_garch_now or train_regime_now:
                ensemble.train(
                    train_df,
                    train_lstm=train_lstm_now,
                    train_garch=train_garch_now,
                    train_regime=train_regime_now,
                    lstm_epochs=args.epochs,
                )

            ensemble.is_trained = True
            save_path = ensemble.save(
                Path(args.save_dir) if args.save_dir else None
            )

            # Quick simulation test with the trained ensemble
            from src.simulation.monte_carlo_engine import MonteCarloEngine
            mc = MonteCarloEngine(seed=42)
            mc.attach_ensemble(ensemble)
            params = ensemble.get_simulation_params(test_df)
            print(f"    ✓ Ensemble vol  : {params.volatility:.4f}")
            print(f"    ✓ Ensemble drift: {params.drift:.4f}")
            print(f"    ✓ Regime        : {params.regime.upper()}")
            print(f"    ✓ Saved → {save_path}")
        except Exception as e:
            logger.error(f"Ensemble packaging failed: {e}")
            print(f"    ✗ Ensemble failed: {e}")
    else:
        print("\n[5/5] Ensemble — skipped (--no-ensemble)")

    # ── Summary ────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  Training complete in {format_duration(elapsed)}")
    print(f"  Models saved to: {args.save_dir or 'data/models/'}")
    print(f"{'='*60}\n")

    return 0


# ============================================================================
# Entry point
# ============================================================================

def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()
    args.ticker = args.ticker.upper().strip()
    sys.exit(run_training(args))


if __name__ == "__main__":
    main()