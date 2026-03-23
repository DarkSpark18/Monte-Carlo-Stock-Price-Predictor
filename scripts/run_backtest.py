"""
Run Backtest Script
Execute walk-forward backtesting to validate Monte Carlo simulation
accuracy against historical price data.

Tests how well simulated distributions cover actual future prices,
computes VaR breach rates, directional accuracy, and CRPS calibration.

Run from the project root:
    python scripts/run_backtest.py --ticker AAPL
    python scripts/run_backtest.py --ticker AAPL --model jump --windows 20
    python scripts/run_backtest.py --ticker AAPL --compare-all
    python scripts/run_backtest.py --ticker MSFT --n-days 60 --output results/

Results are saved to:
    data/backtest/<ticker>_<model>_backtest.csv    (window-level data)
    data/backtest/<ticker>_backtest_summary.json   (aggregate metrics)
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data.data_fetcher import StockDataFetcher
from src.data.data_processor import DataProcessor
from src.analysis.backtester import Backtester
from src.analysis.performance import PerformanceAnalyzer
from src.simulation.monte_carlo_engine import MonteCarloEngine
from src.utils import get_logger, get_config, ensure_dir, format_duration

logger = get_logger(__name__)


# ============================================================================
# CLI argument parser
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Walk-forward backtest for Monte Carlo simulation engines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Data ──────────────────────────────────────────────────────────────
    data_group = parser.add_argument_group("Data")
    data_group.add_argument(
        "--ticker", "-t",
        type=str, default="AAPL",
        help="Stock ticker symbol",
    )
    data_group.add_argument(
        "--period", "-p",
        type=str, default="5y",
        choices=["2y", "3y", "5y", "10y"],
        help="Historical data period (need enough for walk-forward windows)",
    )
    data_group.add_argument(
        "--start",
        type=str, default=None,
        help="Start date override (YYYY-MM-DD)",
    )

    # ── Backtest settings ─────────────────────────────────────────────────
    bt_group = parser.add_argument_group("Backtest Settings")
    bt_group.add_argument(
        "--model", "-m",
        type=str, default="gbm",
        choices=["gbm", "jump", "heston"],
        help="Simulation engine to backtest",
    )
    bt_group.add_argument(
        "--compare-all",
        action="store_true",
        help="Run backtest for all three engines and compare",
    )
    bt_group.add_argument(
        "--windows", "-w",
        type=int, default=10,
        help="Number of walk-forward windows",
    )
    bt_group.add_argument(
        "--n-days", "-d",
        type=int, default=30,
        help="Forecast horizon per window (trading days)",
    )
    bt_group.add_argument(
        "--min-train",
        type=int, default=252,
        help="Minimum training rows before first window",
    )
    bt_group.add_argument(
        "--n-sims",
        type=int, default=5000,
        help="Monte Carlo paths per backtest window",
    )

    # ── Output ────────────────────────────────────────────────────────────
    out_group = parser.add_argument_group("Output")
    out_group.add_argument(
        "--output", "-o",
        type=str, default=None,
        help="Directory to save results (default: data/backtest/)",
    )
    out_group.add_argument(
        "--no-save",
        action="store_true",
        help="Print results only, do not save to disk",
    )

    return parser


# ============================================================================
# Core backtest runner
# ============================================================================

def run_backtest(args: argparse.Namespace) -> int:
    t_start = time.time()
    cfg     = get_config()

    print(f"\n{'='*60}")
    print(f"  Monte Carlo Stock Predictor — Backtesting")
    print(f"  Ticker  : {args.ticker}  |  Period : {args.period}")
    print(f"  Model   : {'ALL' if args.compare_all else args.model.upper()}  |  "
          f"Windows : {args.windows}  |  Horizon : {args.n_days}d")
    print(f"{'='*60}\n")

    # ── 1. Fetch & process ────────────────────────────────────────────────
    print("[1/4] Fetching historical data…")
    try:
        fetcher = StockDataFetcher(
            cache_enabled=cfg.data.cache_data,
            cache_expiry_days=cfg.data.cache_expiry_days,
        )
        fetch_kwargs = {"period": args.period}
        if args.start:
            import datetime
            fetch_kwargs = {
                "start": args.start,
                "end":   datetime.date.today().isoformat(),
            }
        raw = fetcher.fetch(args.ticker, **fetch_kwargs)
        print(f"    ✓ {len(raw):,} rows fetched")
    except Exception as e:
        print(f"\n  ✗ Data fetch failed: {e}")
        return 1

    print("[2/4] Processing data…")
    processor = DataProcessor()
    clean     = processor.process(raw, args.ticker)
    print(f"    ✓ {len(clean):,} rows after processing")

    # ── 2. Run backtest(s) ────────────────────────────────────────────────
    mc = MonteCarloEngine(seed=42)
    bt = Backtester(
        mc_engine=mc,
        n_simulations_per_window=args.n_sims,
    )

    models_to_run = ["gbm", "jump", "heston"] if args.compare_all else [args.model]
    reports = {}

    print(f"\n[3/4] Running backtest{'s' if len(models_to_run) > 1 else ''}…")
    for model in models_to_run:
        print(f"\n  → {model.upper()} engine ({args.windows} windows, {args.n_days}d horizon)…")
        try:
            report = bt.run(
                data=clean,
                model_type=model,
                n_windows=args.windows,
                n_days=args.n_days,
                min_train_size=args.min_train,
            )
            reports[model] = report
            _print_report_summary(report)
        except Exception as e:
            logger.error(f"Backtest failed for {model}: {e}")
            print(f"    ✗ {model} backtest failed: {e}")

    if not reports:
        print("\n  ✗ All backtests failed.")
        return 1

    # ── 3. Engine comparison (if multi-model) ─────────────────────────────
    if args.compare_all and len(reports) > 1:
        print(f"\n[4/4] Engine comparison…\n")
        analyzer = PerformanceAnalyzer()
        table = analyzer.compare_engines(reports)
        print(table.to_string())

    # ── 4. Save results ───────────────────────────────────────────────────
    if not args.no_save:
        print(f"\n[4/4] Saving results…")
        out_dir = Path(args.output) if args.output else PROJECT_ROOT / "data" / "backtest"
        ensure_dir(out_dir)

        all_summaries = {}
        for model, report in reports.items():
            # Window-level CSV
            df = report.to_dataframe()
            csv_path = out_dir / f"{args.ticker}_{model}_backtest.csv"
            df.to_csv(csv_path, index=False)
            print(f"    ✓ {csv_path}")

            # Aggregate JSON
            all_summaries[model] = report.summary()

        summary_path = out_dir / f"{args.ticker}_backtest_summary.json"
        with open(summary_path, "w") as f:
            json.dump(all_summaries, f, indent=2)
        print(f"    ✓ {summary_path}")
    else:
        print("\n[4/4] Save skipped (--no-save)")

    # ── Summary ────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  Backtest complete in {format_duration(elapsed)}")
    print(f"{'='*60}\n")
    return 0


# ============================================================================
# Display helpers
# ============================================================================

def _print_report_summary(report) -> None:
    """Pretty-print a BacktestReport summary to stdout."""
    s = report.summary()
    ideal_cov  = s["ideal_coverage_95%"]
    ideal_var  = s["ideal_var_breach"]

    cov_mark  = "✓" if abs(s["coverage_95%"]   - ideal_cov) < 0.10 else "⚠"
    var_mark  = "✓" if abs(s["var_breach_rate"] - ideal_var) < 0.05 else "⚠"
    dir_mark  = "✓" if s["direction_accuracy"] >= 0.50 else "⚠"

    print(f"    {cov_mark} 50% CI coverage   : "
          f"{s['coverage_50%']:.1%}  (ideal ≈ 50%)")
    print(f"    {cov_mark} 95% CI coverage   : "
          f"{s['coverage_95%']:.1%}  (ideal ≈ 95%)")
    print(f"    {var_mark} VaR breach rate   : "
          f"{s['var_breach_rate']:.1%}  (ideal ≈  5%)")
    print(f"    {dir_mark} Direction accuracy: "
          f"{s['direction_accuracy']:.1%}")
    print(f"       MAE              : {s['MAE']:.4f}")
    print(f"       MAPE             : {s['MAPE_%']:.2f}%")
    print(f"       Calibration score: {s['calibration_score']:.6f}")


# ============================================================================
# Entry point
# ============================================================================

def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()
    args.ticker = args.ticker.upper().strip()
    sys.exit(run_backtest(args))


if __name__ == "__main__":
    main()