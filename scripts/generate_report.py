"""
Generate Report Script
Produce a comprehensive analysis report combining historical stats,
Monte Carlo simulation results, risk metrics, and backtest validation.

Saves a structured JSON report + a human-readable text summary.

Run from the project root:
    python scripts/generate_report.py --ticker AAPL
    python scripts/generate_report.py --ticker AAPL --model jump --n-sims 20000
    python scripts/generate_report.py --ticker AAPL --compare-engines
    python scripts/generate_report.py --ticker AAPL --ensemble-model data/models/model_ensemble_v1.0_dir/

Output files:
    data/reports/<ticker>_report.json     full structured report
    data/reports/<ticker>_report.txt      human-readable text summary
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.data.data_fetcher import StockDataFetcher
from src.data.data_processor import DataProcessor
from src.analysis.risk_metrics import RiskMetrics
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
        description="Generate a comprehensive Monte Carlo analysis report.",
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
        choices=["1y", "2y", "3y", "5y", "10y"],
        help="Historical data lookback period",
    )
    data_group.add_argument(
        "--benchmark",
        type=str, default="SPY",
        help="Benchmark ticker for beta/alpha calculation",
    )

    # ── Simulation ────────────────────────────────────────────────────────
    sim_group = parser.add_argument_group("Simulation")
    sim_group.add_argument(
        "--model", "-m",
        type=str, default="gbm",
        choices=["gbm", "jump", "heston"],
        help="Primary simulation engine",
    )
    sim_group.add_argument(
        "--n-sims",
        type=int, default=10000,
        help="Number of Monte Carlo paths",
    )
    sim_group.add_argument(
        "--n-days",
        type=int, default=90,
        help="Forecast horizon in trading days",
    )
    sim_group.add_argument(
        "--compare-engines",
        action="store_true",
        help="Run all three engines and include comparison in report",
    )

    # ── Backtest ──────────────────────────────────────────────────────────
    bt_group = parser.add_argument_group("Backtest")
    bt_group.add_argument(
        "--backtest-windows",
        type=int, default=8,
        help="Number of walk-forward backtest windows",
    )
    bt_group.add_argument(
        "--backtest-days",
        type=int, default=30,
        help="Forecast horizon per backtest window",
    )
    bt_group.add_argument(
        "--skip-backtest",
        action="store_true",
        help="Skip backtest (faster report generation)",
    )

    # ── ML Ensemble ───────────────────────────────────────────────────────
    ens_group = parser.add_argument_group("Ensemble")
    ens_group.add_argument(
        "--ensemble-model",
        type=str, default=None,
        help="Path to saved ModelEnsemble directory (enables ML parameters)",
    )

    # ── Output ────────────────────────────────────────────────────────────
    out_group = parser.add_argument_group("Output")
    out_group.add_argument(
        "--output", "-o",
        type=str, default=None,
        help="Output directory (default: data/reports/)",
    )
    out_group.add_argument(
        "--no-save",
        action="store_true",
        help="Print report only, do not save files",
    )

    return parser


# ============================================================================
# Report generation pipeline
# ============================================================================

def run_report(args: argparse.Namespace) -> int:
    t_start = time.time()
    cfg     = get_config()

    print(f"\n{'='*60}")
    print(f"  Monte Carlo Stock Predictor — Report Generator")
    print(f"  Ticker    : {args.ticker}  |  Benchmark : {args.benchmark}")
    print(f"  Model     : {args.model.upper()}  |  Simulations : {args.n_sims:,}")
    print(f"  Horizon   : {args.n_days} trading days")
    print(f"{'='*60}\n")

    report: dict = {
        "metadata": {
            "ticker":       args.ticker,
            "benchmark":    args.benchmark,
            "generated_at": datetime.now().isoformat(),
            "period":       args.period,
            "model":        args.model,
            "n_simulations":args.n_sims,
            "n_days":       args.n_days,
        }
    }

    # ── 1. Fetch & process data ───────────────────────────────────────────
    print("[1/6] Fetching historical data…")
    try:
        fetcher = StockDataFetcher(
            cache_enabled=cfg.data.cache_data,
            cache_expiry_days=cfg.data.cache_expiry_days,
        )
        raw   = fetcher.fetch(args.ticker, period=args.period)
        stats = fetcher.calculate_basic_stats(raw)
        print(f"    ✓ {len(raw):,} rows  |  "
              f"{stats['start_date']} → {stats['end_date']}")

        # Benchmark data (best-effort)
        bm_prices: Optional[pd.Series] = None
        try:
            bm_raw    = fetcher.fetch(args.benchmark, period=args.period)
            bm_prices = DataProcessor().process(bm_raw)["Close"]
            print(f"    ✓ Benchmark ({args.benchmark}): {len(bm_raw):,} rows")
        except Exception as e:
            logger.warning(f"Benchmark fetch failed: {e}")
            print(f"    ⚠  Benchmark unavailable: {e}")
    except Exception as e:
        print(f"\n  ✗ Data fetch failed: {e}")
        return 1

    processor = DataProcessor()
    clean     = processor.process(raw, args.ticker)

    # ── 2. Historical risk metrics ────────────────────────────────────────
    print("\n[2/6] Computing historical risk metrics…")
    rm        = RiskMetrics()
    hist_m    = rm.from_history(clean["Close"], benchmark=bm_prices)
    report["historical"] = _serialise(hist_m)

    _print_section("Historical Metrics (selection)", {
        "Annualised Return": f"{hist_m['annualised_return']*100:+.2f}%",
        "Annualised Vol":    f"{hist_m['annualised_vol']*100:.2f}%",
        "Sharpe Ratio":      f"{hist_m['sharpe']:.4f}",
        "Sortino Ratio":     f"{hist_m['sortino']:.4f}",
        "Max Drawdown":      f"{hist_m['max_drawdown']*100:.2f}%",
        "Calmar Ratio":      f"{hist_m['calmar_ratio']:.4f}",
        **({
            "Beta":  f"{hist_m['beta']:.4f}",
            "Alpha": f"{hist_m['alpha']*100:+.2f}%",
        } if "beta" in hist_m else {}),
    })

    # ── 3. Monte Carlo simulation ─────────────────────────────────────────
    print("\n[3/6] Running Monte Carlo simulation…")
    mc = MonteCarloEngine(seed=42)

    # Optionally attach trained ensemble
    if args.ensemble_model:
        try:
            from src.models.model_ensemble import ModelEnsemble
            ensemble = ModelEnsemble()
            ensemble.load(args.ensemble_model)
            mc.attach_ensemble(ensemble)
            print(f"    ✓ Ensemble loaded from {args.ensemble_model}")
        except Exception as e:
            logger.warning(f"Ensemble load failed: {e}")
            print(f"    ⚠  Ensemble load failed: {e}")

    result = mc.simulate_from_data(
        clean,
        model_type=args.model,
        n_simulations=args.n_sims,
        n_days=args.n_days,
        use_ensemble=bool(args.ensemble_model),
    )

    sim_m = rm.from_simulation(result)
    report["simulation"] = _serialise(sim_m)
    report["simulation"]["summary"] = result.summary()

    _print_section("Simulation Results", {
        "Engine":         result.engine.upper(),
        "Initial Price":  f"${result.initial_price:,.2f}",
        "Mean Forecast":  f"${result.mean_final_price:,.2f}  "
                          f"({(result.mean_final_price/result.initial_price - 1)*100:+.2f}%)",
        "Median Forecast":f"${result.median_final_price:,.2f}",
        "5th Percentile": f"${float(np.percentile(result.final_prices, 5)):,.2f}",
        "95th Percentile":f"${float(np.percentile(result.final_prices, 95)):,.2f}",
        "95% VaR":        f"${sim_m.get('var_0.95', 0):,.2f}",
        "95% CVaR":       f"${sim_m.get('cvar_0.95', 0):,.2f}",
        "P(Profit)":      f"{sim_m.get('prob_of_profit', 0)*100:.1f}%",
        "Elapsed":        f"{result.elapsed_seconds:.2f}s",
    })

    # ── 4. Engine comparison (optional) ───────────────────────────────────
    if args.compare_engines:
        print("\n[4/6] Running engine comparison…")
        comparison = mc.compare_engines(
            clean,
            n_simulations=min(args.n_sims, 5000),
            n_days=args.n_days,
        )
        comp_summary = {
            model: res.summary()
            for model, res in comparison.items()
        }
        report["engine_comparison"] = _serialise(comp_summary)

        print(f"  {'Engine':12s}  {'Mean $':>10s}  {'VaR95 $':>10s}  "
              f"{'P(Profit)':>10s}  {'Time':>8s}")
        print(f"  {'-'*12}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*8}")
        for model, res in comparison.items():
            s = res.summary()
            print(f"  {model.upper():12s}  "
                  f"${s['mean_final']:>9.2f}  "
                  f"${s['var_95']:>9.2f}  "
                  f"{s['prob_of_profit']:>9.1%}  "
                  f"{s['elapsed_seconds']:>7.2f}s")
    else:
        print("\n[4/6] Engine comparison — skipped (use --compare-engines)")

    # ── 5. Backtest validation ─────────────────────────────────────────────
    if not args.skip_backtest:
        print(f"\n[5/6] Running walk-forward backtest "
              f"({args.backtest_windows} windows, {args.backtest_days}d)…")
        bt = Backtester(
            mc_engine=mc,
            n_simulations_per_window=min(args.n_sims, 3000),
        )
        try:
            bt_report = bt.run(
                data=clean,
                model_type=args.model,
                n_windows=args.backtest_windows,
                n_days=args.backtest_days,
            )
            report["backtest"] = bt_report.summary()

            s = bt_report.summary()
            _print_section("Backtest Validation", {
                "50% CI Coverage":    f"{s['coverage_50%']:.1%}  (ideal ≈ 50%)",
                "95% CI Coverage":    f"{s['coverage_95%']:.1%}  (ideal ≈ 95%)",
                "VaR Breach Rate":    f"{s['var_breach_rate']:.1%}  (ideal ≈  5%)",
                "Direction Accuracy": f"{s['direction_accuracy']:.1%}",
                "MAE":                f"{s['MAE']:.4f}",
                "MAPE":               f"{s['MAPE_%']:.2f}%",
                "Calibration Score":  f"{s['calibration_score']:.6f}",
            })
        except Exception as e:
            logger.warning(f"Backtest failed: {e}")
            print(f"    ⚠  Backtest failed: {e}")
    else:
        print("\n[5/6] Backtest — skipped (--skip-backtest)")

    # ── 6. Save report ────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    report["metadata"]["elapsed_seconds"] = round(elapsed, 2)

    if not args.no_save:
        print(f"\n[6/6] Saving report…")
        out_dir = Path(args.output) if args.output else PROJECT_ROOT / "data" / "reports"
        ensure_dir(out_dir)

        # JSON report
        json_path = out_dir / f"{args.ticker}_report.json"
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"    ✓ JSON report  → {json_path}")

        # Text summary
        txt_path  = out_dir / f"{args.ticker}_report.txt"
        with open(txt_path, "w") as f:
            f.write(_build_text_report(args, report, hist_m, sim_m, result))
        print(f"    ✓ Text summary → {txt_path}")
    else:
        print("\n[6/6] Save skipped (--no-save)")

    print(f"\n{'='*60}")
    print(f"  Report complete in {format_duration(elapsed)}")
    print(f"{'='*60}\n")
    return 0


# ============================================================================
# Report formatting helpers
# ============================================================================

def _print_section(title: str, data: dict) -> None:
    """Print a labelled key-value section to stdout."""
    print(f"\n    ┌─ {title}")
    for k, v in data.items():
        print(f"    │  {k:25s}: {v}")
    print(f"    └{'─'*40}")


def _build_text_report(args, report, hist_m, sim_m, result) -> str:
    """Build a full human-readable text report string."""
    sep  = "=" * 60
    sep2 = "-" * 60
    ts   = report["metadata"]["generated_at"]

    lines = [
        sep,
        f"  MONTE CARLO STOCK PREDICTOR — ANALYSIS REPORT",
        f"  Ticker : {args.ticker}  |  Generated : {ts[:19]}",
        sep,
        "",
        "HISTORICAL PERFORMANCE",
        sep2,
        f"  Period            : {args.period}",
        f"  Total Return      : {hist_m.get('total_return', 0)*100:+.2f}%",
        f"  Annualised Return : {hist_m.get('annualised_return', 0)*100:+.2f}%",
        f"  Annualised Vol    : {hist_m.get('annualised_vol', 0)*100:.2f}%",
        f"  Sharpe Ratio      : {hist_m.get('sharpe', 0):.4f}",
        f"  Sortino Ratio     : {hist_m.get('sortino', 0):.4f}",
        f"  Calmar Ratio      : {hist_m.get('calmar_ratio', 0):.4f}",
        f"  Max Drawdown      : {hist_m.get('max_drawdown', 0)*100:.2f}%",
        f"  Hist VaR (95%)    : {hist_m.get('hist_var_0.95', 0)*100:.2f}%",
        f"  Hist CVaR (95%)   : {hist_m.get('hist_cvar_0.95', 0)*100:.2f}%",
        "",
        "MONTE CARLO SIMULATION",
        sep2,
        f"  Engine            : {result.engine.upper()}",
        f"  Paths             : {result.n_simulations:,}",
        f"  Horizon           : {result.n_days} trading days",
        f"  Initial Price     : ${result.initial_price:,.2f}",
        f"  Mean Forecast     : ${result.mean_final_price:,.2f}  "
            f"({(result.mean_final_price/result.initial_price-1)*100:+.2f}%)",
        f"  Median Forecast   : ${result.median_final_price:,.2f}",
        f"  95% VaR           : ${sim_m.get('var_0.95', 0):,.2f}",
        f"  95% CVaR          : ${sim_m.get('cvar_0.95', 0):,.2f}",
        f"  P(Profit)         : {sim_m.get('prob_of_profit', 0)*100:.1f}%",
        f"  Skewness          : {sim_m.get('skewness', 0):.4f}",
        f"  Kurtosis          : {sim_m.get('kurtosis', 0):.4f}",
    ]

    if "backtest" in report:
        bt = report["backtest"]
        lines += [
            "",
            "BACKTEST VALIDATION",
            sep2,
            f"  95% CI Coverage   : {bt.get('coverage_95%', 0)*100:.1f}%  "
                f"(ideal ≈ 95%)",
            f"  VaR Breach Rate   : {bt.get('var_breach_rate', 0)*100:.1f}%  "
                f"(ideal ≈  5%)",
            f"  Direction Acc.    : {bt.get('direction_accuracy', 0)*100:.1f}%",
            f"  MAE               : {bt.get('MAE', 0):.4f}",
            f"  MAPE              : {bt.get('MAPE_%', 0):.2f}%",
        ]

    lines += [
        "",
        sep,
        "  DISCLAIMER: For educational and research purposes only.",
        "  Not financial advice. Past results do not guarantee future",
        "  performance. Monte Carlo simulations are probabilistic.",
        sep,
        "",
    ]
    return "\n".join(lines)


def _serialise(obj):
    """Recursively convert non-JSON-serialisable types (numpy, etc.)."""
    if isinstance(obj, dict):
        return {k: _serialise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialise(v) for v in obj]
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, bool):
        return obj
    return obj


# ============================================================================
# Entry point
# ============================================================================

def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()
    args.ticker    = args.ticker.upper().strip()
    args.benchmark = args.benchmark.upper().strip()
    sys.exit(run_report(args))


if __name__ == "__main__":
    main()