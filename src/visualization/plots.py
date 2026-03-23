"""
Plots Module
Ready-to-render composite figures that combine multiple ChartBuilder
primitives into the multi-panel views used in the Streamlit dashboard.

Each function assembles a self-contained figure for one dashboard section.
The Streamlit app calls these functions directly — no chart construction
logic lives in app.py.

Usage:
    from src.visualization.plots import (
        simulation_overview_figure,
        risk_dashboard_figure,
        backtest_figure,
        model_performance_figure,
    )

    fig = simulation_overview_figure(result, clean_df, ticker='AAPL')
    st.plotly_chart(fig, use_container_width=True)
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.visualization.chart_builder import ChartBuilder, PALETTE, _LAYOUT_DEFAULTS
from src.simulation.base_simulator import SimulationResult
from src.analysis.backtester import BacktestReport
from src.analysis.performance import PerformanceAnalyzer
from src.utils import get_logger

logger = get_logger(__name__)

_cb = ChartBuilder()   # shared instance — stateless, safe to reuse


# ============================================================================
# 1. Simulation overview  (main dashboard tab)
# ============================================================================

def simulation_overview_figure(
    result: SimulationResult,
    historical: pd.DataFrame,
    ticker: str = "",
    show_paths: int = 100,
) -> go.Figure:
    """
    3-panel simulation overview figure:
        Row 1 (tall) : Fan chart — historical + simulated bands
        Row 2 left   : Terminal price histogram with VaR lines
        Row 2 right  : Return distribution (simulated)

    Args:
        result:     SimulationResult
        historical: Processed historical DataFrame
        ticker:     Stock symbol
        show_paths: Sample paths to overlay

    Returns:
        go.Figure  (height ~750px)

    Example:
        fig = simulation_overview_figure(result, clean_df, 'AAPL')
        st.plotly_chart(fig, use_container_width=True)
    """
    fig = make_subplots(
        rows=2, cols=2,
        row_heights=[0.60, 0.40],
        subplot_titles=[
            f"{ticker} Monte Carlo Fan Chart ({result.engine.upper()} · "
            f"{result.n_simulations:,} paths · {result.n_days}d)",
            "Terminal Price Distribution",
            "Simulated Return Distribution",
        ],
        specs=[[{"colspan": 2}, None],
               [{"colspan": 1}, {"colspan": 1}]],
        vertical_spacing=0.10,
        horizontal_spacing=0.06,
    )

    # ── Fan chart (row 1) ────────────────────────────────────────────────
    fan = _cb.simulation_fan_chart(result, historical, ticker, show_paths)
    for trace in fan.data:
        fig.add_trace(trace, row=1, col=1)

    # ── Terminal histogram (row 2, left) ─────────────────────────────────
    hist_fig = _cb.terminal_distribution(result, ticker)
    for trace in hist_fig.data:
        fig.add_trace(trace, row=2, col=1)

    # VaR vlines on row 2 subplot
    var95  = result.var(0.95)
    cvar95 = result.cvar(0.95)
    for x_val, color, label in [
        (result.initial_price - var95,  PALETTE["warning"], "VaR 95%"),
        (result.initial_price - cvar95, PALETTE["danger"],  "CVaR 95%"),
        (result.initial_price,          PALETTE["success"], "Entry"),
    ]:
        fig.add_vline(x=x_val, line_color=color, line_dash="dash",
                      line_width=1.5, row=2, col=1)

    # ── Return distribution (row 2, right) ───────────────────────────────
    from src.analysis.statistics import log_returns as _lr
    hist_ret = _lr(historical["Close"]).values
    ret_fig = _cb.return_distribution(result.returns, hist_ret)
    for trace in ret_fig.data:
        fig.add_trace(trace, row=2, col=2)

    # ── Layout ────────────────────────────────────────────────────────────
    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        height=750,
        title=dict(
            text=f"{ticker}  Monte Carlo Simulation Overview",
            font=dict(size=16, color="#E6EDF3"),
            x=0.01,
        ),
        showlegend=False,
        xaxis_rangeslider_visible=False,
    )
    _style_all_axes(fig)
    return fig


# ============================================================================
# 2. Risk dashboard  (risk metrics tab)
# ============================================================================

def risk_dashboard_figure(
    hist_metrics: Dict,
    sim_metrics: Dict,
    prices: pd.Series,
    result: SimulationResult,
) -> go.Figure:
    """
    4-panel risk metrics dashboard:
        Row 1 left   : Risk metrics horizontal bar
        Row 1 right  : Drawdown underwater curve
        Row 2 left   : VaR / CVaR at multiple confidence levels
        Row 2 right  : Probability distribution of terminal return

    Args:
        hist_metrics: Dict from RiskMetrics.from_history()
        sim_metrics:  Dict from RiskMetrics.from_simulation()
        prices:       Historical price series
        result:       SimulationResult

    Returns:
        go.Figure  (height ~700px)
    """
    from src.analysis.statistics import compute_drawdowns

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Risk / Performance Metrics",
            "Drawdown History",
            "VaR & CVaR at Confidence Levels",
            "Simulated Terminal Return (%)",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    # ── Risk metrics bar (row 1, left) ───────────────────────────────────
    bar_fig = _cb.risk_metrics_bar(hist_metrics)
    for trace in bar_fig.data:
        fig.add_trace(trace, row=1, col=1)

    # ── Drawdown curve (row 1, right) ─────────────────────────────────────
    dd = compute_drawdowns(prices) * 100
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.values,
        mode="lines", name="Drawdown",
        line=dict(color=PALETTE["danger"], width=1.2),
        fill="tozeroy", fillcolor="rgba(255,68,68,0.15)",
        showlegend=False,
    ), row=1, col=2)

    # ── VaR / CVaR levels bar (row 2, left) ──────────────────────────────
    confidence_levels = [0.50, 0.75, 0.95, 0.99]
    var_vals  = [sim_metrics.get(f"var_{c}",  0) for c in confidence_levels]
    cvar_vals = [sim_metrics.get(f"cvar_{c}", 0) for c in confidence_levels]
    level_labels = [f"{int(c*100)}%" for c in confidence_levels]

    fig.add_trace(go.Bar(
        x=level_labels, y=var_vals,
        name="VaR",
        marker_color=PALETTE["warning"],
        opacity=0.85,
    ), row=2, col=1)
    fig.add_trace(go.Bar(
        x=level_labels, y=cvar_vals,
        name="CVaR",
        marker_color=PALETTE["danger"],
        opacity=0.85,
    ), row=2, col=1)

    # ── Terminal return histogram (row 2, right) ──────────────────────────
    terminal_returns = result.returns * 100
    fig.add_trace(go.Histogram(
        x=terminal_returns,
        nbinsx=60,
        name="Return distribution",
        marker=dict(color=PALETTE["primary"], opacity=0.7),
        showlegend=False,
    ), row=2, col=2)
    fig.add_vline(x=0, line_color=PALETTE["neutral"],
                  line_dash="dot", line_width=1, row=2, col=2)

    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        height=700,
        title=dict(
            text="Risk Dashboard",
            font=dict(size=16, color="#E6EDF3"),
            x=0.01,
        ),
        barmode="group",
        showlegend=True,
    )
    _style_all_axes(fig)
    return fig


# ============================================================================
# 3. Backtest results  (backtest tab)
# ============================================================================

def backtest_figure(
    report: BacktestReport,
    comparison_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """
    3-panel backtest overview:
        Row 1 (full): Forecast vs realised scatter (coverage chart)
        Row 2 left  : Coverage at 50%/95% CI bar
        Row 2 right : Engine comparison bar (if comparison_df provided)

    Args:
        report:        BacktestReport from Backtester.run()
        comparison_df: Optional engine comparison DataFrame

    Returns:
        go.Figure  (height ~650px)
    """
    cols = 2
    fig = make_subplots(
        rows=2, cols=cols,
        row_heights=[0.55, 0.45],
        subplot_titles=[
            f"Forecast vs Realised  —  {report.model_type.upper()}  "
            f"({report.coverage_95*100:.1f}% in 95% CI)",
            "",
            "CI Coverage",
            "Engine Comparison" if comparison_df is not None else "",
        ],
        specs=[[{"colspan": 2}, None],
               [{}, {}]],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    # ── Coverage scatter (row 1) ──────────────────────────────────────────
    cov_fig = _cb.backtest_coverage(report)
    for trace in cov_fig.data:
        fig.add_trace(trace, row=1, col=1)

    # ── Coverage bar (row 2, left) ────────────────────────────────────────
    labels   = ["50% CI", "95% CI", "VaR Breach"]
    actual   = [report.coverage_50, report.coverage_95, report.var_breach_rate]
    ideal    = [0.50, 0.95, 0.05]
    colors_a = [PALETTE["primary"],   PALETTE["primary"],   PALETTE["danger"]]
    colors_i = [PALETTE["neutral"],   PALETTE["neutral"],   PALETTE["neutral"]]

    fig.add_trace(go.Bar(
        x=labels, y=actual, name="Actual",
        marker_color=colors_a, opacity=0.85,
    ), row=2, col=1)
    fig.add_trace(go.Bar(
        x=labels, y=ideal, name="Ideal",
        marker_color=colors_i, opacity=0.40,
    ), row=2, col=1)

    # ── Engine comparison (row 2, right) ─────────────────────────────────
    if comparison_df is not None:
        comp_fig = _cb.engine_comparison_bar(comparison_df)
        for trace in comp_fig.data:
            fig.add_trace(trace, row=2, col=2)

    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        height=650,
        title=dict(
            text="Backtest Validation Report",
            font=dict(size=16, color="#E6EDF3"),
            x=0.01,
        ),
        barmode="group",
        showlegend=True,
    )
    _style_all_axes(fig)
    return fig


# ============================================================================
# 4. Model performance  (model tab)
# ============================================================================

def model_performance_figure(
    data: pd.DataFrame,
    predicted_vols: Optional[np.ndarray] = None,
    ticker: str = "",
) -> go.Figure:
    """
    3-panel model performance view:
        Row 1 (full): Volatility — realised vs predicted
        Row 2 left  : Rolling Sharpe ratio
        Row 2 right : Drawdown history

    Args:
        data:           Processed DataFrame
        predicted_vols: Optional array of ML-predicted vols
        ticker:         Stock symbol

    Returns:
        go.Figure  (height ~650px)
    """
    from src.analysis.statistics import (
        rolling_volatility, log_returns, compute_drawdowns
    )

    fig = make_subplots(
        rows=2, cols=2,
        row_heights=[0.55, 0.45],
        subplot_titles=[
            f"{ticker} Realised vs Predicted Volatility",
            "",
            "Rolling Sharpe (252d)",
            "Drawdown",
        ],
        specs=[[{"colspan": 2}, None],
               [{}, {}]],
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    # ── Volatility panel (row 1) ──────────────────────────────────────────
    vol_fig = _cb.volatility_chart(data, predicted_vols, ticker)
    for trace in vol_fig.data:
        fig.add_trace(trace, row=1, col=1)

    # ── Rolling Sharpe (row 2, left) ──────────────────────────────────────
    lr = log_returns(data["Close"])
    excess = lr - (0.045 / 252)
    rolling_sh = (
        excess.rolling(252).mean()
        / excess.rolling(252).std()
        * np.sqrt(252)
    ).dropna()

    colors = [
        PALETTE["success"] if v >= 0 else PALETTE["danger"]
        for v in rolling_sh.values
    ]
    fig.add_trace(go.Bar(
        x=rolling_sh.index,
        y=rolling_sh.values,
        name="Rolling Sharpe",
        marker_color=colors,
        showlegend=False,
    ), row=2, col=1)
    fig.add_hline(y=0, line_color=PALETTE["neutral"],
                  line_dash="dot", line_width=1, row=2, col=1)

    # ── Drawdown (row 2, right) ───────────────────────────────────────────
    dd = compute_drawdowns(data["Close"]) * 100
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.values,
        mode="lines", name="Drawdown",
        line=dict(color=PALETTE["danger"], width=1.2),
        fill="tozeroy", fillcolor="rgba(255,68,68,0.15)",
        showlegend=False,
    ), row=2, col=2)

    fig.update_layout(
        **_LAYOUT_DEFAULTS,
        height=650,
        title=dict(
            text=f"{ticker}  Model Performance",
            font=dict(size=16, color="#E6EDF3"),
            x=0.01,
        ),
        showlegend=True,
    )
    _style_all_axes(fig)
    return fig


# ============================================================================
# 5. Sensitivity analysis heatmap
# ============================================================================

def sensitivity_heatmap(
    sensitivity_results: Dict[str, SimulationResult],
    metric: str = "var_95",
    title: str = "Sensitivity Analysis",
) -> go.Figure:
    """
    Visualise sensitivity analysis results as a heatmap or bar chart.

    Args:
        sensitivity_results: Dict from MonteCarloEngine.run_sensitivity_analysis()
        metric:              Which metric to plot ('var_95', 'mean_final', etc.)
        title:               Chart title

    Returns:
        go.Figure
    """
    labels, values = [], []
    for label, res in sensitivity_results.items():
        labels.append(label.replace("vol_", "σ="))
        s = res.summary()
        val = s.get(metric, s.get("var_95", 0))
        values.append(val)

    colors = [
        PALETTE["success"] if v < np.median(values) else PALETTE["danger"]
        for v in values
    ]

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=[f"{v:.2f}" for v in values],
        textposition="outside",
        name=metric,
    ))

    _cb._apply_layout(fig, title=title,
                      xaxis_title="Volatility Scenario",
                      yaxis_title=metric.replace("_", " ").title())
    return fig


# ============================================================================
# Helper
# ============================================================================

def _style_all_axes(fig: go.Figure) -> None:
    """Apply consistent axis styling across all subplots."""
    axis_style = dict(
        gridcolor=PALETTE["border"],
        zerolinecolor=PALETTE["border"],
        linecolor=PALETTE["border"],
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor
    from src.simulation.monte_carlo_engine import MonteCarloEngine
    from src.analysis.risk_metrics import RiskMetrics

    print("=" * 60)
    print("Plots Module – smoke test")
    print("=" * 60)

    fetcher   = StockDataFetcher()
    raw       = fetcher.fetch("AAPL", period="2y")
    processor = DataProcessor()
    clean     = processor.process(raw, "AAPL")

    mc     = MonteCarloEngine(seed=42)
    result = mc.simulate_from_data(clean, n_simulations=5_000, n_days=90)

    rm = RiskMetrics()
    hist_m = rm.from_history(clean["Close"])
    sim_m  = rm.from_simulation(result)

    print("\n  Building simulation_overview_figure…")
    fig1 = simulation_overview_figure(result, clean, ticker="AAPL")
    assert fig1 is not None
    print(f"  ✓  traces: {len(fig1.data)}")

    print("  Building risk_dashboard_figure…")
    fig2 = risk_dashboard_figure(hist_m, sim_m, clean["Close"], result)
    assert fig2 is not None
    print(f"  ✓  traces: {len(fig2.data)}")

    print("  Building model_performance_figure…")
    fig3 = model_performance_figure(clean, ticker="AAPL")
    assert fig3 is not None
    print(f"  ✓  traces: {len(fig3.data)}")

    print("  Building sensitivity_heatmap…")
    sens = mc.run_sensitivity_analysis(
        float(clean["Close"].iloc[-1]), 0.08, 0.22,
        n_simulations=1000, n_days=90, n_steps=5
    )
    fig4 = sensitivity_heatmap(sens)
    assert fig4 is not None
    print(f"  ✓  traces: {len(fig4.data)}")

    print("\n✓ All composite plot functions working correctly!")