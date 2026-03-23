"""
Visualization Package
Plotly charts, composite figures, and Streamlit UI components.

Modules
-------
chart_builder         – ChartBuilder class: 10 individual chart types
                        (fan chart, histogram, candlestick, volatility,
                        drawdown, risk bar, return dist, backtest scatter,
                        engine comparison, correlation heatmap)

plots                 – Composite multi-panel figures used directly by tabs:
                        simulation_overview_figure, risk_dashboard_figure,
                        backtest_figure, model_performance_figure,
                        sensitivity_heatmap

dashboard_components  – Streamlit render functions (no return value):
                        render_metric_cards, render_simulation_controls,
                        render_regime_badge, render_simulation_summary_table,
                        render_backtest_summary, render_disclaimer

Colour palette (importable for custom charts):
    from src.visualization.chart_builder import PALETTE

Typical usage in app.py:

    from src.visualization.plots import simulation_overview_figure
    from src.visualization.dashboard_components import (
        render_metric_cards,
        render_simulation_controls,
    )

    with st.sidebar:
        params = render_simulation_controls()

    fig = simulation_overview_figure(result, clean_df, ticker)
    st.plotly_chart(fig, use_container_width=True)

    render_metric_cards(result, hist_metrics, sim_metrics)
"""

from src.visualization.chart_builder import ChartBuilder, PALETTE
from src.visualization.plots import (
    simulation_overview_figure,
    risk_dashboard_figure,
    backtest_figure,
    model_performance_figure,
    sensitivity_heatmap,
)
from src.visualization.dashboard_components import (
    render_metric_cards,
    render_simulation_controls,
    render_regime_badge,
    render_simulation_summary_table,
    render_backtest_summary,
    render_disclaimer,
)

__all__ = [
    # Chart builder
    "ChartBuilder",
    "PALETTE",
    # Composite plots
    "simulation_overview_figure",
    "risk_dashboard_figure",
    "backtest_figure",
    "model_performance_figure",
    "sensitivity_heatmap",
    # Streamlit components
    "render_metric_cards",
    "render_simulation_controls",
    "render_regime_badge",
    "render_simulation_summary_table",
    "render_backtest_summary",
    "render_disclaimer",
]