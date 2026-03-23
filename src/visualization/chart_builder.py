"""
Chart Builder Module
Plotly chart factory — every chart in the dashboard is built here.

All functions return a `go.Figure` so the caller can either render
directly in Streamlit (`st.plotly_chart(fig)`) or further customise
before display.

Design principles:
    - Dark theme by default (matches finance dashboards)
    - Consistent colour palette across all charts
    - Every function is pure: same inputs → same figure
    - No Streamlit imports here — charts are framework-agnostic

Usage:
    from src.visualization.chart_builder import ChartBuilder

    cb  = ChartBuilder()
    fig = cb.simulation_fan_chart(result, historical_prices)
    fig.show()
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.simulation.base_simulator import SimulationResult
from src.analysis.backtester import BacktestReport
from src.utils import get_logger, get_config

logger = get_logger(__name__)

# ── Colour palette ──────────────────────────────────────────────────────────
PALETTE = {
    "primary":    "#00D4FF",   # cyan  – main price / mean path
    "secondary":  "#FF6B35",   # orange – realised / benchmark
    "success":    "#00FF88",   # green
    "danger":     "#FF4444",   # red
    "warning":    "#FFD700",   # gold
    "neutral":    "#8B9BB4",   # grey
    "bg":         "#0E1117",   # page background
    "surface":    "#1A1E2E",   # card / panel background
    "border":     "#2D3250",   # subtle border
}

# Fan-chart band colours (inside-out: darkest at centre)
FAN_COLORS = {
    "p50_p50": "rgba(0, 212, 255, 0.35)",   # 50% CI
    "p25_p75": "rgba(0, 212, 255, 0.20)",   # 50% CI fill
    "p10_p90": "rgba(0, 212, 255, 0.12)",   # 80% CI
    "p5_p95":  "rgba(0, 212, 255, 0.07)",   # 90% CI
}

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor=PALETTE["bg"],
    plot_bgcolor=PALETTE["surface"],
    font=dict(family="Inter, sans-serif", color="#C9D1D9", size=12),
    margin=dict(l=60, r=30, t=50, b=50),
    legend=dict(
        bgcolor="rgba(26,30,46,0.8)",
        bordercolor=PALETTE["border"],
        borderwidth=1,
    ),
    xaxis=dict(
        gridcolor=PALETTE["border"],
        zerolinecolor=PALETTE["border"],
        linecolor=PALETTE["border"],
    ),
    yaxis=dict(
        gridcolor=PALETTE["border"],
        zerolinecolor=PALETTE["border"],
        linecolor=PALETTE["border"],
    ),
)


class ChartBuilder:
    """
    Factory class for all project charts.

    Every method returns a `plotly.graph_objects.Figure`.
    Call `fig.update_layout(...)` after construction to customise further.

    Attributes:
        theme:   'dark' (default) or 'light'
        max_paths: Maximum sample paths to draw in fan charts
    """

    def __init__(self, theme: str = "dark"):
        cfg = get_config().simulation.visualization
        self.theme     = theme
        self.max_paths = cfg.max_paths_to_plot
        logger.info("ChartBuilder initialised", theme=theme)

    # ------------------------------------------------------------------
    # 1. Simulation fan chart
    # ------------------------------------------------------------------

    def simulation_fan_chart(
        self,
        result: SimulationResult,
        historical: Optional[pd.DataFrame] = None,
        ticker: str = "",
        show_paths: int = 100,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Fan chart showing historical prices and simulated path distribution.

        The chart has two sections separated by a vertical line at today:
            Left  – historical Close prices
            Right – simulated percentile bands + sample paths + mean path

        Args:
            result:     SimulationResult from MonteCarloEngine
            historical: Optional processed DataFrame with 'Close' column
            ticker:     Stock symbol for axis labels
            show_paths: Number of sample paths to overlay (max 200)
            title:      Override chart title

        Returns:
            go.Figure

        Example:
            fig = cb.simulation_fan_chart(result, clean_df, ticker='AAPL')
        """
        fig = go.Figure()
        n_days = result.n_days
        x_future = list(range(n_days + 1))   # 0..n_days (relative days)

        # ── Historical prices ────────────────────────────────────────────
        if historical is not None:
            tail = historical["Close"].tail(120)
            x_hist = list(range(-len(tail), 0))
            fig.add_trace(go.Scatter(
                x=x_hist, y=tail.values,
                mode="lines",
                name="Historical",
                line=dict(color=PALETTE["neutral"], width=1.5),
                showlegend=True,
            ))

        # ── Sample paths ──────────────────────────────────────────────────
        n_sample = min(show_paths, self.max_paths, result.n_simulations)
        idx = np.random.choice(result.n_simulations, n_sample, replace=False)
        for i, path_idx in enumerate(idx):
            fig.add_trace(go.Scatter(
                x=x_future,
                y=result.paths[path_idx],
                mode="lines",
                line=dict(color="rgba(0,212,255,0.08)", width=0.5),
                showlegend=(i == 0),
                name="Simulated paths" if i == 0 else "",
                hoverinfo="skip",
            ))

        # ── Confidence bands (filled areas) ──────────────────────────────
        pct = result.percentiles
        bands = [
            ("p5",  "p95",  FAN_COLORS["p5_p95"],  "90% CI"),
            ("p10", "p90",  FAN_COLORS["p10_p90"], "80% CI"),
            ("p25", "p75",  FAN_COLORS["p25_p75"], "50% CI"),
        ]
        for lo_key, hi_key, color, name in bands:
            if lo_key in pct and hi_key in pct:
                fig.add_trace(go.Scatter(
                    x=x_future + x_future[::-1],
                    y=list(pct[hi_key]) + list(pct[lo_key][::-1]),
                    fill="toself",
                    fillcolor=color,
                    line=dict(width=0),
                    name=name,
                    hoverinfo="skip",
                ))

        # ── Median and mean paths ─────────────────────────────────────────
        if "p50" in pct:
            fig.add_trace(go.Scatter(
                x=x_future, y=pct["p50"],
                mode="lines",
                name="Median",
                line=dict(color=PALETTE["warning"], width=2, dash="dash"),
            ))

        fig.add_trace(go.Scatter(
            x=x_future, y=result.mean_path,
            mode="lines",
            name="Mean",
            line=dict(color=PALETTE["primary"], width=2.5),
        ))

        # ── Today vertical line ───────────────────────────────────────────
        fig.add_vline(
            x=0,
            line=dict(color=PALETTE["neutral"], width=1, dash="dot"),
            annotation_text="Today",
            annotation_font_color=PALETTE["neutral"],
        )

        t = title or f"{ticker} Monte Carlo Simulation — {result.engine} engine · {result.n_simulations:,} paths · {n_days}d"
        self._apply_layout(fig, title=t,
                           xaxis_title="Trading Days from Today",
                           yaxis_title=f"Price {'($)' if ticker else ''}")
        return fig

    # ------------------------------------------------------------------
    # 2. Terminal price distribution histogram
    # ------------------------------------------------------------------

    def terminal_distribution(
        self,
        result: SimulationResult,
        ticker: str = "",
        show_var: bool = True,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Histogram of terminal (final-day) simulated prices with
        VaR / CVaR annotations.

        Args:
            result:   SimulationResult
            ticker:   Stock symbol
            show_var: Overlay 95% VaR and CVaR vertical lines
            title:    Override title

        Returns:
            go.Figure
        """
        fp = result.final_prices

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=fp,
            nbinsx=80,
            name="Terminal price",
            marker=dict(
                color=PALETTE["primary"],
                opacity=0.75,
                line=dict(width=0.3, color=PALETTE["bg"]),
            ),
        ))

        if show_var:
            var95  = result.var(0.95)
            cvar95 = result.cvar(0.95)
            var_price  = result.initial_price - var95
            cvar_price = result.initial_price - cvar95

            fig.add_vline(
                x=var_price,
                line=dict(color=PALETTE["warning"], width=2, dash="dash"),
                annotation_text=f"VaR 95%  ${var_price:.2f}",
                annotation_font_color=PALETTE["warning"],
                annotation_position="top left",
            )
            fig.add_vline(
                x=cvar_price,
                line=dict(color=PALETTE["danger"], width=2, dash="dash"),
                annotation_text=f"CVaR 95%  ${cvar_price:.2f}",
                annotation_font_color=PALETTE["danger"],
                annotation_position="top left",
            )
            fig.add_vline(
                x=result.initial_price,
                line=dict(color=PALETTE["success"], width=1.5, dash="dot"),
                annotation_text=f"Entry  ${result.initial_price:.2f}",
                annotation_font_color=PALETTE["success"],
            )

        t = title or f"{ticker} Terminal Price Distribution — {result.n_days}d horizon"
        self._apply_layout(fig, title=t,
                           xaxis_title="Terminal Price ($)",
                           yaxis_title="Frequency")
        return fig

    # ------------------------------------------------------------------
    # 3. Historical price + volume chart
    # ------------------------------------------------------------------

    def price_history(
        self,
        data: pd.DataFrame,
        ticker: str = "",
        show_volume: bool = True,
        show_ma: bool = True,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        OHLC candlestick chart with optional volume bars and MAs.

        Args:
            data:        Processed DataFrame (Open, High, Low, Close, Volume)
            ticker:      Stock symbol
            show_volume: Add volume bar subplot
            show_ma:     Overlay SMA_20 and SMA_50
            title:       Override title

        Returns:
            go.Figure
        """
        rows = 2 if show_volume else 1
        row_heights = [0.75, 0.25] if show_volume else [1.0]

        fig = make_subplots(
            rows=rows, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=row_heights,
        )

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name=ticker or "Price",
            increasing_line_color=PALETTE["success"],
            decreasing_line_color=PALETTE["danger"],
        ), row=1, col=1)

        # Moving averages
        if show_ma:
            for col_name, color, label in [
                ("SMA_20", PALETTE["primary"],  "SMA 20"),
                ("SMA_50", PALETTE["warning"],  "SMA 50"),
            ]:
                if col_name in data.columns:
                    fig.add_trace(go.Scatter(
                        x=data.index, y=data[col_name],
                        mode="lines",
                        name=label,
                        line=dict(color=color, width=1.2),
                    ), row=1, col=1)

        # Volume bars
        if show_volume and "Volume" in data.columns:
            colors = [
                PALETTE["success"] if c >= o else PALETTE["danger"]
                for c, o in zip(data["Close"], data["Open"])
            ]
            fig.add_trace(go.Bar(
                x=data.index,
                y=data["Volume"],
                name="Volume",
                marker_color=colors,
                opacity=0.6,
                showlegend=False,
            ), row=2, col=1)
            fig.update_yaxes(title_text="Volume", row=2, col=1)

        t = title or f"{ticker} Price History"
        self._apply_layout(fig, title=t, yaxis_title="Price ($)")
        fig.update_layout(xaxis_rangeslider_visible=False)
        return fig

    # ------------------------------------------------------------------
    # 4. Volatility chart
    # ------------------------------------------------------------------

    def volatility_chart(
        self,
        data: pd.DataFrame,
        predicted_vols: Optional[np.ndarray] = None,
        ticker: str = "",
        window: int = 20,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Rolling realised volatility with optional ML predicted vol overlay.

        Args:
            data:           Processed DataFrame with 'Close'
            predicted_vols: Optional LSTM/GARCH predicted vol array
            ticker:         Stock symbol
            window:         Rolling window for realised vol
            title:          Override title

        Returns:
            go.Figure
        """
        from src.analysis.statistics import rolling_volatility

        rv = rolling_volatility(data["Close"], window=window).dropna()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=rv.index, y=rv.values * 100,
            mode="lines",
            name=f"Realised Vol ({window}d)",
            line=dict(color=PALETTE["neutral"], width=1.5),
            fill="tozeroy",
            fillcolor="rgba(139,155,180,0.12)",
        ))

        if predicted_vols is not None:
            n = min(len(predicted_vols), len(rv))
            fig.add_trace(go.Scatter(
                x=rv.index[-n:],
                y=predicted_vols[-n:] * 100,
                mode="lines",
                name="ML Predicted Vol",
                line=dict(color=PALETTE["primary"], width=2, dash="dot"),
            ))

        t = title or f"{ticker} Volatility  ({window}d rolling)"
        self._apply_layout(fig, title=t,
                           xaxis_title="Date",
                           yaxis_title="Annualised Volatility (%)")
        return fig

    # ------------------------------------------------------------------
    # 5. Risk metrics gauge / bar chart
    # ------------------------------------------------------------------

    def risk_metrics_bar(
        self,
        metrics: Dict[str, float],
        title: str = "Risk Metrics",
    ) -> go.Figure:
        """
        Horizontal bar chart for a set of named risk metrics.

        Args:
            metrics: Dict of metric_name → value
            title:   Chart title

        Returns:
            go.Figure
        """
        display_keys = {
            "sharpe":           "Sharpe Ratio",
            "sortino":          "Sortino Ratio",
            "calmar_ratio":     "Calmar Ratio",
            "omega":            "Omega Ratio",
            "annualised_return":"Ann. Return",
            "annualised_vol":   "Ann. Volatility",
            "max_drawdown":     "Max Drawdown",
        }

        names, values, colors = [], [], []
        for key, label in display_keys.items():
            if key in metrics:
                val = metrics[key]
                names.append(label)
                values.append(val)
                if key == "max_drawdown":
                    colors.append(PALETTE["danger"])
                elif val >= 0:
                    colors.append(PALETTE["success"])
                else:
                    colors.append(PALETTE["danger"])

        fig = go.Figure(go.Bar(
            x=values, y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
        ))
        self._apply_layout(fig, title=title, xaxis_title="Value")
        fig.update_layout(height=max(300, len(names) * 45))
        return fig

    # ------------------------------------------------------------------
    # 6. Return distribution comparison
    # ------------------------------------------------------------------

    def return_distribution(
        self,
        simulated_returns: np.ndarray,
        historical_returns: Optional[np.ndarray] = None,
        title: str = "Return Distribution",
    ) -> go.Figure:
        """
        Overlapping histograms comparing simulated vs historical returns.

        Args:
            simulated_returns:  Array of simulated returns
            historical_returns: Optional array of historical daily returns
            title:              Chart title

        Returns:
            go.Figure
        """
        fig = go.Figure()

        fig.add_trace(go.Histogram(
            x=simulated_returns * 100,
            nbinsx=60,
            name="Simulated",
            marker=dict(color=PALETTE["primary"], opacity=0.65),
            histnorm="probability density",
        ))

        if historical_returns is not None:
            fig.add_trace(go.Histogram(
                x=historical_returns * 100,
                nbinsx=60,
                name="Historical",
                marker=dict(color=PALETTE["secondary"], opacity=0.65),
                histnorm="probability density",
            ))

        fig.update_layout(barmode="overlay")
        self._apply_layout(fig, title=title,
                           xaxis_title="Return (%)",
                           yaxis_title="Density")
        return fig

    # ------------------------------------------------------------------
    # 7. Drawdown chart
    # ------------------------------------------------------------------

    def drawdown_chart(
        self,
        data: pd.DataFrame,
        ticker: str = "",
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Underwater equity curve showing drawdown series over time.

        Args:
            data:   Processed DataFrame with 'Close'
            ticker: Stock symbol
            title:  Override title

        Returns:
            go.Figure
        """
        from src.analysis.statistics import compute_drawdowns

        dd = compute_drawdowns(data["Close"]) * 100

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dd.index, y=dd.values,
            mode="lines",
            name="Drawdown",
            line=dict(color=PALETTE["danger"], width=1.5),
            fill="tozeroy",
            fillcolor="rgba(255,68,68,0.18)",
        ))

        t = title or f"{ticker} Drawdown"
        self._apply_layout(fig, title=t,
                           xaxis_title="Date",
                           yaxis_title="Drawdown (%)")
        return fig

    # ------------------------------------------------------------------
    # 8. Backtest coverage chart
    # ------------------------------------------------------------------

    def backtest_coverage(
        self,
        report: BacktestReport,
        title: Optional[str] = None,
    ) -> go.Figure:
        """
        Scatter chart of median forecast vs realised price across
        backtest windows, coloured by CI coverage.

        Args:
            report: BacktestReport from Backtester.run()
            title:  Override title

        Returns:
            go.Figure
        """
        df = report.to_dataframe()

        colors = [
            PALETTE["success"] if row["in_ci_95"] else PALETTE["danger"]
            for _, row in df.iterrows()
        ]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df["median_forecast"],
            y=df["realised_price"],
            mode="markers",
            marker=dict(color=colors, size=10, opacity=0.85,
                        line=dict(width=1, color=PALETTE["border"])),
            text=[f"Window {r['window_id']}" for _, r in df.iterrows()],
            name="Windows",
        ))

        # Perfect forecast line
        all_vals = list(df["median_forecast"]) + list(df["realised_price"])
        mn, mx = min(all_vals), max(all_vals)
        fig.add_trace(go.Scatter(
            x=[mn, mx], y=[mn, mx],
            mode="lines",
            name="Perfect forecast",
            line=dict(color=PALETTE["neutral"], dash="dash", width=1),
        ))

        in_ci = df["in_ci_95"].sum()
        t = title or (
            f"Backtest: Forecast vs Realised  —  {report.model_type.upper()}  "
            f"({in_ci}/{len(df)} windows in 95% CI)"
        )
        self._apply_layout(fig, title=t,
                           xaxis_title="Median Forecast ($)",
                           yaxis_title="Realised Price ($)")
        return fig

    # ------------------------------------------------------------------
    # 9. Engine comparison radar / bar
    # ------------------------------------------------------------------

    def engine_comparison_bar(
        self,
        comparison_df: pd.DataFrame,
        title: str = "Engine Comparison",
    ) -> go.Figure:
        """
        Grouped bar chart comparing engines across key metrics.

        Args:
            comparison_df: DataFrame from PerformanceAnalyzer.compare_engines()
            title:         Chart title

        Returns:
            go.Figure
        """
        metrics_to_plot = [
            "Coverage 95%", "VaR Breach Rate",
            "MAPE %", "Direction Acc."
        ]
        metrics_to_plot = [m for m in metrics_to_plot if m in comparison_df.columns]

        colors = [PALETTE["primary"], PALETTE["secondary"],
                  PALETTE["warning"], PALETTE["success"]]

        fig = go.Figure()
        for i, engine in enumerate(comparison_df.index):
            vals = [comparison_df.loc[engine, m] for m in metrics_to_plot]
            fig.add_trace(go.Bar(
                name=engine,
                x=metrics_to_plot,
                y=vals,
                marker_color=colors[i % len(colors)],
            ))

        fig.update_layout(barmode="group")
        self._apply_layout(fig, title=title, yaxis_title="Value")
        return fig

    # ------------------------------------------------------------------
    # 10. Correlation heatmap
    # ------------------------------------------------------------------

    def correlation_heatmap(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        title: str = "Feature Correlation",
    ) -> go.Figure:
        """
        Heatmap of Pearson correlations between selected columns.

        Args:
            data:    DataFrame (processed or feature-engineered)
            columns: Subset of columns (default: first 12 numeric)
            title:   Chart title

        Returns:
            go.Figure
        """
        numeric = data.select_dtypes(include=[np.number])
        cols = columns or numeric.columns[:12].tolist()
        corr = numeric[cols].corr()

        fig = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmid=0,
            text=corr.round(2).values,
            texttemplate="%{text}",
            textfont=dict(size=9),
            colorbar=dict(
                tickfont=dict(color="#C9D1D9"),
                title=dict(text="r", font=dict(color="#C9D1D9")),
            ),
        ))

        self._apply_layout(fig, title=title, height=500)
        return fig

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_layout(
        self,
        fig: go.Figure,
        title: str = "",
        xaxis_title: str = "",
        yaxis_title: str = "",
        height: int = 450,
    ) -> None:
        """Apply dark theme layout defaults to any figure."""
        layout = dict(
            **_LAYOUT_DEFAULTS,
            title=dict(
                text=title,
                font=dict(size=14, color="#E6EDF3"),
                x=0.01,
            ),
            height=height,
        )
        if xaxis_title:
            layout["xaxis"] = {**_LAYOUT_DEFAULTS["xaxis"],
                                "title": xaxis_title}
        if yaxis_title:
            layout["yaxis"] = {**_LAYOUT_DEFAULTS["yaxis"],
                                "title": yaxis_title}
        fig.update_layout(**layout)


# ---------------------------------------------------------------------------
# Smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data.data_fetcher import StockDataFetcher
    from src.data.data_processor import DataProcessor
    from src.simulation.monte_carlo_engine import MonteCarloEngine
    from src.analysis.risk_metrics import RiskMetrics

    print("=" * 60)
    print("ChartBuilder – smoke test")
    print("=" * 60)

    fetcher   = StockDataFetcher()
    raw       = fetcher.fetch("AAPL", period="2y")
    processor = DataProcessor()
    clean     = processor.process(raw, "AAPL")

    mc     = MonteCarloEngine(seed=42)
    result = mc.simulate_from_data(clean, n_simulations=5_000, n_days=90)

    cb = ChartBuilder()
    print(f"\nChartBuilder: {cb}")

    print("  Building simulation fan chart…")
    fig1 = cb.simulation_fan_chart(result, clean, ticker="AAPL")
    assert fig1 is not None
    print(f"  ✓  traces: {len(fig1.data)}")

    print("  Building terminal distribution…")
    fig2 = cb.terminal_distribution(result, ticker="AAPL")
    assert fig2 is not None
    print(f"  ✓  traces: {len(fig2.data)}")

    print("  Building price history…")
    fig3 = cb.price_history(clean, ticker="AAPL")
    assert fig3 is not None
    print(f"  ✓  traces: {len(fig3.data)}")

    print("  Building volatility chart…")
    fig4 = cb.volatility_chart(clean, ticker="AAPL")
    assert fig4 is not None

    print("  Building drawdown chart…")
    fig5 = cb.drawdown_chart(clean, ticker="AAPL")
    assert fig5 is not None

    rm = RiskMetrics()
    hist_metrics = rm.from_history(clean["Close"])
    print("  Building risk metrics bar…")
    fig6 = cb.risk_metrics_bar(hist_metrics)
    assert fig6 is not None

    print("\n✓ ChartBuilder all charts building correctly!")