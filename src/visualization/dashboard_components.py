"""
Dashboard Components Module
Reusable Streamlit UI components for the Monte Carlo Stock Predictor.

Every component is a pure function that takes data and renders directly
into the current Streamlit context.  Components never own state — all
state lives in app.py via st.session_state.

Usage:
    from src.visualization.dashboard_components import (
        render_metric_cards,
        render_simulation_controls,
        render_regime_badge,
        render_simulation_summary_table,
        render_backtest_summary,
    )
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from src.simulation.base_simulator import SimulationResult
from src.analysis.backtester import BacktestReport
from src.utils import get_logger

logger = get_logger(__name__)


# ============================================================================
# Metric cards row
# ============================================================================

def render_metric_cards(
    result: SimulationResult,
    hist_metrics: Dict[str, float],
    sim_metrics: Dict[str, float],
) -> None:
    """
    Render a row of 6 key metric cards at the top of the dashboard.

    Cards:
        Current Price | Mean Forecast | 95% VaR | P(Profit) | Sharpe | Vol

    Args:
        result:       SimulationResult
        hist_metrics: Dict from RiskMetrics.from_history()
        sim_metrics:  Dict from RiskMetrics.from_simulation()

    Example:
        render_metric_cards(result, hist_m, sim_m)
    """
    ip = result.initial_price
    mean_f = result.mean_final_price
    ret_pct = (mean_f - ip) / ip * 100

    var95  = sim_metrics.get("var_0.95",  0.0)
    cvar95 = sim_metrics.get("cvar_0.95", 0.0)
    prob   = sim_metrics.get("prob_of_profit", 0.0)
    sharpe = hist_metrics.get("sharpe", 0.0)
    vol    = hist_metrics.get("annualised_vol", 0.0)

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    with c1:
        st.metric(
            label="Current Price",
            value=f"${ip:,.2f}",
        )
    with c2:
        st.metric(
            label=f"Mean Forecast ({result.n_days}d)",
            value=f"${mean_f:,.2f}",
            delta=f"{ret_pct:+.2f}%",
            delta_color="normal",
        )
    with c3:
        st.metric(
            label="95% VaR",
            value=f"${var95:,.2f}",
            delta=f"CVaR: ${cvar95:,.2f}",
            delta_color="inverse",
        )
    with c4:
        p_color = "normal" if prob >= 0.5 else "inverse"
        st.metric(
            label="P(Profit)",
            value=f"{prob*100:.1f}%",
            delta_color=p_color,
        )
    with c5:
        s_color = "normal" if sharpe >= 1.0 else "inverse"
        st.metric(
            label="Sharpe Ratio",
            value=f"{sharpe:.3f}",
            delta_color=s_color,
        )
    with c6:
        st.metric(
            label="Annual Volatility",
            value=f"{vol*100:.1f}%",
        )


# ============================================================================
# Simulation controls sidebar
# ============================================================================

def render_simulation_controls(default_ticker: str = "AAPL") -> Dict[str, Any]:
    """
    Render the left sidebar simulation controls and return user selections.

    Controls:
        Ticker input | Date range | Model type | N simulations | Horizon
        Jump params (if jump selected) | Heston params (if heston selected)

    Args:
        default_ticker: Pre-filled ticker symbol

    Returns:
        Dict with keys: ticker, period, model_type, n_simulations, n_days,
                        use_ensemble, jump_intensity, jump_mean, jump_std,
                        v0, kappa, xi, rho

    Example:
        with st.sidebar:
            params = render_simulation_controls()
        result = mc.simulate_from_data(data, **params)
    """
    st.sidebar.markdown("## ⚙️ Simulation Controls")
    st.sidebar.divider()

    # ── Ticker ────────────────────────────────────────────────────────────
    ticker = st.sidebar.text_input(
        "Stock Ticker",
        value=default_ticker,
        help="US equity ticker symbol (e.g. AAPL, MSFT, TSLA)",
    ).upper().strip()

    # ── Data period ───────────────────────────────────────────────────────
    period = st.sidebar.selectbox(
        "Historical Data Period",
        options=["1y", "2y", "3y", "5y", "10y"],
        index=2,
        help="How much historical data to use for parameter estimation",
    )

    st.sidebar.divider()
    st.sidebar.markdown("### 🎲 Monte Carlo Settings")

    # ── Model type ────────────────────────────────────────────────────────
    model_type = st.sidebar.selectbox(
        "Simulation Model",
        options=["gbm", "jump", "heston"],
        format_func=lambda x: {
            "gbm":    "GBM — Geometric Brownian Motion",
            "jump":   "Jump Diffusion (Merton)",
            "heston": "Heston Stochastic Volatility",
        }[x],
        help="Stochastic process used to simulate price paths",
    )

    # ── N simulations ─────────────────────────────────────────────────────
    n_simulations = st.sidebar.select_slider(
        "Number of Simulations",
        options=[1_000, 5_000, 10_000, 25_000, 50_000],
        value=10_000,
        help="More paths = more accurate but slower",
    )

    # ── Horizon ───────────────────────────────────────────────────────────
    n_days = st.sidebar.slider(
        "Forecast Horizon (days)",
        min_value=5,
        max_value=365,
        value=90,
        step=5,
        help="Number of trading days to simulate into the future",
    )

    # ── ML ensemble toggle ────────────────────────────────────────────────
    st.sidebar.divider()
    use_ensemble = st.sidebar.toggle(
        "🤖 Use ML Ensemble",
        value=False,
        help="Use LSTM + GARCH ensemble for volatility and drift estimation "
             "(requires models to be trained first)",
    )

    params: Dict[str, Any] = {
        "ticker":        ticker,
        "period":        period,
        "model_type":    model_type,
        "n_simulations": n_simulations,
        "n_days":        n_days,
        "use_ensemble":  use_ensemble,
    }

    # ── Model-specific advanced parameters ───────────────────────────────
    if model_type == "jump":
        with st.sidebar.expander("⚡ Jump Parameters", expanded=False):
            params["jump_intensity"] = st.slider(
                "Jump Intensity (λ)",
                0.001, 0.20, 0.02, 0.001,
                help="Expected number of jumps per year",
            )
            params["jump_mean"] = st.slider(
                "Mean Jump Size (μⱼ)",
                -0.30, 0.10, -0.05, 0.01,
                help="Mean log-jump magnitude",
            )
            params["jump_std"] = st.slider(
                "Jump Std Dev (σⱼ)",
                0.01, 0.30, 0.08, 0.01,
                help="Standard deviation of log-jump",
            )

    elif model_type == "heston":
        with st.sidebar.expander("📐 Heston Parameters", expanded=False):
            params["kappa"] = st.slider(
                "Mean Reversion Speed (κ)",
                0.10, 10.0, 2.0, 0.1,
                help="Higher = variance reverts to long-run mean faster",
            )
            params["xi"] = st.slider(
                "Vol-of-Vol (ξ)",
                0.05, 1.50, 0.30, 0.05,
                help="Volatility of the variance process",
            )
            params["rho"] = st.slider(
                "Price-Vol Correlation (ρ)",
                -0.99, 0.0, -0.70, 0.01,
                help="Typical equity: negative (leverage effect)",
            )

    return params


# ============================================================================
# Regime badge
# ============================================================================

def render_regime_badge(
    regime: str,
    regime_probs: Dict[str, float],
) -> None:
    """
    Display the current market regime as a coloured badge with probability bars.

    Args:
        regime:       'bull' | 'bear' | 'sideways'
        regime_probs: {'bull': p, 'bear': p, 'sideways': p}

    Example:
        render_regime_badge(params.regime, params.regime_probs)
    """
    color_map = {
        "bull":     ("#00FF88", "🐂"),
        "bear":     ("#FF4444", "🐻"),
        "sideways": ("#FFD700", "↔️"),
    }
    color, emoji = color_map.get(regime, ("#8B9BB4", "❓"))

    st.markdown(
        f"""
        <div style="
            background: rgba(26,30,46,0.9);
            border: 1px solid {color};
            border-radius: 8px;
            padding: 12px 18px;
            display: inline-block;
            margin-bottom: 8px;
        ">
            <span style="color:{color}; font-size:18px; font-weight:700;">
                {emoji}  {regime.upper()} REGIME
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Probability bars
    cols = st.columns(3)
    for col, (reg, prob) in zip(cols, regime_probs.items()):
        c, _ = color_map.get(reg, ("#8B9BB4", ""))
        col.metric(label=reg.capitalize(), value=f"{prob*100:.1f}%")


# ============================================================================
# Simulation summary table
# ============================================================================

def render_simulation_summary_table(
    result: SimulationResult,
    sim_metrics: Dict[str, float],
) -> None:
    """
    Render a two-column summary table of simulation output statistics.

    Args:
        result:      SimulationResult
        sim_metrics: Dict from RiskMetrics.from_simulation()

    Example:
        render_simulation_summary_table(result, sim_m)
    """
    ip = result.initial_price

    rows = {
        "Engine":             result.engine.upper(),
        "Paths":              f"{result.n_simulations:,}",
        "Horizon":            f"{result.n_days} trading days",
        "Initial Price":      f"${ip:,.2f}",
        "Mean Final Price":   f"${result.mean_final_price:,.2f}",
        "Median Final Price": f"${result.median_final_price:,.2f}",
        "5th Percentile":     f"${float(np.percentile(result.final_prices, 5)):,.2f}",
        "95th Percentile":    f"${float(np.percentile(result.final_prices, 95)):,.2f}",
        "VaR 95%":            f"${sim_metrics.get('var_0.95', 0):,.2f}",
        "CVaR 95%":           f"${sim_metrics.get('cvar_0.95', 0):,.2f}",
        "P(Profit)":          f"{sim_metrics.get('prob_of_profit', 0)*100:.2f}%",
        "Simulated Sharpe":   f"{sim_metrics.get('sharpe_sim', 0):.4f}",
        "Max Simulated Gain": f"{sim_metrics.get('max_gain', 0)*100:+.2f}%",
        "Max Simulated Loss": f"{sim_metrics.get('max_loss', 0)*100:+.2f}%",
        "Elapsed":            f"{result.elapsed_seconds:.2f}s",
    }

    df = pd.DataFrame(
        list(rows.items()),
        columns=["Metric", "Value"],
    )
    st.dataframe(
        df,
        width='stretch',
        hide_index=True,
        column_config={
            "Metric": st.column_config.TextColumn(width="medium"),
            "Value":  st.column_config.TextColumn(width="medium"),
        },
    )


# ============================================================================
# Backtest summary
# ============================================================================

def render_backtest_summary(report: BacktestReport) -> None:
    """
    Render a colour-coded backtest summary with pass/fail indicators.

    Args:
        report: BacktestReport from Backtester.run()

    Example:
        render_backtest_summary(report)
    """
    s = report.summary()
    st.markdown(f"**Engine:** `{s['model_type'].upper()}`  "
                f"**Windows:** {s['n_windows']}  "
                f"**Horizon:** {s['n_days']}d")

    c1, c2, c3, c4 = st.columns(4)
    _metric_with_status(c1, "50% CI Coverage",
                        s["coverage_50%"], s["ideal_coverage_50%"],
                        fmt=".1%", tolerance=0.10)
    _metric_with_status(c2, "95% CI Coverage",
                        s["coverage_95%"], s["ideal_coverage_95%"],
                        fmt=".1%", tolerance=0.10)
    _metric_with_status(c3, "VaR Breach Rate",
                        s["var_breach_rate"], s["ideal_var_breach"],
                        fmt=".1%", tolerance=0.05, lower_is_better=False)
    c4.metric("Direction Accuracy",
              f"{s['direction_accuracy']:.1%}")

    st.markdown(
        f"**MAE:** `{s['MAE']:.4f}`  "
        f"**RMSE:** `{s['RMSE']:.4f}`  "
        f"**MAPE:** `{s['MAPE_%']:.2f}%`  "
        f"**Calibration:** `{s['calibration_score']:.6f}`"
    )


# ============================================================================
# Info / disclaimer box
# ============================================================================

def render_disclaimer() -> None:
    """Render the standard financial disclaimer."""
    st.info(
        "⚠️ **Disclaimer:** This application is for educational and research "
        "purposes only. Monte Carlo simulations are probabilistic models — "
        "they do not guarantee future outcomes. Past performance and simulated "
        "results do not guarantee future results. This is not financial advice.",
        icon="⚠️",
    )


def render_loading_state(message: str = "Running simulation…") -> None:
    """Show a spinner placeholder during long computations."""
    with st.spinner(message):
        pass


# ============================================================================
# Private helpers
# ============================================================================

def _metric_with_status(
    col,
    label: str,
    actual: float,
    ideal: float,
    fmt: str = ".3f",
    tolerance: float = 0.05,
    lower_is_better: bool = True,
) -> None:
    """Render a metric card with delta vs ideal value."""
    delta = actual - ideal
    if lower_is_better:
        delta_color = "normal" if abs(delta) <= tolerance else "inverse"
    else:
        delta_color = "normal" if abs(delta) <= tolerance else "normal"

    col.metric(
        label=label,
        value=format(actual, fmt),
        delta=f"{delta:+.3f} vs {ideal:{fmt}}",
        delta_color=delta_color,
    )