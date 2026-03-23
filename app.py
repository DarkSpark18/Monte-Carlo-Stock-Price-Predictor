"""
Monte Carlo Stock Predictor — Streamlit Dashboard
Main application entry point.

Run with:
    streamlit run app.py

Tabs:
    📊 Simulation    — fan chart, terminal distribution, metric cards
    📉 Risk Metrics  — VaR/CVaR, Sharpe/Sortino, drawdown dashboard
    🔬 Backtesting   — walk-forward coverage & calibration validation
    🤖 Model Info    — volatility chart, rolling performance, regime
    ℹ️  About        — methodology, engine descriptions, disclaimer
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ── ensure project root is importable when launched from any directory ───────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

# ── src imports ───────────────────────────────────────────────────────────────
from src.utils import get_config
from src.data.data_fetcher import StockDataFetcher, DataQualityError
from src.data.data_processor import DataProcessor
from src.simulation.monte_carlo_engine import MonteCarloEngine
from src.analysis.risk_metrics import RiskMetrics
from src.analysis.backtester import Backtester
from src.analysis.performance import PerformanceAnalyzer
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
from src.visualization.chart_builder import ChartBuilder, PALETTE

# ── page config — must be the very first Streamlit call ──────────────────────
cfg = get_config()
st.set_page_config(
    page_title=cfg.app.title,
    page_icon=cfg.app.page_icon,
    layout=cfg.app.layout,
    initial_sidebar_state="expanded",
)

# ── global CSS — dark finance theme ──────────────────────────────────────────
st.markdown("""
<style>
    /* Page background */
    .stApp { background-color: #0E1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1A1E2E;
        border-right: 1px solid #2D3250;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #1A1E2E;
        border: 1px solid #2D3250;
        border-radius: 8px;
        padding: 12px 16px;
    }
    [data-testid="stMetricValue"]  { color: #E6EDF3 !important; font-weight: 700; }
    [data-testid="stMetricLabel"]  { color: #8B9BB4 !important; font-size: 12px; }
    [data-testid="stMetricDelta"]  { font-size: 13px; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1A1E2E;
        border-radius: 8px;
        gap: 4px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        color: #8B9BB4;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2D3250 !important;
        color: #00D4FF !important;
    }

    /* Dataframe */
    .stDataFrame { border: 1px solid #2D3250; border-radius: 8px; }

    /* Divider */
    hr { border-color: #2D3250; }

    /* Info / warning boxes */
    .stAlert { border-radius: 8px; }

    /* Spinner */
    .stSpinner > div { border-top-color: #00D4FF !important; }

    /* Buttons */
    .stButton > button {
        background-color: #00D4FF;
        color: #0E1117;
        font-weight: 700;
        border: none;
        border-radius: 6px;
    }
    .stButton > button:hover { background-color: #00BBDD; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Session state initialisation
# =============================================================================

def _init_state() -> None:
    """Initialise all session state keys on first load."""
    defaults = {
        "result":       None,   # SimulationResult
        "clean":        None,   # processed DataFrame
        "hist_metrics": None,   # RiskMetrics.from_history()
        "sim_metrics":  None,   # RiskMetrics.from_simulation()
        "bt_report":    None,   # BacktestReport
        "params":       None,   # last sidebar params dict
        "ensemble":     None,   # loaded ModelEnsemble (optional)
        "ticker":       cfg.app.default_ticker,
        "running":      False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# =============================================================================
# Shared singletons  (cached — created once per session)
# =============================================================================

@st.cache_resource
def _get_fetcher() -> StockDataFetcher:
    return StockDataFetcher(
        cache_enabled=cfg.data.cache_data,
        cache_expiry_days=cfg.data.cache_expiry_days,
        validate_data=cfg.data.validate_data,
    )

@st.cache_resource
def _get_processor() -> DataProcessor:
    return DataProcessor()

@st.cache_resource
def _get_mc_engine() -> MonteCarloEngine:
    return MonteCarloEngine(seed=42)

@st.cache_resource
def _get_risk_metrics() -> RiskMetrics:
    return RiskMetrics()

@st.cache_resource
def _get_chart_builder() -> ChartBuilder:
    return ChartBuilder()

@st.cache_resource
def _get_analyzer() -> PerformanceAnalyzer:
    return PerformanceAnalyzer()


# =============================================================================
# Data & simulation pipeline
# =============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_and_process(ticker: str, period: str) -> pd.DataFrame:
    """Fetch + process stock data — cached for 1 hour."""
    fetcher   = _get_fetcher()
    processor = _get_processor()
    raw       = fetcher.fetch(ticker, period=period)
    return processor.process(raw, ticker)


def _run_simulation(params: dict) -> bool:
    """
    Execute the full simulation pipeline and store results in session state.
    Returns True on success, False on error.
    """
    ticker      = params["ticker"]
    period      = params["period"]
    model_type  = params["model_type"]
    n_sims      = params["n_simulations"]
    n_days      = params["n_days"]
    use_ensemble= params["use_ensemble"]

    # Engine-specific overrides
    engine_params = {}
    if model_type == "jump":
        for k in ("jump_intensity", "jump_mean", "jump_std"):
            if k in params:
                engine_params[k] = params[k]
    elif model_type == "heston":
        for k in ("kappa", "xi", "rho"):
            if k in params:
                engine_params[k] = params[k]

    try:
        with st.spinner(f"Fetching {ticker} data…"):
            clean = _fetch_and_process(ticker, period)

        mc = _get_mc_engine()

        # Attach ensemble if loaded and requested
        if use_ensemble and st.session_state["ensemble"] is not None:
            mc.attach_ensemble(st.session_state["ensemble"])
        else:
            mc.ensemble = None

        with st.spinner(f"Running {model_type.upper()} simulation "
                        f"({n_sims:,} paths × {n_days}d)…"):
            result = mc.simulate_from_data(
                data=clean,
                model_type=model_type,
                n_simulations=n_sims,
                n_days=n_days,
                use_ensemble=use_ensemble,
                **engine_params,
            )

        with st.spinner("Computing risk metrics…"):
            rm          = _get_risk_metrics()
            hist_metrics= rm.from_history(clean["Close"])
            sim_metrics = rm.from_simulation(result)

        # Store everything in session state
        st.session_state.update({
            "result":       result,
            "clean":        clean,
            "hist_metrics": hist_metrics,
            "sim_metrics":  sim_metrics,
            "params":       params,
            "ticker":       ticker,
            "bt_report":    None,   # invalidate stale backtest
        })
        return True

    except DataQualityError as e:
        st.error(f"Data quality error for **{ticker}**: {e}")
    except ValueError as e:
        st.error(f"Invalid parameters: {e}")
    except Exception as e:
        st.error(f"Simulation failed: {e}")
        st.exception(e)
    return False


# =============================================================================
# Sidebar
# =============================================================================

def _render_sidebar() -> dict:
    """Render sidebar controls and return params dict."""
    st.sidebar.image(
        "https://img.icons8.com/fluency/96/stock-market.png",
        width=60,
    )
    st.sidebar.markdown(
        "# 📈 Monte Carlo\n### Stock Predictor",
        unsafe_allow_html=False,
    )
    st.sidebar.divider()

    params = render_simulation_controls(
        default_ticker=st.session_state["ticker"]
    )

    st.sidebar.divider()

    # ── Run button ────────────────────────────────────────────────────────
    run_clicked = st.sidebar.button(
        "▶  Run Simulation",
        width='stretch',
        type="primary",
    )

    # ── Model loader ──────────────────────────────────────────────────────
    with st.sidebar.expander("🗂️ Load Trained Ensemble", expanded=False):
        st.caption("Load a saved ModelEnsemble to enable ML-enhanced parameters.")
        model_path = st.text_input(
            "Ensemble path",
            placeholder="data/models/model_ensemble_v1.0_dir/",
            label_visibility="collapsed",
        )
        if st.button("Load", width='stretch') and model_path:
            _load_ensemble(model_path)

        if st.session_state["ensemble"] is not None:
            st.success("✓ Ensemble loaded")
        else:
            st.caption("No ensemble loaded — using historical params")

    # ── Footer ────────────────────────────────────────────────────────────
    st.sidebar.divider()
    st.sidebar.caption(
        "Monte Carlo Stock Predictor v1.0  \n"
        "Built with Streamlit + Plotly"
    )

    return params, run_clicked


def _load_ensemble(path: str) -> None:
    """Load a ModelEnsemble from disk into session state."""
    try:
        from src.models.model_ensemble import ModelEnsemble
        ensemble = ModelEnsemble()
        ensemble.load(path)
        st.session_state["ensemble"] = ensemble
        st.success(f"Ensemble loaded from `{path}`")
    except Exception as e:
        st.error(f"Failed to load ensemble: {e}")


# =============================================================================
# Tab renderers
# =============================================================================

def _tab_simulation(result, clean, hist_metrics, sim_metrics, ticker) -> None:
    """Tab 1 — Simulation fan chart, metric cards, summary table."""

    st.markdown(f"### {ticker} — Monte Carlo Simulation")
    st.caption(
        f"Engine: **{result.engine.upper()}** · "
        f"{result.n_simulations:,} paths · "
        f"{result.n_days}-day horizon · "
        f"Completed in {result.elapsed_seconds:.2f}s"
    )

    # ── Metric cards row ──────────────────────────────────────────────────
    render_metric_cards(result, hist_metrics, sim_metrics)
    st.divider()

    # ── Main fan chart ────────────────────────────────────────────────────
    fig = simulation_overview_figure(result, clean, ticker=ticker)
    st.plotly_chart(fig, width='stretch')

    # ── Two-column detail ─────────────────────────────────────────────────
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown("#### 📋 Simulation Summary")
        render_simulation_summary_table(result, sim_metrics)

    with col_r:
        st.markdown("#### 🎯 Confidence Intervals")
        cb = _get_chart_builder()
        fig_ci = cb.terminal_distribution(result, ticker=ticker)
        st.plotly_chart(fig_ci, width='stretch')

    # ── Sensitivity analysis ──────────────────────────────────────────────
    with st.expander("🔬 Volatility Sensitivity Analysis", expanded=False):
        st.caption("How does VaR change across different volatility assumptions?")
        mc = _get_mc_engine()
        sens = mc.run_sensitivity_analysis(
            initial_price=result.initial_price,
            base_drift=result.params.get("drift", 0.08),
            base_volatility=result.params.get("volatility", 0.20),
            n_simulations=1_000,  # Reduced for faster performance
            n_days=result.n_days,
            vol_range=(0.10, 0.60),
            n_steps=6,
        )
        fig_sens = sensitivity_heatmap(sens, metric="var_95",
                                       title="95% VaR across volatility scenarios")
        st.plotly_chart(fig_sens, width='stretch')


def _tab_risk(result, clean, hist_metrics, sim_metrics) -> None:
    """Tab 2 — Risk dashboard, metrics table, drawdown."""

    st.markdown("### 📉 Risk Metrics Dashboard")

    # ── Risk dashboard 4-panel ────────────────────────────────────────────
    fig = risk_dashboard_figure(hist_metrics, sim_metrics, clean["Close"], result)
    st.plotly_chart(fig, width='stretch')

    # ── Metrics table ─────────────────────────────────────────────────────
    st.divider()
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### Historical Metrics")
        hist_rows = {
            "Annualised Return":  f"{hist_metrics.get('annualised_return', 0)*100:+.2f}%",
            "Annualised Vol":     f"{hist_metrics.get('annualised_vol', 0)*100:.2f}%",
            "Sharpe Ratio":       f"{hist_metrics.get('sharpe', 0):.4f}",
            "Sortino Ratio":      f"{hist_metrics.get('sortino', 0):.4f}",
            "Omega Ratio":        f"{hist_metrics.get('omega', 0):.4f}",
            "Calmar Ratio":       f"{hist_metrics.get('calmar_ratio', 0):.4f}",
            "Max Drawdown":       f"{hist_metrics.get('max_drawdown', 0)*100:.2f}%",
            "Hist VaR 95%":       f"{hist_metrics.get('hist_var_0.95', 0)*100:.2f}%",
            "Hist CVaR 95%":      f"{hist_metrics.get('hist_cvar_0.95', 0)*100:.2f}%",
            "Skewness":           f"{hist_metrics.get('skewness', 0):.4f}",
            "Excess Kurtosis":    f"{hist_metrics.get('kurtosis', 0):.4f}",
        }
        df_hist = pd.DataFrame(hist_rows.items(), columns=["Metric", "Value"])
        st.dataframe(df_hist, width='stretch', hide_index=True)

    with col_r:
        st.markdown("#### Simulation Risk Metrics")
        sim_rows = {}
        for level in [0.50, 0.75, 0.95, 0.99]:
            sim_rows[f"VaR  {int(level*100)}%"]  = f"${sim_metrics.get(f'var_{level}',  0):,.2f}"
            sim_rows[f"CVaR {int(level*100)}%"] = f"${sim_metrics.get(f'cvar_{level}', 0):,.2f}"
        sim_rows["P(Profit)"]     = f"{sim_metrics.get('prob_of_profit', 0)*100:.1f}%"
        sim_rows["Mean Return"]   = f"{sim_metrics.get('mean_return', 0)*100:+.2f}%"
        sim_rows["Return Std"]    = f"{sim_metrics.get('std_return', 0)*100:.2f}%"
        sim_rows["Max Gain"]      = f"{sim_metrics.get('max_gain', 0)*100:+.2f}%"
        sim_rows["Max Loss"]      = f"{sim_metrics.get('max_loss', 0)*100:+.2f}%"
        sim_rows["Sim Sharpe"]    = f"{sim_metrics.get('sharpe_sim', 0):.4f}"

        df_sim = pd.DataFrame(sim_rows.items(), columns=["Metric", "Value"])
        st.dataframe(df_sim, width='stretch', hide_index=True)

    # ── Price history chart ───────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📈 Price History")
    ticker = st.session_state.get("ticker", "")
    cb = _get_chart_builder()
    fig_price = cb.price_history(clean, ticker=ticker)
    st.plotly_chart(fig_price, width='stretch')


def _tab_backtest(clean, ticker) -> None:
    """Tab 3 — Walk-forward backtest validation."""

    st.markdown("### 🔬 Backtest Validation")
    st.caption(
        "Walk-forward backtesting measures how well simulated distributions "
        "cover actual future prices."
    )

    # ── Settings ──────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        bt_model = st.selectbox(
            "Engine", ["gbm", "jump", "heston"],
            format_func=lambda x: x.upper(),
        )
    with col2:
        bt_windows = st.slider("Windows", 5, 20, 8)
    with col3:
        bt_days = st.slider("Horizon (days)", 10, 90, 30, step=5)
    with col4:
        bt_sims = st.select_slider(
            "Paths/window", [1000, 2000, 3000, 5000], value=3000
        )

    compare_all = st.checkbox("Compare all three engines", value=False)

    if st.button("▶  Run Backtest", type="primary"):
        mc = _get_mc_engine()
        bt = Backtester(mc_engine=mc, n_simulations_per_window=bt_sims)

        if compare_all:
            with st.spinner("Running backtest for all engines…"):
                reports = bt.compare_models(
                    clean, n_windows=bt_windows, n_days=bt_days
                )
            report = reports.get(bt_model)
            analyzer = _get_analyzer()
            comp_df = analyzer.compare_engines(reports)
        else:
            with st.spinner(f"Running {bt_model.upper()} backtest "
                            f"({bt_windows} windows × {bt_days}d)…"):
                report = bt.run(
                    clean, model_type=bt_model,
                    n_windows=bt_windows, n_days=bt_days
                )
            comp_df = None

        st.session_state["bt_report"] = report

        # Show results immediately
        st.divider()
        st.markdown("#### Results")
        render_backtest_summary(report)

        fig = backtest_figure(report, comparison_df=comp_df)
        st.plotly_chart(fig, width='stretch')

        if compare_all and comp_df is not None:
            st.markdown("#### Engine Comparison Table")
            st.dataframe(comp_df, width='stretch')

    elif st.session_state.get("bt_report") is not None:
        # Show cached backtest from previous run
        report = st.session_state["bt_report"]
        st.divider()
        st.markdown("#### Cached Results")
        render_backtest_summary(report)
        fig = backtest_figure(report)
        st.plotly_chart(fig, width='stretch')
    else:
        st.info(
            "Configure the settings above and click **▶ Run Backtest** "
            "to validate simulation accuracy.",
            icon="ℹ️",
        )


def _tab_model(clean, ticker, result) -> None:
    """Tab 4 — Model info, volatility chart, regime, rolling performance."""

    st.markdown("### 🤖 Model Information")

    # ── Regime badge ──────────────────────────────────────────────────────
    col_l, col_r = st.columns([1, 2])
    with col_l:
        st.markdown("#### Market Regime")
        if st.session_state.get("ensemble") is not None:
            try:
                ens = st.session_state["ensemble"]
                regime = ens.regime_model.predict_current_regime(clean)
                probs  = ens.regime_model.get_regime_probabilities(clean)
                render_regime_badge(regime, probs)
            except Exception:
                st.info("Train and load an ensemble to see regime detection.")
        else:
            # Fallback: simple heuristic from rolling returns
            lr = np.log(clean["Close"] / clean["Close"].shift(1)).dropna()
            roll_ret = float(lr.tail(20).mean() * 252)
            roll_vol = float(lr.tail(20).std() * np.sqrt(252))
            med_vol  = float(lr.std() * np.sqrt(252))
            if roll_ret > 0.05 and roll_vol < med_vol:
                regime = "bull"
            elif roll_ret < -0.05 or roll_vol > 1.5 * med_vol:
                regime = "bear"
            else:
                regime = "sideways"
            probs = {
                "bull":     0.60 if regime == "bull" else 0.20,
                "bear":     0.60 if regime == "bear" else 0.20,
                "sideways": 0.60 if regime == "sideways" else 0.20,
            }
            render_regime_badge(regime, probs)
            st.caption("_Heuristic estimate — load ensemble for ML-based detection_")

    with col_r:
        st.markdown("#### Simulation Parameters Used")
        params_used = result.params
        rows = {k: str(round(v, 6)) if isinstance(v, float) else str(v)
                for k, v in params_used.items()
                if not isinstance(v, (np.ndarray, list))}
        df_p = pd.DataFrame(rows.items(), columns=["Parameter", "Value"])
        st.dataframe(df_p, width='stretch', hide_index=True)

    # ── Volatility + performance chart ────────────────────────────────────
    st.divider()
    predicted_vols = None
    if st.session_state.get("ensemble") is not None:
        try:
            ens = st.session_state["ensemble"]
            if ens.trained_models.get("lstm"):
                predicted_vols = ens.lstm_model.predict(clean)
        except Exception:
            pass

    fig = model_performance_figure(clean, predicted_vols=predicted_vols, ticker=ticker)
    st.plotly_chart(fig, width='stretch')

    # ── Correlation heatmap ───────────────────────────────────────────────
    st.divider()
    st.markdown("#### Feature Correlation")
    try:
        from src.data.feature_engineering import FeatureEngineer
        eng      = FeatureEngineer()
        feat_df  = eng.create_features(clean)
        cb       = _get_chart_builder()
        fig_corr = cb.correlation_heatmap(feat_df, title="Technical Feature Correlation")
        st.plotly_chart(fig_corr, width='stretch')
    except Exception as e:
        st.warning(f"Could not build correlation heatmap: {e}")


def _tab_about() -> None:
    """Tab 5 — Methodology, engine descriptions, CLI usage, disclaimer."""

    st.markdown("### ℹ️ About This Application")

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("""
#### 🎲 Simulation Engines

**Geometric Brownian Motion (GBM)**
The classic Black-Scholes model. Exact log-normal discretisation —
no Euler bias regardless of step size.
```
dS = μS dt + σS dW
```

**Jump Diffusion (Merton 1976)**
Extends GBM with a Poisson jump process to capture earnings surprises,
flash crashes, and macro shocks.
```
dS = (μ - λk̄)S dt + σS dW + S dJ
```

**Heston Stochastic Volatility**
Mean-reverting variance process — captures volatility clustering
and the leverage effect (negative price-vol correlation).
```
dS = μS dt + √V S dW₁
dV = κ(θ - V)dt + ξ√V dW₂
```
""")

    with col_r:
        st.markdown("""
#### 🤖 ML Models

**LSTM Volatility Model**
Stacked LSTM trained to predict rolling realised volatility
from technical-indicator sequences. Feeds dynamic σ into the
simulation engine.

**GARCH Model**
ARCH-family conditional volatility estimation.
Captures volatility clustering via lagged variance terms.

**XGBoost Regime Detector**
Multi-class classifier: Bull / Sideways / Bear.
Applies regime-specific drift and volatility multipliers
to the Monte Carlo paths.

**Model Ensemble**
Weighted blend:
`σ = w_lstm·σ_lstm + w_garch·σ_garch + w_hist·σ_hist`
""")

    st.divider()
    st.markdown("""
#### 📊 Risk Metrics Glossary

| Metric | Description |
|--------|-------------|
| **VaR (Value at Risk)** | Maximum expected loss at a given confidence level |
| **CVaR (Expected Shortfall)** | Expected loss *beyond* the VaR threshold |
| **Sharpe Ratio** | Excess return per unit of total risk |
| **Sortino Ratio** | Excess return per unit of *downside* risk |
| **Calmar Ratio** | Annualised return / Maximum Drawdown |
| **Omega Ratio** | Probability-weighted ratio of gains to losses |
| **Maximum Drawdown** | Largest peak-to-trough price decline |
""")

    st.divider()
    st.markdown("""
#### 🖥️ CLI Usage

Train models from the terminal:
```bash
python scripts/train_models.py --ticker AAPL --period 5y
```
Run backtesting:
```bash
python scripts/run_backtest.py --ticker AAPL --compare-all
```
Generate a full report:
```bash
python scripts/generate_report.py --ticker AAPL --compare-engines
```
""")

    st.divider()
    render_disclaimer()


# =============================================================================
# Main layout
# =============================================================================

def main() -> None:
    # ── Sidebar ───────────────────────────────────────────────────────────
    params, run_clicked = _render_sidebar()

    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        f"<h1 style='color:#00D4FF; margin-bottom:0;'>"
        f"📈 Monte Carlo Stock Predictor</h1>"
        f"<p style='color:#8B9BB4; margin-top:4px;'>"
        f"ML-enhanced stochastic simulation · GBM · Jump Diffusion · Heston</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Trigger simulation ────────────────────────────────────────────────
    if run_clicked:
        success = _run_simulation(params)
        if success:
            st.toast(
                f"✓ {params['ticker']} simulation complete "
                f"({params['n_simulations']:,} paths)",
                icon="✅",
            )

    # ── Auto-run on first load with defaults ──────────────────────────────
    if st.session_state["result"] is None and not run_clicked:
        default_params = {
            "ticker":       cfg.app.default_ticker,
            "period":       "3y",
            "model_type":   "gbm",
            "n_simulations": 1_000,  # Reduced for faster initial load
            "n_days":        90,
            "use_ensemble":  False,
        }
        _run_simulation(default_params)

    # ── Guard: nothing to show yet ────────────────────────────────────────
    if st.session_state["result"] is None:
        st.info(
            "Configure the simulation in the sidebar and click "
            "**▶ Run Simulation** to get started.",
            icon="👈",
        )
        return

    # ── Unpack session state ──────────────────────────────────────────────
    result       = st.session_state["result"]
    clean        = st.session_state["clean"]
    hist_metrics = st.session_state["hist_metrics"]
    sim_metrics  = st.session_state["sim_metrics"]
    ticker       = st.session_state["ticker"]

    # ── Tabs ──────────────────────────────────────────────────────────────
    tab_sim, tab_risk, tab_bt, tab_model, tab_about = st.tabs([
        "📊 Simulation",
        "📉 Risk Metrics",
        "🔬 Backtesting",
        "🤖 Model Info",
        "ℹ️  About",
    ])

    with tab_sim:
        _tab_simulation(result, clean, hist_metrics, sim_metrics, ticker)

    with tab_risk:
        _tab_risk(result, clean, hist_metrics, sim_metrics)

    with tab_bt:
        _tab_backtest(clean, ticker)

    with tab_model:
        _tab_model(clean, ticker, result)

    with tab_about:
        _tab_about()


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    main()