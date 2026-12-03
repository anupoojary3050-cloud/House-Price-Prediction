"""Polished Streamlit dashboard for the California house value models."""

from pathlib import Path
from html import escape
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

from src.prediction import predict_with_all_models


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
FIGURE_DIR = ROOT_DIR / "reports" / "figures"
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "housing.csv"
COMPARISON_PATH = ROOT_DIR / "reports" / "model_comparison.csv"
MODEL_NAMES = [
    "linear_regression",
    "decision_tree_regressor",
    "random_forest_regressor",
    "gradient_boosting_regressor",
    "knn_regressor",
    "support_vector_regressor",
]
DISPLAY_NAMES = {
    "linear_regression": "Linear Regression",
    "decision_tree_regressor": "Decision Tree Regressor",
    "random_forest_regressor": "Random Forest Regressor",
    "gradient_boosting_regressor": "Gradient Boosting Regressor",
    "knn_regressor": "KNN Regressor",
    "support_vector_regressor": "Support Vector Regressor",
}
THEMES = {
    "Ocean": {
        "page": "#f2f7fc",
        "surface": "#ffffff",
        "text": "#172b4d",
        "muted": "#62748b",
        "border": "#dce6f1",
        "brand": "#2563eb",
        "accent": "#0f766e",
        "glow": "rgba(37, 99, 235, 0.12)",
        "glow_alt": "rgba(15, 118, 110, 0.11)",
        "dark": False,
    },
    "Forest": {
        "page": "#f2f7f2",
        "surface": "#ffffff",
        "text": "#183329",
        "muted": "#62796e",
        "border": "#d8e7dd",
        "brand": "#15803d",
        "accent": "#0f766e",
        "glow": "rgba(21, 128, 61, 0.12)",
        "glow_alt": "rgba(15, 118, 110, 0.11)",
        "dark": False,
    },
    "Sunset": {
        "page": "#fff7f2",
        "surface": "#ffffff",
        "text": "#42251f",
        "muted": "#85675f",
        "border": "#f0dfd6",
        "brand": "#ea580c",
        "accent": "#c2410c",
        "glow": "rgba(234, 88, 12, 0.12)",
        "glow_alt": "rgba(194, 65, 12, 0.11)",
        "dark": False,
    },
    "Midnight": {
        "page": "#0b1220",
        "surface": "#111c2f",
        "text": "#e5edf8",
        "muted": "#a9b8cb",
        "border": "#263750",
        "brand": "#60a5fa",
        "accent": "#5eead4",
        "glow": "rgba(96, 165, 250, 0.16)",
        "glow_alt": "rgba(94, 234, 212, 0.13)",
        "dark": True,
    },
    "Aurora": {
        "page": "#f0fbfa",
        "surface": "#ffffff",
        "text": "#123b45",
        "muted": "#597b7e",
        "border": "#d2eae7",
        "brand": "#0891b2",
        "accent": "#8b5cf6",
        "glow": "rgba(8, 145, 178, 0.14)",
        "glow_alt": "rgba(139, 92, 246, 0.13)",
        "dark": False,
    },
    "Lavender": {
        "page": "#f7f5ff",
        "surface": "#ffffff",
        "text": "#30264b",
        "muted": "#756b91",
        "border": "#e4def5",
        "brand": "#7c3aed",
        "accent": "#db2777",
        "glow": "rgba(124, 58, 237, 0.14)",
        "glow_alt": "rgba(219, 39, 119, 0.12)",
        "dark": False,
    },
    "Coral": {
        "page": "#fff5f3",
        "surface": "#ffffff",
        "text": "#492927",
        "muted": "#8c6965",
        "border": "#f2ddd8",
        "brand": "#e11d48",
        "accent": "#f97316",
        "glow": "rgba(225, 29, 72, 0.13)",
        "glow_alt": "rgba(249, 115, 22, 0.13)",
        "dark": False,
    },
}


def apply_theme(theme_name):
    """Apply a selectable color palette and small, accessible UI animations."""
    theme = THEMES[theme_name]
    css = """
    <style>
    :root {
        --page: %(page)s;
        --surface: %(surface)s;
        --text: %(text)s;
        --muted: %(muted)s;
        --border: %(border)s;
        --brand: %(brand)s;
        --accent: %(accent)s;
        --glow: %(glow)s;
        --glow-alt: %(glow_alt)s;
        color-scheme: %(color_scheme)s;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 0%% 5%%, var(--glow), transparent 32%%),
            radial-gradient(ellipse at 100%% 70%%, var(--glow-alt), transparent 30%%),
            var(--page);
        background-attachment: fixed;
        color: var(--text);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: var(--surface);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
    .block-container {
        max-width: 1380px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }
    h1, h2, h3, p, label, .stMarkdown { color: var(--text); }
    [data-testid="stCaptionContainer"], .stCaption { color: var(--muted); }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.4rem 2.7rem;
        margin: 0.35rem 0 1.6rem;
        border: 1px solid var(--border);
        border-radius: 26px;
        color: var(--text);
        background:
            radial-gradient(circle at 88%% 18%%, var(--glow), transparent 28%%),
            radial-gradient(circle at 12%% 100%%, var(--glow-alt), transparent 38%%),
            linear-gradient(135deg, var(--surface), var(--page));
        box-shadow: 0 24px 60px var(--glow), 0 8px 18px rgba(17, 34, 68, 0.06);
        animation: rise-in 650ms ease-out both;
        transform-style: preserve-3d;
        transition: transform 280ms ease, box-shadow 280ms ease;
        perspective: 1100px;
    }
    .hero:hover {
        transform: perspective(1100px) rotateX(1.2deg) rotateY(-0.7deg) translateY(-3px);
        box-shadow: 0 32px 72px var(--glow), 0 12px 24px rgba(17, 34, 68, 0.08);
    }
    .hero > * { position: relative; z-index: 1; transform: translateZ(16px); }
    .hero::before {
        content: "";
        position: absolute;
        width: 170px;
        height: 170px;
        top: -90px;
        right: 24%%;
        border: 1px solid var(--accent);
        border-radius: 50%%;
        opacity: 0.18;
        box-shadow: 0 0 0 18px var(--glow-alt), 0 0 0 38px var(--glow);
        animation: orbit-drift 12s ease-in-out infinite alternate;
        pointer-events: none;
    }
    .hero::after {
        content: "";
        position: absolute;
        width: 220px;
        height: 220px;
        right: -80px;
        bottom: -130px;
        border: 1px solid var(--brand);
        border-radius: 50%%;
        opacity: 0.18;
        box-shadow: 0 0 0 28px var(--glow), 0 0 0 58px var(--glow);
        animation: orbit-drift 10s ease-in-out infinite alternate-reverse;
        pointer-events: none;
    }
    .hero-kicker {
        color: var(--brand);
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        background: linear-gradient(90deg, var(--brand), var(--accent), var(--brand));
        background-size: 200%% 100%%;
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        animation: color-shift 7s ease-in-out infinite;
    }
    .hero h1 {
        margin: 0.5rem 0 0.45rem;
        font-size: clamp(2rem, 4vw, 3.2rem);
        letter-spacing: -0.045em;
        line-height: 1.1;
    }
    .hero p {
        max-width: 760px;
        margin: 0;
        color: var(--muted);
        font-size: 1.05rem;
        line-height: 1.7;
    }
    .hero-badge {
        display: inline-block;
        margin-top: 1.2rem;
        padding: 0.45rem 0.8rem;
        border: 1px solid var(--border);
        border-radius: 999px;
        background: var(--surface);
        color: var(--muted);
        font-size: 0.8rem;
        font-weight: 650;
    }
    .section-heading {
        margin: 1.2rem 0 0.25rem;
        font-size: 1.45rem;
        font-weight: 750;
        letter-spacing: -0.025em;
    }
    .section-copy {
        margin: 0 0 1.1rem;
        color: var(--muted);
        line-height: 1.6;
    }
    .mini-label {
        color: var(--muted);
        font-size: 0.74rem;
        font-weight: 750;
        letter-spacing: 0.09em;
        text-transform: uppercase;
    }
    .overview-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
        gap: 1rem;
        margin: 0.35rem 0 1.45rem;
        perspective: 1100px;
    }
    .overview-card {
        position: relative;
        overflow: hidden;
        min-height: 112px;
        padding: 1.1rem 1.2rem;
        border: 1px solid var(--border);
        border-radius: 17px;
        background:
            linear-gradient(145deg, var(--surface), var(--page));
        box-shadow: 0 10px 24px rgba(17, 34, 68, 0.055);
        transform-style: preserve-3d;
        transition: transform 240ms ease, box-shadow 240ms ease, border-color 240ms ease;
    }
    .overview-card:hover {
        transform: perspective(900px) translateY(-7px) rotateX(4deg) rotateY(-2deg);
        border-color: var(--brand);
        box-shadow: 0 22px 40px var(--glow);
    }
    .overview-card::after {
        content: "";
        position: absolute;
        width: 100px;
        height: 100px;
        right: -46px;
        bottom: -58px;
        border-radius: 50%%;
        background: var(--glow);
        pointer-events: none;
        transition: transform 300ms ease;
    }
    .overview-card:hover::after { transform: scale(1.7); }
    .overview-label {
        position: relative;
        z-index: 1;
        color: var(--muted);
        font-size: 0.79rem;
        font-weight: 700;
        letter-spacing: 0.025em;
    }
    .overview-value {
        position: relative;
        z-index: 1;
        margin-top: 0.55rem;
        color: var(--text);
        font-size: clamp(1.25rem, 2vw, 1.8rem);
        font-weight: 800;
        letter-spacing: -0.035em;
        line-height: 1.2;
        overflow-wrap: anywhere;
    }
    .best-model-card {
        padding: 1.15rem 1.3rem;
        margin: 0.5rem 0 1rem;
        border: 1px solid var(--border);
        border-left: 5px solid var(--accent);
        border-radius: 14px;
        background: var(--surface);
        box-shadow: 0 8px 24px rgba(17, 34, 68, 0.05);
    }
    .best-model-card strong { color: var(--accent); }
    [data-testid="stMetric"] {
        position: relative;
        overflow: hidden;
        padding: 1.15rem 1.2rem;
        border: 1px solid var(--border);
        border-radius: 17px;
        background: var(--surface);
        box-shadow: 0 10px 24px rgba(17, 34, 68, 0.055);
        transform-style: preserve-3d;
        transition: transform 240ms ease, box-shadow 240ms ease, border-color 240ms ease;
    }
    [data-testid="stMetric"]:hover {
        transform: perspective(900px) translateY(-7px) rotateX(3deg) rotateY(-1.5deg) scale(1.015);
        border-color: var(--brand);
        box-shadow: 0 22px 38px var(--glow), 0 8px 18px rgba(17, 34, 68, 0.06);
    }
    [data-testid="stMetric"]::after {
        content: "";
        position: absolute;
        width: 90px;
        height: 90px;
        right: -40px;
        top: -48px;
        border-radius: 50%%;
        background: var(--glow);
        transition: transform 300ms ease;
        pointer-events: none;
    }
    [data-testid="stMetric"]:hover::after { transform: scale(1.8); }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--text); }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--border);
        border-radius: 18px;
        background: var(--surface);
        transform-style: preserve-3d;
        transition: transform 220ms ease, box-shadow 220ms ease, border-color 220ms ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: perspective(1100px) rotateX(1deg) translateY(-3px);
        border-color: var(--brand);
        box-shadow: 0 18px 36px var(--glow);
    }
    [data-testid="stImage"] img {
        border: 1px solid var(--border);
        border-radius: 16px;
        transition: transform 220ms ease, box-shadow 220ms ease;
    }
    [data-testid="stImage"] img:hover {
        transform: perspective(900px) translateY(-5px) rotateX(2deg) scale(1.012);
        box-shadow: 0 22px 42px var(--glow);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        padding: 0.35rem;
        border: 1px solid var(--border);
        border-radius: 14px;
        background: var(--surface);
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.8rem;
        padding: 0 1rem;
        border-radius: 10px;
        color: var(--muted);
        transition: background 160ms ease, color 160ms ease;
    }
    .stTabs [data-baseweb="tab"]:hover { background: var(--glow); color: var(--brand); }
    .stTabs [aria-selected="true"] {
        background: var(--glow);
        color: var(--brand);
        font-weight: 750;
    }
    .stButton > button, [data-testid="stFormSubmitButton"] button {
        min-height: 2.8rem;
        border: 0;
        border-radius: 11px;
        background: var(--brand);
        color: #ffffff;
        font-weight: 750;
        transition: transform 160ms ease, filter 160ms ease, box-shadow 160ms ease;
    }
    .stButton > button p, [data-testid="stFormSubmitButton"] button p {
        color: #ffffff;
        font-weight: 750;
    }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {
        transform: perspective(500px) translateY(-3px) rotateX(4deg) scale(1.015);
        filter: brightness(1.06);
        box-shadow: 0 14px 28px var(--glow);
    }
    .stButton > button:focus-visible, [data-testid="stFormSubmitButton"] button:focus-visible {
        outline: 3px solid var(--accent);
        outline-offset: 3px;
    }
    [data-testid="stDataFrame"] {
        overflow: hidden;
        border: 1px solid var(--border);
        border-radius: 14px;
    }
    [data-testid="stExpander"] {
        border-color: var(--border);
        border-radius: 13px;
        background: var(--surface);
    }
    @keyframes rise-in {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes orbit-drift {
        from { transform: translate3d(0, 0, 0) rotate(0deg); }
        to { transform: translate3d(-18px, 12px, 0) rotate(18deg); }
    }
    @keyframes color-shift {
        0%%, 100%% { background-position: 0%% center; }
        50%% { background-position: 100%% center; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: 0.01ms !important;
        }
    }
    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 3rem; }
        .hero { padding: 1.6rem 1.35rem; border-radius: 19px; }
        .stTabs [data-baseweb="tab"] { padding: 0 0.55rem; font-size: 0.8rem; }
            .overview-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.65rem; }
            .overview-card { min-height: 102px; padding: 0.9rem; }
            .overview-value { font-size: 1.2rem; }
    }
    </style>
    """ % {
        **theme,
        "color_scheme": "dark" if theme["dark"] else "light",
    }
    st.markdown(css, unsafe_allow_html=True)


def section_heading(title, description=None):
    """Render a consistent title and optional helper text for a page section."""
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if description:
        st.markdown(f'<div class="section-copy">{description}</div>', unsafe_allow_html=True)


def show_figure(filename, caption):
    """Show a generated chart inside a softly bordered card."""
    figure_path = FIGURE_DIR / filename
    if figure_path.exists():
        with st.container(border=True):
            st.image(str(figure_path), caption=caption, use_container_width=True)
    else:
        st.info("Charts are created during training. Run `python train.py` to generate them.")


def load_comparison():
    """Load model metrics when available, otherwise return an empty result."""
    if not COMPARISON_PATH.exists():
        return None
    comparison = pd.read_csv(COMPARISON_PATH)
    required_columns = {"model", "r2_score", "mae", "rmse"}
    if comparison.empty or not required_columns.issubset(comparison.columns):
        return None
    return comparison


def create_prediction_chart(prediction_table, theme_name, best_name=None):
    """Build a compact, dollar-formatted prediction comparison chart."""
    theme = THEMES[theme_name]
    chart_data = prediction_table.sort_values("Estimated median value (USD)")
    colors = [
        theme["accent"] if best_name and model == best_name else theme["brand"]
        for model in chart_data["Model"]
    ]
    figure, axis = plt.subplots(figsize=(8, 4.2))
    figure.patch.set_facecolor(theme["surface"])
    axis.set_facecolor(theme["surface"])
    bars = axis.barh(
        chart_data["Model"],
        chart_data["Estimated median value (USD)"],
        color=colors,
        height=0.62,
        zorder=3,
    )
    axis.set_title("Estimated District Median Value", color=theme["text"], weight="bold", pad=14)
    axis.set_xlabel("Estimated value (USD)", color=theme["muted"])
    axis.set_ylabel("")
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value / 1000:,.0f}k"))
    axis.tick_params(axis="x", colors=theme["muted"])
    axis.tick_params(axis="y", colors=theme["text"], labelsize=9)
    axis.grid(axis="x", color=theme["border"], linewidth=0.8, zorder=0)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_visible(False)
    axis.spines["bottom"].set_color(theme["border"])
    axis.set_xlim(0, max(chart_data["Estimated median value (USD)"].max() * 1.18, 1))
    for bar, value in zip(bars, chart_data["Estimated median value (USD)"]):
        axis.text(
            value + axis.get_xlim()[1] * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"${value:,.0f}",
            va="center",
            color=theme["text"],
            fontsize=8,
        )
    figure.tight_layout()
    return figure


st.set_page_config(
    page_title="California House Value Studio",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.markdown("## 🏡 Housing Studio")
    st.caption("A friendly machine-learning dashboard")
    theme_name = st.selectbox("Appearance", list(THEMES.keys()), index=0)
    st.markdown("---")
    st.markdown("**Quick facts**")
    st.caption("📍 California census districts")
    st.caption("🤖 Six regression models")
    st.caption("💵 Target shown in US dollars")
    st.markdown("---")
    st.caption("Built with Python · Streamlit · Scikit-learn")

apply_theme(theme_name)
comparison = load_comparison()

st.markdown(
    """
    <section class="hero">
        <div class="hero-kicker">California Housing · Machine Learning</div>
        <h1>Find the story behind a home value.</h1>
        <p>
            Explore California housing data, compare six trained models, and get
            district-level median value estimates in one interactive workspace.
        </p>
        <span class="hero-badge">A visual, beginner-friendly data science project</span>
    </section>
    """,
    unsafe_allow_html=True,
)

if comparison is not None:
    best_model = comparison.loc[comparison["rmse"].idxmin()]
    best_model_name = best_model["model"]
    best_rmse_dollars = best_model["rmse"] * 100_000
else:
    best_model_name = "Train models to see results"
    best_rmse_dollars = None

if RAW_DATA_PATH.exists():
    try:
        with RAW_DATA_PATH.open(encoding="utf-8") as dataset_file:
            dataset_rows = sum(1 for _ in dataset_file) - 1
    except OSError:
        dataset_rows = None
else:
    dataset_rows = None

st.markdown(
    f"""
    <div class="overview-grid">
        <div class="overview-card">
            <div class="overview-label">Housing districts</div>
            <div class="overview-value">{f"{dataset_rows:,}" if dataset_rows is not None else "Not loaded"}</div>
        </div>
        <div class="overview-card">
            <div class="overview-label">Trained models</div>
            <div class="overview-value">6 models</div>
        </div>
        <div class="overview-card">
            <div class="overview-label">Best by test RMSE</div>
            <div class="overview-value">{escape(best_model_name.replace(" Regressor", ""))}</div>
        </div>
        <div class="overview-card">
            <div class="overview-label">Best RMSE · approx. USD</div>
            <div class="overview-value">{f"${best_rmse_dollars:,.0f}" if best_rmse_dollars is not None else "Not available"}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_data, tab_models, tab_about = st.tabs(
    ["✨  Predict", "📊  Explore data", "🏆  Compare models", "ℹ️  About"]
)

with tab_predict:
    section_heading(
        "Estimate a district's median value",
        "Adjust the district characteristics, then compare estimates from all six models.",
    )
    input_column, result_column = st.columns([1.05, 0.95], gap="large")

    with input_column:
        with st.container(border=True):
            st.markdown("### District characteristics")
            st.caption("Use the sliders or type a value. No construction-year field is used.")
            with st.form("prediction_form"):
                left_fields, right_fields = st.columns(2)
                fields = [
                    ("MedInc", "Median income · $10,000s", 3.87, 0.5, 15.0),
                    ("HouseAge", "Median age · years", 29.0, 1.0, 52.0),
                    ("AveRooms", "Average rooms", 5.4, 1.0, 20.0),
                    ("AveBedrms", "Average bedrooms", 1.1, 0.5, 5.0),
                    ("Population", "Population", 1425.0, 1.0, 35000.0),
                    ("AveOccup", "Average occupancy", 3.0, 0.5, 20.0),
                    ("Latitude", "Latitude", 35.6, 32.0, 42.0),
                    ("Longitude", "Longitude", -119.5, -125.0, -114.0),
                ]
                input_values = {}
                for index, (feature, label, default, minimum, maximum) in enumerate(fields):
                    column = left_fields if index % 2 == 0 else right_fields
                    input_values[feature] = column.number_input(
                        label,
                        min_value=float(minimum),
                        max_value=float(maximum),
                        value=float(default),
                        help=f"Dataset feature: {feature}",
                        key=f"input_{feature}",
                    )
                submitted = st.form_submit_button(
                    "✨  Compare all six estimates",
                    type="primary",
                    use_container_width=True,
                )

    with result_column:
        with st.container(border=True):
            st.markdown("### Your estimate")
            st.caption("Predictions are district median values, converted to US dollars.")
            if submitted:
                missing_models = [
                    name for name in MODEL_NAMES if not (MODEL_DIR / f"{name}.joblib").exists()
                ]
                if missing_models:
                    st.error(
                        "Some model files are missing. Run `python train.py` from the project folder."
                    )
                else:
                    try:
                        predictions = predict_with_all_models(input_values, MODEL_DIR, MODEL_NAMES)
                        prediction_table = pd.DataFrame(
                            [
                                {
                                    "Model": DISPLAY_NAMES[name],
                                    "Estimated median value (USD)": value * 100_000,
                                }
                                for name, value in predictions.items()
                            ]
                        ).sort_values("Estimated median value (USD)", ascending=False)

                        if comparison is not None:
                            st.markdown(
                                f'<div class="best-model-card"><span class="mini-label">'
                                f'Best test-set model</span><br><strong>{best_model_name}</strong>'
                                f'<br><span class="section-copy">Test RMSE ≈ '
                                f'${best_rmse_dollars:,.0f}</span></div>',
                                unsafe_allow_html=True,
                            )
                        prediction_figure = create_prediction_chart(
                            prediction_table,
                            theme_name,
                            best_model_name if comparison is not None else None,
                        )
                        st.pyplot(prediction_figure, use_container_width=True)
                        plt.close(prediction_figure)
                        st.dataframe(
                            prediction_table.style.format(
                                {"Estimated median value (USD)": "${:,.0f}"}
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.caption(
                            "These are model estimates for educational use, not financial advice."
                        )
                    except (
                        OSError,
                        EOFError,
                        ValueError,
                        KeyError,
                        ImportError,
                        pickle.UnpicklingError,
                    ) as error:
                        st.error(f"Could not create predictions: {error}")
                        st.info("Confirm that training completed successfully by running `python train.py`.")
            else:
                st.markdown(
                    """
                    <div class="best-model-card">
                        <span class="mini-label">Ready when you are</span><br>
                        <strong>Enter district details</strong><br>
                        <span class="section-copy">
                            Your six model estimates and comparison chart will appear here.
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    "The app predicts a census district's median value—not an individual home's sale price."
                )

with tab_data:
    section_heading(
        "A closer look at the data",
        "Visual summaries of the target, district features, relationships, geography, and outliers.",
    )
    if RAW_DATA_PATH.exists():
        housing_data = pd.read_csv(RAW_DATA_PATH)
        data_metrics = st.columns(3)
        data_metrics[0].metric("District records", f"{len(housing_data):,}")
        data_metrics[1].metric("Dataset columns", str(len(housing_data.columns)))
        data_metrics[2].metric("Missing cells", f"{int(housing_data.isna().sum().sum()):,}")
        st.caption(
            "The target is from 1990 census data and is expressed in units of $100,000."
        )
        with st.expander("Preview the raw dataset"):
            st.dataframe(housing_data.head(10), use_container_width=True, hide_index=True)
    else:
        st.warning("Dataset not found. Run `python prepare_data.py` or `python train.py` first.")

    chart_rows = [
        [
            ("house_price_distribution.png", "House value distribution"),
            ("california_geography.png", "District geography and house values"),
        ],
        [
            ("feature_distributions.png", "Input feature distributions"),
            ("correlation_heatmap.png", "Feature and target correlations"),
        ],
        [
            ("income_vs_house_value.png", "Median income and house value"),
            ("feature_outliers.png", "Feature outliers (IQR method)"),
        ],
    ]
    for chart_row in chart_rows:
        left_chart, right_chart = st.columns(2, gap="large")
        for column, chart in zip((left_chart, right_chart), chart_row):
            with column:
                show_figure(*chart)

with tab_models:
    section_heading(
        "Choose models with evidence",
        "Metrics are calculated on the same held-out test set. Lower MAE and RMSE are better.",
    )
    if comparison is not None:
        best_model = comparison.loc[comparison["rmse"].idxmin()]
        metric_columns = st.columns(3)
        metric_columns[0].metric("Best model", best_model["model"])
        metric_columns[1].metric("Best test RMSE", f"{best_model['rmse']:.4f}")
        metric_columns[2].metric("Best test R²", f"{best_model['r2_score']:.4f}")

        figure_column, details_column = st.columns([1.05, 0.95], gap="large")
        with figure_column:
            show_figure("model_rmse_comparison.png", "Test RMSE for the six trained models")
        with details_column:
            with st.container(border=True):
                st.markdown("### Full model scorecard")
                st.dataframe(
                    comparison.style.format(
                        {"r2_score": "{:.4f}", "mae": "{:.4f}", "rmse": "{:.4f}"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "MAE and RMSE are in target units of $100,000. Multiply by 100,000 "
                    "to express the error in dollars."
                )
        st.info(
            f"**Best by test RMSE:** {best_model['model']} — "
            f"approximately ${best_model['rmse'] * 100000:,.0f} RMSE."
        )
    else:
        st.warning(
            "Model comparison results are unavailable. Run `python train.py` to train the models."
        )

with tab_about:
    section_heading(
        "How this project works",
        "A small end-to-end machine-learning workflow, designed to be easy to explore.",
    )
    overview_left, overview_right = st.columns(2, gap="large")
    with overview_left:
        with st.container(border=True):
            st.markdown("### The workflow")
            st.markdown(
                """
                1. Download and inspect California Housing data.
                2. Split the data before fitting preprocessing.
                3. Impute and scale features inside each model pipeline.
                4. Train six regressors and compare test-set metrics.
                5. Save model pipelines and use them in this interactive app.
                """
            )
    with overview_right:
        with st.container(border=True):
            st.markdown("### Important context")
            st.markdown(
                """
                - The data describes California census districts from 1990.
                - Predictions estimate district medians, not individual home sale prices.
                - The target uses units of $100,000; predictions here are converted to dollars.
                - The dataset does not contain a construction-year feature.
                - Outliers are shown for analysis and are not automatically removed.
                """
            )

    with st.expander("What do the evaluation metrics mean?"):
        st.markdown(
            """
            - **R²:** how much variation the model explains; closer to 1 is generally better.
            - **MAE:** average absolute prediction error.
            - **RMSE:** error that penalizes larger misses more; the project highlights the
              model with the lowest test RMSE.
            """
        )
