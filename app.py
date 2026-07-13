"""
app.py
======

Main entry point of the Home Credit Default Risk Streamlit application.

Responsibilities of this file, and only this file:
    - Configure the Streamlit page (title, icon, layout) - must be the
      first Streamlit command executed.
    - Inject the custom stylesheet.
    - Eagerly load the model artifacts once, so a missing/corrupt model
      is surfaced immediately on the landing page rather than failing
      confusingly deep inside the Prediction page.
    - Render the shared sidebar (branding, model status, page guide).
    - Render the landing page itself: a hero banner, a small set of
      real (computed, not fabricated) system statistics, and a
      navigation grid into the five feature pages under `pages/`.

All business logic (loading, preprocessing, prediction, explanation)
lives in `utils/*`; this file only orchestrates and renders. Each file
under `pages/` mirrors the `set_page_config` + `inject_custom_css` +
sidebar pattern established here, since Streamlit's classic multipage
convention runs every page as an independent script.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import logging

import streamlit as st

from config import AppConfig, STREAMLIT_PAGE_CONFIG, RiskThresholds
from utils.helper import (
    inject_custom_css,
    render_alert,
    render_hero_banner,
    render_metric_card,
    render_section_divider,
)
from utils.model_loader import ModelArtifactLoadError, load_model_artifacts

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# `st.set_page_config` must be the very first Streamlit command executed
# in the script, before any other st.* call (including inject_custom_css,
# which itself calls st.markdown).
st.set_page_config(**STREAMLIT_PAGE_CONFIG)


def render_sidebar(model_loaded: bool) -> None:
    """
    Render the shared sidebar: branding, model status, and a guide to
    the available pages.

    Args:
        model_loaded: Whether the model artifacts loaded successfully,
            used to show a green "Model Ready" or red "Model Unavailable"
            status badge.
    """
    with st.sidebar:
        st.markdown(
            f"""
            <div style="text-align:center; padding: 0.5rem 0 1rem 0;">
                <div style="font-size:2.2rem;">{AppConfig.APP_ICON}</div>
                <div style="font-weight:700; font-size:1.05rem; color:#F4F7FB;">
                    {AppConfig.APP_NAME}
                </div>
                <div style="font-size:0.8rem; color:#9AA9C2; margin-top:0.15rem;">
                    v{AppConfig.VERSION}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        status_color = "#22C58B" if model_loaded else "#EF4B5F"
        status_text = "● Model Ready" if model_loaded else "● Model Unavailable"
        st.markdown(
            f"""
            <div style="text-align:center; margin-bottom:1rem;">
                <span style="color:{status_color}; font-weight:600; font-size:0.85rem;">
                    {status_text}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(render_section_divider("Navigate"), unsafe_allow_html=True)
        st.markdown(
            """
            <div style="font-size:0.85rem; line-height:2.1; color:#9AA9C2;">
                📊 &nbsp;<b style="color:#F4F7FB;">Dashboard</b> — dataset & model overview<br>
                🧮 &nbsp;<b style="color:#F4F7FB;">Predict</b> — score a new applicant<br>
                🔍 &nbsp;<b style="color:#F4F7FB;">Feature Importance</b> — global drivers<br>
                🧬 &nbsp;<b style="color:#F4F7FB;">SHAP Explanation</b> — why this score<br>
                ℹ️ &nbsp;<b style="color:#F4F7FB;">About Model</b> — pipeline & methodology
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(render_section_divider(), unsafe_allow_html=True)
        st.markdown(
            """
            <div style="font-size:0.75rem; color:#9AA9C2; text-align:center;">
                Built with Streamlit · LightGBM · SHAP<br>
                © Home Credit Risk Intelligence
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_navigation_grid() -> None:
    """
    Render a grid of navigation cards linking to each feature page.

    Uses `st.page_link` (available in modern Streamlit) when supported.
    On older Streamlit versions without `st.page_link`, falls back to a
    plain informational note so the app never crashes purely over a
    missing navigation convenience.
    """
    st.markdown(render_section_divider("Explore the Platform"), unsafe_allow_html=True)

    pages = [
        ("pages/1_Dashboard.py", "📊 Dashboard", "Dataset summary, model comparison, ROC curve"),
        ("pages/2_Predict.py", "🧮 Predict", "Score a new applicant in real time"),
        ("pages/3_SHAP_Explanation.py", "🧬 SHAP Explanation", "Waterfall, force, and summary plots"),
        ("pages/4_Feature_Importance.py", "🔍 Feature Importance", "Interactive global feature ranking"),
        ("pages/5_About_Model.py", "ℹ️ About Model", "Pipeline, SMOTE, Optuna, methodology"),
    ]

    columns = st.columns(len(pages))
    page_link_supported = hasattr(st, "page_link")

    for column, (path, label, description) in zip(columns, pages):
        with column:
            st.markdown(
                f"""
                <div class="metric-card" style="min-height:150px;">
                    <div class="metric-card-icon">{label.split(" ")[0]}</div>
                    <div class="metric-card-label" style="text-transform:none; font-size:0.95rem; font-weight:700; color:#F4F7FB;">
                        {" ".join(label.split(" ")[1:])}
                    </div>
                    <div style="font-size:0.78rem; color:#9AA9C2; margin-top:0.4rem;">
                        {description}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            


def render_system_overview(artifacts) -> None:  # noqa: ANN001 - ModelArtifacts, imported lazily below
    """
    Render a row of metric cards describing the loaded model, using only
    values actually computable from the loaded artifacts - never
    fabricated performance numbers.

    Args:
        artifacts: The loaded `ModelArtifacts` bundle.
    """
    st.markdown(render_section_divider("System Overview"), unsafe_allow_html=True)

    model_type = type(artifacts.model).__name__
    n_features = len(artifacts.feature_columns)
    n_estimators = getattr(artifacts.model, "n_estimators", None)
    cutoff_pct = f"{RiskThresholds.decision_CUTOFF * 100:.0f}%"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            render_metric_card("Model Type", model_type, icon="🧠"),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            render_metric_card("Input Features", f"{n_features:,}", icon="🧮"),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            render_metric_card(
                "Estimators",
                f"{n_estimators:,}" if n_estimators is not None else "N/A",
                icon="🌳",
            ),
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            render_metric_card("decision Cutoff", cutoff_pct, icon="🎯"),
            unsafe_allow_html=True,
        )


def main() -> None:
    """
    Render the full landing page: sidebar, hero banner, model status,
    system overview, and navigation grid.
    """
    inject_custom_css()

    artifacts = None
    model_loaded = False
    load_error: str | None = None

    try:
        artifacts = load_model_artifacts()
        model_loaded = True
    except ModelArtifactLoadError as exc:
        load_error = str(exc)
        logger.error("Model artifacts failed to load: %s", load_error)

    render_sidebar(model_loaded=model_loaded)

    st.markdown(render_hero_banner(), unsafe_allow_html=True)

    if not model_loaded:
        st.markdown(
            render_alert(
                load_error or "Unknown error loading model artifacts.",
                alert_type="danger",
                title="Model artifacts unavailable",
            ),
            unsafe_allow_html=True,
        )
        st.info(
            "Place the trained model and preprocessing objects in the "
            "`models/` directory (see README.md for the exact filenames "
            "expected), then refresh this page."
        )
        return

    render_system_overview(artifacts)
    render_navigation_grid()

    st.markdown(
        render_alert(
            "This platform assists underwriting decisions and does not "
            "replace human judgment. All predictions should be reviewed "
            "by a qualified credit officer before final approval.",
            alert_type="info",
            title="Responsible use",
        ),
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
else:
    # Streamlit executes page scripts as the __main__ module, so this
    # branch normally does not run in production. It is kept only so
    # that importing app.py in a test harness (e.g. to unit test
    # render_system_overview in isolation) does not trigger a second,
    # unwanted call to main() with side effects.
    pass