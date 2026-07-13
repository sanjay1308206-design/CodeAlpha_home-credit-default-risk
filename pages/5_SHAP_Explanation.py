"""
pages/3_SHAP_Explanation.py
=============================

SHAP Explanation page: full model interpretability view, offering both:
    - Local explanation: pick (or re-enter) a single applicant and see
      the waterfall plot, force plot, and top-contributor table for
      that specific prediction.
    - Global explanation: a SHAP summary (beeswarm) plot computed over
      a sample of applicants, showing overall feature impact and
      direction across the portfolio.

The local mode reuses the same dynamic, schema-driven form-building
approach as `pages/2_Predict.py` (built from `artifacts.feature_columns`
rather than a hardcoded list) so it stays correct for any final feature
set. The global mode requires the same optional
`datasets/validation_sample.csv` contract used by the Dashboard page;
if it is absent, the page shows an honest "unavailable" state rather
than fabricating a summary plot from data that doesn't exist.
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from config import AppConfig, FEATURE_GROUPS
from utils.explainability import (
    ExplainabilityError,
    generate_force_plot_html,
    generate_summary_figure,
    generate_waterfall_figure,
    get_explainer,
    get_local_contributions,
)
from utils.helper import inject_custom_css, render_alert, render_section_divider
from utils.model_loader import ModelArtifactLoadError, ModelArtifacts, load_model_artifacts
from utils.preprocessor import PreprocessingError, preprocess_input

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title=f"SHAP Explanation · {AppConfig.APP_NAME}",
    page_icon=AppConfig.APP_ICON,
    layout="wide",
)

inject_custom_css()


def _build_grouped_schema(feature_columns: list[str]) -> dict[str, list[str]]:
    """
    Group feature columns into display sections using `FEATURE_GROUPS`,
    with a catch-all "Additional Details" group for unmatched columns.

    Args:
        feature_columns: The model's expected feature columns.

    Returns:
        Ordered mapping of section title -> list of column names.
    """
    remaining = list(feature_columns)
    grouped: dict[str, list[str]] = {}

    for group_name, group_cols in FEATURE_GROUPS.items():
        matched = [c for c in group_cols if c in remaining]
        if matched:
            grouped[group_name] = matched
            for c in matched:
                remaining.remove(c)

    if remaining:
        grouped["Additional Details"] = remaining

    return grouped


def _get_categorical_columns(artifacts: ModelArtifacts) -> set[str]:
    """
    Determine which model feature columns are categorical, from the
    fitted categorical imputer's or encoder's known column names.

    Args:
        artifacts: Loaded model artifacts bundle.

    Returns:
        Set of column names treated as categorical.
    """
    names = getattr(artifacts.cat_imputer, "feature_names_in_", None)
    if names is not None:
        return set(names)
    names = getattr(artifacts.ordinal_encoder, "feature_names_in_", None)
    if names is not None:
        return set(names)
    return set()


def _get_fitted_categories(artifacts: ModelArtifacts, column: str) -> list[str] | None:
    """
    Look up fitted category values for a categorical column from the
    ordinal encoder.

    Args:
        artifacts: Loaded model artifacts bundle.
        column: Column name to look up.

    Returns:
        List of category strings, or None if unavailable.
    """
    names = getattr(artifacts.ordinal_encoder, "feature_names_in_", None)
    categories = getattr(artifacts.ordinal_encoder, "categories_", None)
    if names is None or categories is None or column not in list(names):
        return None
    idx = list(names).index(column)
    return [str(c) for c in categories[idx]]


def render_applicant_input_form(artifacts: ModelArtifacts) -> pd.DataFrame | None:
    """
    Render a compact applicant input form and return a single-row raw
    DataFrame when submitted.

    Unlike the full Predict page, this form uses plain numeric/
    categorical widgets without unit conversion, since the goal here is
    explaining an already-scored feature vector rather than collecting
    a friendly business form. Numeric defaults come from the fitted
    imputer's learned statistics so the starting point is realistic.

    Args:
        artifacts: Loaded model artifacts bundle.

    Returns:
        A single-row DataFrame of raw feature values if the form was
        submitted this run, otherwise None.
    """
    categorical_columns = _get_categorical_columns(artifacts)
    grouped_schema = _build_grouped_schema(artifacts.feature_columns)

    num_names = getattr(artifacts.num_imputer, "feature_names_in_", None)
    num_stats = getattr(artifacts.num_imputer, "statistics_", None)

    with st.form("shap_applicant_form"):
        values: dict[str, object] = {}

        for section_title, columns in grouped_schema.items():
            st.markdown(render_section_divider(section_title), unsafe_allow_html=True)
            widget_cols = st.columns(min(3, len(columns)) or 1)
            for i, column in enumerate(columns):
                with widget_cols[i % len(widget_cols)]:
                    if column in categorical_columns:
                        options = _get_fitted_categories(artifacts, column) or ["Unknown"]
                        values[column] = st.selectbox(
                            column.replace("_", " ").title(), options=options, key=f"shap_field_{column}"
                        )
                    else:
                        default_value = 0.0
                        if num_names is not None and num_stats is not None and column in list(num_names):
                            default_value = float(num_stats[list(num_names).index(column)])
                        values[column] = st.number_input(
                            column.replace("_", " ").title(), value=default_value, key=f"shap_field_{column}"
                        )

        submitted = st.form_submit_button("🧬 Generate Explanation", width="stretch")

    if not submitted:
        return None

    return pd.DataFrame([values])[artifacts.feature_columns]


def render_local_explanation(artifacts: ModelArtifacts, raw_df: pd.DataFrame) -> None:
    """
    Render the local explanation section: top-contributor table,
    waterfall plot, and force plot for one applicant.

    Args:
        artifacts: Loaded model artifacts bundle.
        raw_df: Single-row raw applicant DataFrame to explain.
    """
    try:
        model_ready_row = preprocess_input(raw_df, artifacts)
    except PreprocessingError as exc:
        st.markdown(
            render_alert(str(exc), alert_type="danger", title="Preprocessing failed"),
            unsafe_allow_html=True,
        )
        return

    try:
        explainer = get_explainer(artifacts.model)
        contributions = get_local_contributions(explainer, model_ready_row, top_n=10)
    except ExplainabilityError as exc:
        st.markdown(
            render_alert(str(exc), alert_type="danger", title="Explanation failed"),
            unsafe_allow_html=True,
        )
        return

    st.markdown(render_section_divider("Top Contributing Features"), unsafe_allow_html=True)
    st.dataframe(
        contributions.rename(
            columns={
                "feature": "Feature",
                "value": "Applicant Value",
                "shap_value": "SHAP Value",
                "direction": "Effect",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown(render_section_divider("Waterfall Plot"), unsafe_allow_html=True)
    try:
        fig = generate_waterfall_figure(explainer, model_ready_row)
        st.pyplot(fig, transparent=True)
    except ExplainabilityError as exc:
        st.markdown(render_alert(str(exc), alert_type="warning"), unsafe_allow_html=True)

    st.markdown(render_section_divider("Force Plot"), unsafe_allow_html=True)
    try:
        force_html = generate_force_plot_html(explainer, model_ready_row)
        st.iframe(force_html, height=170)
    except ExplainabilityError as exc:
        st.markdown(render_alert(str(exc), alert_type="warning"), unsafe_allow_html=True)


def render_global_explanation(artifacts: ModelArtifacts) -> None:
    """
    Render the global explanation section: a SHAP summary plot computed
    over the optional validation sample.

    Args:
        artifacts: Loaded model artifacts bundle.
    """
    st.markdown(render_section_divider("Global Feature Impact"), unsafe_allow_html=True)

    sample_path = AppConfig.DATASETS_DIR / "validation_sample.csv"
    if not sample_path.exists():
        st.markdown(
            render_alert(
                "Add a sample at datasets/validation_sample.csv (model "
                "feature columns, with or without a TARGET column) to "
                "see the global SHAP summary plot across a portfolio "
                "of applicants.",
                alert_type="info",
                title="Global explanation unavailable",
            ),
            unsafe_allow_html=True,
        )
        return

    try:
        sample_df = pd.read_csv(sample_path)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to read validation sample for global SHAP summary.")
        st.markdown(
            render_alert(f"Could not read validation sample: {exc}", alert_type="danger"),
            unsafe_allow_html=True,
        )
        return

    missing = set(artifacts.feature_columns) - set(sample_df.columns)
    if missing:
        st.markdown(
            render_alert(
                f"Validation sample is missing {len(missing)} expected "
                f"feature column(s) and cannot be used for the global "
                f"summary plot.",
                alert_type="warning",
            ),
            unsafe_allow_html=True,
        )
        return

    feature_only_df = sample_df[artifacts.feature_columns].astype(float)
    max_rows = min(200, len(feature_only_df))
    plotted_sample = feature_only_df.sample(max_rows, random_state=AppConfig.RANDOM_STATE)

    try:
        explainer = get_explainer(artifacts.model)
        fig = generate_summary_figure(explainer, plotted_sample)
        st.pyplot(fig, transparent=True)
        st.caption(f"Computed from a random sample of {max_rows:,} applicant(s) in the validation set.")
    except ExplainabilityError as exc:
        st.markdown(render_alert(str(exc), alert_type="danger"), unsafe_allow_html=True)


def main() -> None:
    """Render the full SHAP Explanation page."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-icon">🧬</div>
            <h1 class="hero-title">Model Explainability</h1>
            <p class="hero-subtitle">Understand exactly why the model predicts what it predicts</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        artifacts = load_model_artifacts()
    except ModelArtifactLoadError as exc:
        st.markdown(
            render_alert(str(exc), alert_type="danger", title="Model artifacts unavailable"),
            unsafe_allow_html=True,
        )
        st.stop()
        return

    mode = st.radio(
        "Explanation scope",
        options=["Local (single applicant)", "Global (portfolio)"],
        horizontal=True,
    )

    if mode == "Local (single applicant)":
        raw_df = render_applicant_input_form(artifacts)
        if raw_df is not None:
            render_local_explanation(artifacts, raw_df)
    else:
        render_global_explanation(artifacts)


main()