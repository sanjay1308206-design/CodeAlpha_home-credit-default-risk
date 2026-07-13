"""
pages/1_Dashboard.py
=====================

Dashboard page: the executive summary view of the platform.

Renders, in order:
    1. A page-specific hero section.
    2. Quick navigation cards to every other page in the app.
    3. Dataset summary metric cards, computed from an optional
       validation sample if one is present on disk.
    4. Model information (architecture / hyperparameters), read
       directly off the loaded model artifact - never fabricated.
    5. Live model performance metrics (Accuracy, ROC-AUC, Precision,
       Recall, F1) and an interactive ROC curve, computed by actually
       running the loaded model against that same validation sample.
       If no validation sample is present, this section shows an
       honest "not available" state instead of placeholder figures.
    6. A top-10 global feature importance preview chart (from the
       precomputed `feature_importance.csv` artifact).
    7. An interactive predicted risk-tier distribution chart, built
       using the real `classify_risk` logic from `utils/predictor.py`.
    8. An optional, on-demand global SHAP summary plot, built using
       `utils/explainability.py` against the same validation sample.
    9. A pipeline architecture diagram.
    10. A project summary card.

Optional data contract:
    If you want the ROC curve / live metrics / risk-distribution /
    SHAP sections populated, place a CSV at
    `datasets/validation_sample.csv` containing exactly the model's
    `feature_columns` (see `models/feature_columns.pkl`) plus a
    `TARGET` column (0 = repaid, 1 = defaulted). This is intentionally
    optional: the page is fully functional either way, it simply cannot
    compute real performance metrics without real labeled data to
    evaluate against.

Navigation:
    The page-link targets below assume the following file names for
    the rest of the multipage app. Adjust `NAV_ITEMS` if your actual
    filenames differ:
        pages/1_Dashboard.py            -> Dashboard (this page)
        pages/2_Single_Prediction.py    -> Single Prediction
        pages/3_Batch_Prediction.py     -> Batch Prediction
        pages/4_SHAP_Explanation.py     -> SHAP Explanation
        pages/5_Feature_Importance.py   -> Feature Importance
        pages/6_About_Model.py          -> About Model
"""

from __future__ import annotations

import logging
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import AppConfig, Colors, RiskLabels, RiskThresholds
from utils.helper import (
    format_compact_number,
    format_percentage,
    inject_custom_css,
    render_alert,
    render_metric_card,
    render_section_divider,
)
from utils.model_loader import ModelArtifactLoadError, load_model_artifacts
from utils.predictor import classify_risk
from utils.explainability import (
    ExplainabilityError,
    generate_summary_figure,
    get_explainer,
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title=f"Dashboard · {AppConfig.APP_NAME}",
    page_icon=AppConfig.APP_ICON,
    layout="wide",
)

inject_custom_css()


# ---------------------------------------------------------------------------
# Navigation targets - adjust paths here if your actual filenames differ.
# ---------------------------------------------------------------------------
NAV_ITEMS: list[dict[str, str]] = [
    {
        "page": "pages/1_Dashboard.py",
        "label": "Dashboard",
        "icon": "📊",
        "description": "Executive overview & live model metrics.",
    },
    {
        "page": "pages/2_Single_Prediction.py",
        "label": "Single Prediction",
        "icon": "🧾",
        "description": "Score one applicant in real time.",
    },
    {
        "page": "pages/3_Batch_Prediction.py",
        "label": "Batch Prediction",
        "icon": "📁",
        "description": "Score a CSV of many applicants at once.",
    },
    {
        "page": "pages/4_SHAP_Explanation.py",
        "label": "SHAP Explanation",
        "icon": "🧬",
        "description": "Understand why a prediction was made.",
    },
    {
        "page": "pages/5_Feature_Importance.py",
        "label": "Feature Importance",
        "icon": "📈",
        "description": "Full, searchable global feature ranking.",
    },
    {
        "page": "pages/6_About_Model.py",
        "label": "About Model",
        "icon": "ℹ️",
        "description": "Model lineage, training details & docs.",
    },
]


@st.cache_data(show_spinner=False)
def load_validation_sample(feature_columns: tuple[str, ...]) -> pd.DataFrame | None:
    """
    Load the optional labeled validation sample used to compute live
    performance metrics.

    Args:
        feature_columns: The model's expected feature columns, passed
            in (rather than read from a closure) so Streamlit's data
            cache correctly invalidates if the underlying model changes.

    Returns:
        A DataFrame with `feature_columns` plus a "TARGET" column, or
        None if the file does not exist, is unreadable, or is missing
        the "TARGET" column.
    """
    path = AppConfig.DATASETS_DIR / "validation_sample.csv"
    if not path.exists():
        logger.info("No validation sample found at '%s'.", path)
        return None

    try:
        df = pd.read_csv(path)
    except Exception:  # noqa: BLE001
        logger.exception("Failed to read validation sample at '%s'.", path)
        return None

    if "TARGET" not in df.columns:
        logger.warning(
            "Validation sample at '%s' is missing a 'TARGET' column; "
            "ignoring for live metrics.",
            path,
        )
        return None

    missing_features = set(feature_columns) - set(df.columns)
    if missing_features:
        logger.warning(
            "Validation sample is missing %d expected feature column(s): "
            "%s. Ignoring for live metrics.",
            len(missing_features),
            sorted(missing_features),
        )
        return None

    return df


def render_navigation_cards() -> None:
    """
    Render a row of professional navigation cards linking to every page
    in the app, so the Dashboard doubles as a home/landing screen.
    """
    st.markdown(render_section_divider("Explore the Platform"), unsafe_allow_html=True)

    cols = st.columns(3)
    for i, item in enumerate(NAV_ITEMS):
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="text-align:center; padding: 0.25rem 0 0.5rem 0;">
                        <div style="font-size:1.7rem;">{item['icon']}</div>
                        <div style="font-weight:700; color:#F4F7FB; font-size:1rem; margin-top:0.3rem;">
                            {item['label']}
                        </div>
                        <div style="font-size:0.8rem; color:#9AA9C2; margin-top:0.3rem; line-height:1.4; min-height:2.4rem;">
                            {item['description']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.page_link(item["page"], label=f"Open {item['label']}", icon="➡️")


def render_dataset_summary(validation_df: pd.DataFrame | None, n_features: int) -> None:
    """
    Render dataset summary metric cards.

    Args:
        validation_df: The optional validation sample, or None if
            unavailable.
        n_features: Number of features the model expects, always known
            regardless of whether a validation sample is present.
    """
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown(render_section_divider("Dataset Statistics"), unsafe_allow_html=True)

    if validation_df is None:
        st.markdown(
            render_metric_card("Model Features", f"{n_features:,}", icon="🧮"),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_alert(
                "No labeled validation sample found at "
                "datasets/validation_sample.csv, so dataset-level "
                "statistics (row count, default rate, missing-value "
                "rate) cannot be computed. This does not affect "
                "single-applicant predictions on the Predict page.",
                alert_type="info",
                title="Dataset statistics unavailable",
            ),
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    n_rows = len(validation_df)
    default_rate = validation_df["TARGET"].mean()
    missing_rate = validation_df.drop(columns="TARGET").isna().mean().mean()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            render_metric_card("Applicants (Sample)", format_compact_number(n_rows), icon="👥"),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            render_metric_card("Model Features", f"{n_features:,}", icon="🧮"),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            render_metric_card("Default Rate", format_percentage(default_rate), icon="📉"),
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            render_metric_card("Missing Values", format_percentage(missing_rate), icon="🕳️"),
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_model_information(model: object, n_features: int) -> None:
    """
    Render a card summarizing the loaded model's architecture and
    configuration, read directly off the model object and config
    thresholds - never fabricated.

    Args:
        model: The loaded, trained model.
        n_features: Number of features the model expects.
    """
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown(render_section_divider("Model Information"), unsafe_allow_html=True)

    model_type = type(model).__name__

    params: dict[str, object] = {}
    if hasattr(model, "get_params"):
        try:
            raw_params = model.get_params()
            for key in ("n_estimators", "learning_rate", "max_depth", "num_leaves", "objective"):
                if key in raw_params and raw_params[key] is not None:
                    params[key] = raw_params[key]
        except Exception:  # noqa: BLE001
            logger.exception("Could not introspect model.get_params().")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            render_metric_card("Algorithm", model_type, icon="🌳"),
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
                "decision Cutoff", format_percentage(RiskThresholds.decision_CUTOFF), icon="🎚️"
            ),
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            render_metric_card("Model Version", AppConfig.VERSION, icon="🏷️"),
            unsafe_allow_html=True,
        )

    if params:
        param_html = " &nbsp;•&nbsp; ".join(f"<b>{k}</b>: {v}" for k, v in params.items())
        st.markdown(
            f"""
            <div class="metric-card" style="text-align:left; margin-top:0.75rem;">
                <div style="font-weight:700; color:#F4F7FB; font-size:0.9rem;">Hyperparameters</div>
                <div style="font-size:0.82rem; color:#9AA9C2; margin-top:0.4rem;">{param_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_roc_and_metrics(
    model: object, validation_df: pd.DataFrame | None, feature_columns: list[str]
) -> tuple[pd.Series, pd.Series] | None:
    """
    Compute and render live model performance metrics and the ROC curve
    by running the actual loaded model against the validation sample.

    Args:
        model: The loaded, trained model.
        validation_df: The optional validation sample, or None if
            unavailable.
        feature_columns: The model's expected feature columns, in
            training order.

    Returns:
        A tuple of (y_true, y_proba) if metrics were computed, so other
        sections (risk distribution chart) can reuse them without
        recomputing predictions. None if unavailable.
    """
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown(render_section_divider("Model Performance"), unsafe_allow_html=True)

    if validation_df is None:
        st.markdown(
            render_alert(
                "Add a labeled sample at datasets/validation_sample.csv "
                "(model feature columns plus a TARGET column) to see "
                "live Accuracy, ROC-AUC, Precision, Recall, and F1 "
                "computed directly from this model.",
                alert_type="info",
                title="Performance metrics unavailable",
            ),
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return None

    with st.spinner("Running the model against the validation sample..."):
        try:
            X = validation_df[feature_columns].astype(float)
            y_true = validation_df["TARGET"].astype(int)
            y_proba = pd.Series(model.predict_proba(X)[:, 1], index=validation_df.index)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to compute predictions for the ROC curve.")
            st.markdown(
                render_alert(
                    f"Could not evaluate the model against the validation "
                    f"sample: {exc}",
                    alert_type="danger",
                    title="Evaluation failed",
                ),
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)
            return None

        y_pred = (y_proba >= RiskThresholds.decision_CUTOFF).astype(int)

        auc = roc_auc_score(y_true, y_proba)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        accuracy = accuracy_score(y_true, y_pred)

    col1, col2, col3, col4, col5 = st.columns(5)
    for col, label, val, icon in zip(
        (col1, col2, col3, col4, col5),
        ("ROC-AUC", "Accuracy", "Precision", "Recall", "F1 Score"),
        (auc, accuracy, precision, recall, f1),
        ("📈", "🎯", "🔎", "🧲", "⚖️"),
    ):
        with col:
            st.markdown(
                render_metric_card(label, format_percentage(val, decimals=2), icon=icon),
                unsafe_allow_html=True,
            )

    fpr, tpr, _ = roc_curve(y_true, y_proba)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Model (AUC = {auc:.3f})",
            line=dict(color=Colors.PRIMARY, width=3),
            fill="tozeroy",
            fillcolor="rgba(47, 111, 237, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random baseline",
            line=dict(color=Colors.TEXT_SECONDARY, width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=Colors.TEXT_PRIMARY),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        height=440,
    )
    st.plotly_chart(fig, use_container_width="stretch")
    st.markdown("</div>", unsafe_allow_html="stretch")

    return y_true, y_proba


def render_feature_importance_preview(feature_importance: pd.DataFrame) -> None:
    """
    Render a compact top-10 global feature importance bar chart.

    Args:
        feature_importance: DataFrame with "feature" and "importance"
            columns, sorted descending (as produced by
            `utils.model_loader`). May be empty if the artifact was
            missing, in which case an informational alert is shown
            instead.
    """
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown(render_section_divider("Top Features"), unsafe_allow_html=True)

    if feature_importance.empty:
        st.markdown(
            render_alert(
                "Feature importance data was not found. See "
                "models/feature_importance.csv.",
                alert_type="info",
            ),
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    top10 = feature_importance.head(10).sort_values("importance")

    fig = go.Figure(
        go.Bar(
            x=top10["importance"],
            y=top10["feature"],
            orientation="h",
            marker=dict(color=Colors.PRIMARY),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=Colors.TEXT_PRIMARY),
        height=420,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width="stretch")
    st.caption("See the Feature Importance page for the full, searchable, interactive ranking.")
    st.markdown("</div>", unsafe_allow_html="stretch")


def render_risk_distribution_chart(y_true: pd.Series | None, y_proba: pd.Series | None) -> None:
    """
    Render an interactive chart of predicted risk-tier distribution
    across the validation sample, using the real `classify_risk` logic
    from `utils/predictor.py` so tiers stay consistent with the
    Prediction pages.

    Args:
        y_true: Ground-truth labels from the validation sample, or None.
        y_proba: Predicted probabilities from the loaded model, or None.
    """
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown(render_section_divider("Interactive Charts"), unsafe_allow_html=True)

    if y_proba is None:
        st.markdown(
            render_alert(
                "Add a labeled validation sample to see the live "
                "predicted risk-tier distribution chart.",
                alert_type="info",
            ),
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    with st.spinner("Classifying applicants into risk tiers..."):
        tiers = y_proba.apply(classify_risk)
        tier_order = [RiskLabels.LOW, RiskLabels.MEDIUM, RiskLabels.HIGH, RiskLabels.VERY_HIGH]
        counts = tiers.value_counts().reindex(tier_order, fill_value=0)

    col_left, col_right = st.columns(2)

    with col_left:
        fig_pie = go.Figure(
            go.Pie(
                labels=counts.index,
                values=counts.values,
                hole=0.55,
                marker=dict(colors=list(Colors.CHART_RISK)),
                textinfo="label+percent",
            )
        )
        fig_pie.update_layout(
            title="Predicted Risk Tier Distribution",
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=Colors.TEXT_PRIMARY),
            showlegend=True,
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            height=380,
        )
        st.plotly_chart(fig_pie, use_container_width="stretch")

    with col_right:
        fig_hist = go.Figure(
            go.Histogram(
                x=y_proba,
                nbinsx=30,
                marker=dict(color=Colors.PRIMARY),
            )
        )
        fig_hist.add_vline(
            x=RiskThresholds.decision_CUTOFF,
            line_dash="dash",
            line_color=Colors.DANGER,
            annotation_text="decision cutoff",
            annotation_font_color=Colors.TEXT_PRIMARY,
        )
        fig_hist.update_layout(
            title="Predicted Default Probability Distribution",
            xaxis_title="Predicted probability of default",
            yaxis_title="Applicants",
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=Colors.TEXT_PRIMARY),
            height=380,
        )
        st.plotly_chart(fig_hist, use_container_width="stretch")

    st.markdown("</div>", unsafe_allow_html=True)


def render_global_shap_section(model: object, validation_df: pd.DataFrame | None, feature_columns: list[str]) -> None:
    """
    Render an on-demand global SHAP summary plot, computed from
    `utils/explainability.py` against the validation sample. Gated
    behind a button since SHAP value computation over a full sample can
    be expensive.

    Args:
        model: The loaded, trained model.
        validation_df: The optional validation sample, or None if
            unavailable.
        feature_columns: The model's expected feature columns, in
            training order.
    """
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown(render_section_divider("Global SHAP Impact (Optional)"), unsafe_allow_html=True)

    if validation_df is None:
        st.markdown(
            render_alert(
                "Add a labeled validation sample to enable an on-demand "
                "global SHAP summary plot here.",
                alert_type="info",
            ),
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
        return

    st.caption(
        "Computing SHAP values over the full sample can take a moment, "
        "so this is generated on demand rather than on every page load."
    )

    if st.button("🧬 Generate Global SHAP Summary", key="dashboard_shap_button"):
        sample_df = validation_df[feature_columns].astype(float).head(500)
        with st.spinner("Building SHAP explainer and computing global impact..."):
            try:
                explainer = get_explainer(model)
                fig = generate_summary_figure(explainer, sample_df)
                st.session_state["dashboard_shap_fig"] = fig
            except ExplainabilityError as exc:
                st.markdown(
                    render_alert(str(exc), alert_type="danger", title="SHAP generation failed"),
                    unsafe_allow_html=True,
                )

    if "dashboard_shap_fig" in st.session_state:
        st.pyplot(st.session_state["dashboard_shap_fig"], transparent=True)
        st.caption("Visit the SHAP Explanation page for per-applicant local explanations.")

    st.markdown("</div>", unsafe_allow_html=True)


def render_pipeline_diagram() -> None:
    """
    Render an interactive pipeline architecture diagram showing the
    modeling stages as connected nodes, plus short descriptions below.
    """
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown(render_section_divider("Pipeline Architecture"), unsafe_allow_html=True)

    stages = [
        ("🧹", "Data\nPreprocessing", "Missing value handling, type coercion, and cleaning of raw applicant records."),
        ("🛠️", "Feature\nEngineering", "Domain-derived ratios and aggregates built on top of raw application fields."),
        ("⚖️", "Class Balancing\n(SMOTE)", "Synthetic minority oversampling to address default-class imbalance."),
        ("🔎", "Optuna\nTuning", "Automated hyperparameter search for the LightGBM classifier."),
        ("🌳", "LightGBM\nModel", "Gradient-boosted decision trees trained on the engineered feature set."),
        ("🧬", "SHAP\nExplainability", "Local and global explanations of individual and aggregate model behavior."),
    ]

    n = len(stages)
    box_w, gap = 1.0, 0.35
    total_w = n * box_w + (n - 1) * gap

    fig = go.Figure()

    for i, (icon, title, _desc) in enumerate(stages):
        x0 = i * (box_w + gap)
        x1 = x0 + box_w

        fig.add_shape(
            type="rect",
            x0=x0, x1=x1, y0=0, y1=1,
            line=dict(color=Colors.PRIMARY, width=1.5),
            fillcolor="rgba(47, 111, 237, 0.10)",
            layer="below",
        )
        fig.add_annotation(
            x=(x0 + x1) / 2, y=0.62,
            text=icon, showarrow=False, font=dict(size=26),
        )
        fig.add_annotation(
            x=(x0 + x1) / 2, y=0.28,
            text=title.replace("\n", "<br>"),
            showarrow=False,
            font=dict(size=12, color=Colors.TEXT_PRIMARY),
            align="center",
        )

        if i < n - 1:
            fig.add_annotation(
                x=x1 + gap / 2, y=0.5,
                ax=x1, ay=0.5,
                axref="x", ayref="y",
                xref="x", yref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.2,
                arrowwidth=2,
                arrowcolor=Colors.TEXT_SECONDARY,
            )

    fig.update_xaxes(visible=False, range=[-0.15, total_w + 0.15])
    fig.update_yaxes(visible=False, range=[-0.1, 1.1])
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=260,
        margin=dict(l=10, r=10, t=20, b=10),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width="stretch")

    cols = st.columns(3)
    for i, (icon, title, description) in enumerate(stages):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="metric-card" style="text-align:left; min-height:150px;">
                    <div class="metric-card-icon">{icon}</div>
                    <div style="font-weight:700; color:#F4F7FB; font-size:0.95rem; margin-top:0.3rem;">
                        {title.replace(chr(10), ' ')}
                    </div>
                    <div style="font-size:0.8rem; color:#9AA9C2; margin-top:0.35rem; line-height:1.4;">
                        {description}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)


def render_project_summary(n_features: int, validation_df: pd.DataFrame | None) -> None:
    """
    Render a project summary card with high-level facts about the
    application, sourced from `config.AppConfig` and loaded artifacts.

    Args:
        n_features: Number of features the model expects.
        validation_df: The optional validation sample, or None.
    """
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    st.markdown(render_section_divider("Project Summary"), unsafe_allow_html=True)

    sample_note = (
        f"{len(validation_df):,} labeled applicants in the validation sample"
        if validation_df is not None
        else "no labeled validation sample currently loaded"
    )

    st.markdown(
        f"""
        <div class="metric-card" style="text-align:left;">
            <div style="font-weight:700; color:#F4F7FB; font-size:1.1rem;">
                {AppConfig.APP_NAME} · v{AppConfig.VERSION}
            </div>
            <div style="font-size:0.85rem; color:#9AA9C2; margin-top:0.35rem; line-height:1.5;">
                {AppConfig.APP_TAGLINE}. This platform scores applicant
                default risk using a LightGBM classifier trained on
                engineered credit bureau, employment, and financial
                features ({n_features:,} model inputs), with SHAP-based
                explainability for both individual and portfolio-level
                decisions. Currently evaluated against {sample_note}.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    """Render the full Dashboard page."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-icon">📊</div>
            <h1 class="hero-title">Portfolio Risk Dashboard</h1>
            <p class="hero-subtitle">A real-time overview of dataset health and model performance</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("Loading model and preprocessing artifacts..."):
        try:
            artifacts = load_model_artifacts()
        except ModelArtifactLoadError as exc:
            st.markdown(
                render_alert(str(exc), alert_type="danger", title="Model artifacts unavailable"),
                unsafe_allow_html=True,
            )
            st.stop()
            return

    render_navigation_cards()

    with st.spinner("Checking for a validation sample..."):
        validation_df = load_validation_sample(tuple(artifacts.feature_columns))
        time.sleep(0.15)  # brief, deliberate pause so the loading state is visible

    render_dataset_summary(validation_df, n_features=len(artifacts.feature_columns))
    render_model_information(artifacts.model, n_features=len(artifacts.feature_columns))

    metrics_result = render_roc_and_metrics(artifacts.model, validation_df, artifacts.feature_columns)
    y_true, y_proba = metrics_result if metrics_result is not None else (None, None)

    render_feature_importance_preview(artifacts.feature_importance)
    render_risk_distribution_chart(y_true, y_proba)
    render_global_shap_section(artifacts.model, validation_df, artifacts.feature_columns)
    render_pipeline_diagram()
    render_project_summary(n_features=len(artifacts.feature_columns), validation_df=validation_df)


main()