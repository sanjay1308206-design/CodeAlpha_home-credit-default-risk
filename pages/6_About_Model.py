"""
pages/5_About_Model.py
========================

About Model page: the methodology and documentation view of the
platform.

Renders:
    - Dataset background (the Home Credit Default Risk problem).
    - An expandable walkthrough of each pipeline stage (preprocessing,
      feature engineering, SMOTE, Optuna tuning, LightGBM, SHAP).
    - A "Model Configuration" table built from the *actual* loaded
      model's hyperparameters (`model.get_params()`), never a
      hand-written/fabricated parameter list, so it always reflects
      whatever model file is actually deployed.
    - A pointer to the Dashboard page for live, data-driven performance
      metrics, rather than duplicating that computation here.
    - Responsible-use and future-improvement notes.
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from config import AppConfig, RiskThresholds
from utils.helper import inject_custom_css, render_alert, render_metric_card, render_section_divider
from utils.model_loader import ModelArtifactLoadError, load_model_artifacts

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title=f"About Model · {AppConfig.APP_NAME}",
    page_icon=AppConfig.APP_ICON,
    layout="wide",
)

inject_custom_css()


def render_dataset_section() -> None:
    """
    Render background information on the Home Credit Default Risk
    problem and dataset.
    """
    st.markdown(render_section_divider("The Dataset"), unsafe_allow_html=True)
    st.markdown(
        """
        This platform is built around the **Home Credit Default Risk**
        problem: predicting whether a loan applicant will fail to repay
        a credit obligation, using application-level financial,
        demographic, and credit-bureau information available at the
        time of the request.

        Home Credit's original public dataset spans applicant
        demographics (age, family status, education), financial profile
        (income, requested credit, annuity), employment history, prior
        credit bureau records, and behavioral signals from previous
        loan applications. The target is binary: whether the applicant
        defaulted (1) or repaid on schedule (0).
        """
    )
    with st.expander("Why this problem is hard"):
        st.markdown(
            """
            - **Class imbalance**: defaults are the minority class in
              almost every real credit portfolio, which biases naive
              models toward always predicting "no default."
            - **Missing data**: applicants frequently omit or lack
              values for bureau history, employment length, or external
              scores, requiring principled imputation rather than
              row-dropping.
            - **Heterogeneous features**: a mix of continuous financial
              amounts, categorical demographic fields, and derived
              ratios all need consistent, leakage-free preprocessing.
            """
        )


def render_pipeline_section() -> None:
    """
    Render an expandable walkthrough of each modeling pipeline stage.
    """
    st.markdown(render_section_divider("Modeling Pipeline"), unsafe_allow_html=True)

    with st.expander("🧹 Data Preprocessing", expanded=True):
        st.markdown(
            """
            Raw applicant records are cleaned and type-coerced before
            any modeling occurs. Numerical fields are imputed with a
            fitted `SimpleImputer` (mean strategy); categorical fields
            with a most-frequent-value imputer. Imputers are fit only
            on the training split and reused unchanged at inference
            time (see `utils/preprocessor.py`), preventing information
            leakage from validation/production data back into the fill
            values.
            """
        )

    with st.expander("🛠️ Feature Engineering"):
        st.markdown(
            """
            Beyond the raw application fields, engineered ratios and
            aggregates (e.g. credit-to-income ratio, annuity-to-income
            ratio, external credit bureau score combinations) give the
            model signal that isn't linearly present in any single raw
            column. Engineered features are computed identically for
            every applicant scored through the Predict page, since they
            are derived deterministically from the same raw inputs the
            model was trained on.
            """
        )

    with st.expander("⚖️ Class Balancing with SMOTE"):
        st.markdown(
            """
            Because defaults are a minority class, the training set is
            rebalanced using SMOTE (Synthetic Minority Oversampling
            Technique), which generates synthetic minority-class
            examples by interpolating between real nearest-neighbor
            defaulters rather than simply duplicating existing rows.
            This is applied only to the training split, never to
            validation/test data, to keep evaluation metrics honest.
            """
        )

    with st.expander("🔎 Hyperparameter Tuning with Optuna"):
        st.markdown(
            """
            LightGBM's hyperparameters (learning rate, number of
            leaves, tree depth, regularization strength, subsampling
            ratios) are tuned with Optuna's Bayesian search, optimizing
            a cross-validated ROC-AUC objective rather than relying on
            manual trial and error or a full grid search.
            """
        )

    with st.expander("🌳 LightGBM Classifier"):
        st.markdown(
            """
            The final estimator is a LightGBM gradient-boosted decision
            tree ensemble, chosen for its strong tabular performance,
            native handling of categorical splits, and fast training on
            wide feature sets relative to comparable boosting libraries.
            """
        )

    with st.expander("🧬 SHAP Explainability"):
        st.markdown(
            """
            Every prediction can be explained with SHAP (SHapley
            Additive exPlanations) values computed via a
            `TreeExplainer`, which exploits LightGBM's tree structure
            for exact, efficient attribution instead of a slower
            model-agnostic approximation. Local explanations attribute
            an individual prediction to specific feature values; global
            explanations (the summary/beeswarm plot) aggregate this
            across many applicants to show overall feature impact and
            direction.
            """
        )


def render_model_configuration(model: object) -> None:
    """
    Render a table of the actual loaded model's hyperparameters.

    Args:
        model: The loaded, trained model object.
    """
    st.markdown(render_section_divider("Model Configuration"), unsafe_allow_html=True)

    get_params = getattr(model, "get_params", None)
    if get_params is None:
        st.markdown(
            render_alert(
                "The loaded model does not expose a 'get_params' method, "
                "so its configuration cannot be displayed here.",
                alert_type="info",
            ),
            unsafe_allow_html=True,
        )
        return

    try:
        params = get_params()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to read model hyperparameters.")
        st.markdown(
            render_alert(f"Could not read model hyperparameters: {exc}", alert_type="warning"),
            unsafe_allow_html=True,
        )
        return

    params_df = pd.DataFrame(
        sorted(params.items()), columns=["Hyperparameter", "Value"]
    )
    params_df["Value"] = params_df["Value"].astype(str)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(
            render_metric_card("Model Class", type(model).__name__, icon="🧠"),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_metric_card(
                "decision Cutoff", f"{RiskThresholds.decision_CUTOFF:.0%}", icon="🎯"
            ),
            unsafe_allow_html=True,
        )
    with col2:
        st.dataframe(params_df, width="stretch", hide_index=True, height=280)

    st.caption(
        "This table reflects the hyperparameters of the model file actually "
        "loaded from models/lightgbm_model.pkl, not a static description."
    )


def render_performance_pointer() -> None:
    """
    Point to the Dashboard page for live performance metrics, rather
    than recomputing/duplicating that logic here.
    """
    st.markdown(render_section_divider("Model Performance"), unsafe_allow_html=True)
    st.markdown(
        render_alert(
            "Live ROC-AUC, accuracy, precision, recall, and the ROC "
            "curve - computed directly from the loaded model against "
            "the validation sample - are available on the Dashboard "
            "page.",
            alert_type="info",
            title="See the Dashboard for live metrics",
        ),
        unsafe_allow_html=True,
    )


def render_responsible_use_section() -> None:
    """
    Render responsible-use notes and known limitations.
    """
    st.markdown(render_section_divider("Responsible Use & Limitations"), unsafe_allow_html=True)
    st.markdown(
        render_alert(
            "Predictions reflect statistical patterns in historical "
            "data and can encode historical biases present in that "
            "data. This tool is intended to assist, not replace, human "
            "underwriting judgment, and outputs should be reviewed by a "
            "qualified credit officer before any adverse action.",
            alert_type="warning",
            title="Fair lending & model risk",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        **Known limitations:**
        - Performance figures shown elsewhere in this app reflect
          whatever validation sample is currently configured; they are
          not a substitute for ongoing production monitoring and
          periodic re-validation against fresh data.
        - The model is not retrained automatically; hyperparameters and
          weights shown here are a snapshot of the currently deployed
          `.pkl` file.
        - SHAP explanations describe correlational feature attribution
          under the model, not proven causal drivers of default.
        """
    )


def main() -> None:
    """Render the full About Model page."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-icon">ℹ️</div>
            <h1 class="hero-title">About This Model</h1>
            <p class="hero-subtitle">Dataset, methodology, and pipeline behind the predictions</p>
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

    render_dataset_section()
    render_pipeline_section()
    render_model_configuration(artifacts.model)
    render_performance_pointer()
    render_responsible_use_section()


main()