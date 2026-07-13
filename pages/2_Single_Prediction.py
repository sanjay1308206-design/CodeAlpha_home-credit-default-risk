"""
pages/2_Single_Prediction.py
====================================
Home Credit Risk Intelligence
Single Applicant Prediction
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import (
    AppConfig,
    STREAMLIT_PAGE_CONFIG,
)

from utils.helper import (
    inject_custom_css,
    render_hero_banner,
    render_metric_card,
    render_risk_badge,
    render_status_badge,
    render_alert,
    render_section_divider,
    format_percentage,
)

from utils.model_loader import (
    load_model_artifacts,
    ModelArtifactLoadError,
)

from utils.predictor import (
    predict_single,
    PredictionError,
)

from utils.preprocessor import (
    preprocess_input,
    PreprocessingError,
)

from utils.explainability import (
    get_explainer,
    get_local_contributions,
    generate_waterfall_figure,
    generate_force_plot_html,
    ExplainabilityError,
)

# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------

st.set_page_config(**STREAMLIT_PAGE_CONFIG)

inject_custom_css()

# ---------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------

st.markdown(render_hero_banner(), unsafe_allow_html=True)

st.title("🏦 Single Applicant Prediction")

st.caption(
    "Upload a single applicant CSV (exactly one row) and generate "
    "default probability, underwriting decision, and SHAP explanation."
)

st.markdown(render_section_divider(), unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Load Model Artifacts
# ---------------------------------------------------------------------

try:
    artifacts = load_model_artifacts()

except ModelArtifactLoadError as e:
    st.error(str(e))
    st.stop()

# ---------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "raw_df" not in st.session_state:
    st.session_state.raw_df = None

if "processed_df" not in st.session_state:
    st.session_state.processed_df = None

if "contributions" not in st.session_state:
    st.session_state.contributions = None

if "waterfall_fig" not in st.session_state:
    st.session_state.waterfall_fig = None

if "force_html" not in st.session_state:
    st.session_state.force_html = None

# ---------------------------------------------------------------------
# Upload Section
# ---------------------------------------------------------------------

st.subheader("📂 Upload Applicant")

uploaded_file = st.file_uploader(
    "Upload a CSV containing exactly ONE applicant",
    type=["csv"],
)

if uploaded_file is not None:

    try:

        raw_df = pd.read_csv(uploaded_file)

        if len(raw_df) != 1:
            st.error(
                "Single Prediction accepts exactly ONE applicant."
            )
            st.stop()

        st.session_state.raw_df = raw_df

        st.success("Applicant loaded successfully.")

        st.dataframe(
            raw_df,
            use_container_width="stretch",
            hide_index=True,
        )

    except Exception as e:

        st.error(str(e))
        st.stop()

st.markdown(render_section_divider(), unsafe_allow_html=True)
# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------

if st.session_state.raw_df is not None:

    if st.button(
        "🚀 Predict Default Risk",
        use_container_width="stretch",
        type="primary",
    ):

        with st.spinner("Running prediction..."):

            try:

                # ------------------------------------------------------
                # Preprocess
                # ------------------------------------------------------

                processed_df = preprocess_input(
                    st.session_state.raw_df,
                    artifacts,
                )

                st.session_state.processed_df = processed_df

                # ------------------------------------------------------
                # Prediction
                # ------------------------------------------------------

                prediction = predict_single(
                    st.session_state.raw_df,
                    artifacts,
                )

                st.session_state.prediction = prediction

                # ------------------------------------------------------
                # SHAP Explainer
                # ------------------------------------------------------

                explainer = get_explainer(
                    artifacts.model,
                )

                contributions = get_local_contributions(
                    explainer,
                    processed_df,
                    top_n=10,
                )

                st.session_state.contributions = contributions

                waterfall_fig = generate_waterfall_figure(
                    explainer,
                    processed_df,
                    max_display=10,
                )

                st.session_state.waterfall_fig = waterfall_fig

                force_html = generate_force_plot_html(
                    explainer,
                    processed_df,
                )

                st.session_state.force_html = force_html

                st.success("Prediction completed successfully.")

            except (
                PredictionError,
                PreprocessingError,
                ExplainabilityError,
            ) as e:

                st.error(str(e))

            except Exception as e:

                logger.exception(e)

                st.exception(e)

# ---------------------------------------------------------------------
# Prediction Result
# ---------------------------------------------------------------------

if st.session_state.prediction is not None:

    result = st.session_state.prediction

    st.markdown(
        render_section_divider("Prediction Results"),
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            render_metric_card(
                "Default Probability",
                format_percentage(result.probability),
                icon="📈",
            ),
            unsafe_allow_html=True,
        )

    with col2:

        st.markdown(
            render_risk_badge(
                result.risk_tier,
            ),
            unsafe_allow_html=True,
        )

    with col3:

        st.markdown(
            render_status_badge(
                result.decision,
                positive=result.decision.lower() == "approve",
            ),
            unsafe_allow_html=True,
        )

    st.markdown(render_section_divider(), unsafe_allow_html=True)

    st.markdown(
        render_alert(
            result.recommendation,
            alert_type="info",
            title="recommendation",
        ),
        unsafe_allow_html=True,
    )
# ---------------------------------------------------------------------
# SHAP Explainability
# ---------------------------------------------------------------------

if st.session_state.contributions is not None:

    st.markdown(
        render_section_divider("Model Explainability"),
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "📋 Top Features",
            "📊 Waterfall",
            "⚡ Force Plot",
        ]
    )

    # -------------------------------------------------------------
    # Top Feature Contributions
    # -------------------------------------------------------------

    with tab1:

        st.subheader("Top Feature Contributions")

        contributions = st.session_state.contributions.copy()

        contributions["SHAP Value"] = (
            contributions["shap_value"]
            .round(5)
        )

        contributions["Feature Value"] = contributions["value"]

        contributions["Impact"] = contributions["direction"]

        st.dataframe(
            contributions[
                [
                    "feature",
                    "Feature Value",
                    "SHAP Value",
                    "Impact",
                ]
            ],
            hide_index=True,
            use_container_width="stretch",
        )

    # -------------------------------------------------------------
    # Waterfall Plot
    # -------------------------------------------------------------

    with tab2:

        st.subheader("SHAP Waterfall Plot")

        st.pyplot(
            st.session_state.waterfall_fig,
            use_container_width="stretch",
            clear_figure=False,
        )

    # -------------------------------------------------------------
    # Force Plot
    # -------------------------------------------------------------

    with tab3:

        st.subheader("Interactive Force Plot")

        components.html(
            st.session_state.force_html,
            height=300,
            scrolling=True,
        )

# ---------------------------------------------------------------------
# Processed Feature Preview
# ---------------------------------------------------------------------

if st.session_state.processed_df is not None:

    with st.expander(
        "🔍 View Processed Features",
        expanded=False,
    ):

        st.dataframe(
            st.session_state.processed_df,
            use_container_width="stretch",
            hide_index=True,
        )

# ---------------------------------------------------------------------
# Raw Applicant Preview
# ---------------------------------------------------------------------

if st.session_state.raw_df is not None:

    with st.expander(
        "📄 Original Applicant Data",
        expanded=False,
    ):

        st.dataframe(
            st.session_state.raw_df,
            use_container_width="stretch",
            hide_index=True,
        )    

# ---------------------------------------------------------------------
# Download Prediction Result
# ---------------------------------------------------------------------

if st.session_state.prediction is not None:

    st.markdown(
        render_section_divider("Export Prediction"),
        unsafe_allow_html=True,
    )

    result = st.session_state.prediction

    export_df = pd.DataFrame(
        {
            "Probability": [result.probability],
            "Risk Tier": [result.risk_tier],
            "decision": [result.decision],
            "recommendation": [result.recommendation],
            "decision Cutoff": [result.decision_cutoff],
        }
    )

    csv = export_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction Result",
        data=csv,
        file_name="single_prediction_result.csv",
        mime="text/csv",
        use_container_width="stretch",
    )

# ---------------------------------------------------------------------
# Reset Prediction
# ---------------------------------------------------------------------

if st.session_state.prediction is not None:

    if st.button(
        "🔄 Reset Prediction",
        use_container_width="stretch",
    ):

        st.session_state.prediction = None
        st.session_state.raw_df = None
        st.session_state.processed_df = None
        st.session_state.contributions = None
        st.session_state.waterfall_fig = None
        st.session_state.force_html = None

        st.rerun()

# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------

st.markdown(render_section_divider(), unsafe_allow_html=True)

st.caption(
    f"{AppConfig.APP_NAME} • Version {AppConfig.VERSION}"
)

st.caption(
    "This prediction is intended to support credit-risk assessment. "
    "Final lending decisions should always include business rules, "
    "policy checks, and manual underwriting where appropriate."
)

# ---------------------------------------------------------------------
# End of File
# ---------------------------------------------------------------------
#         
# ================================================================
# OPTIONAL SIDEBAR
# ================================================================

with st.sidebar:

    #st.image("assets/logo.png", use_container_width="stretch")
    from pathlib import Path

# ================================================================
# OPTIONAL SIDEBAR
# ================================================================

from PIL import Image

with st.sidebar:

    try:
        logo = Image.open(AppConfig.LOGO_PATH)
        st.image(logo, width="stretch")
    except Exception:
        pass

    st.markdown("## 🏦 Home Credit")
    st.caption(AppConfig.APP_TAGLINE)

    st.markdown("---")

    st.markdown("## 🏦 Home Credit")

    st.caption(AppConfig.APP_TAGLINE)

    st.markdown("---")

    st.metric(
        "Model",
        "LightGBM",
    )

    st.metric(
        "Features",
        len(artifacts.feature_columns),
    )

    st.metric(
        "Version",
        AppConfig.VERSION,
    )

    st.markdown("---")

    st.info(
        """
        **Instructions**

        • Upload a CSV file

        • CSV must contain exactly one applicant

        • Columns must match the training dataset

        • Click **Predict Default Risk**

        • Review SHAP explanation
        """
    )


# ================================================================
# FEATURE VALIDATION
# ================================================================

if st.session_state.raw_df is not None:

    missing_columns = (
        set(artifacts.feature_columns)
        - set(st.session_state.raw_df.columns)
    )

    extra_columns = (
        set(st.session_state.raw_df.columns)
        - set(artifacts.feature_columns)
    )

    if missing_columns:

        st.warning(
            f"""
Missing **{len(missing_columns)}**
expected feature(s).

During preprocessing they will be
filled with NaN and imputed.
"""
        )

    if extra_columns:

        st.info(
            f"""
Ignoring **{len(extra_columns)}**
additional column(s).

These columns were not used during
model training.
"""
        )


# ================================================================
# MODEL INFORMATION
# ================================================================

with st.expander(
    "ℹ Model Information",
    expanded=False,
):

    st.write(
        f"""
**Algorithm**

LightGBM Classifier

---

**Total Features**

{len(artifacts.feature_columns)}

---

**Prediction Type**

Binary Classification

---

**Output**

Probability of Default

---

**Risk Levels**

• Low Risk

• Medium Risk

• High Risk

• Very High Risk

---

**decision Threshold**

{result.decision_cutoff if st.session_state.prediction else 0.50}
"""
    )


# ================================================================
# FEATURE IMPORTANCE
# ================================================================

if not artifacts.feature_importance.empty:

    with st.expander(
        "🌟 Global Feature Importance",
        expanded=False,
    ):

        st.dataframe(
            artifacts.feature_importance.head(20),
            hide_index=True,
            use_container_width="stretch",
        )


# ================================================================
# DEBUG INFORMATION
# ================================================================

if st.checkbox(
    "Developer Mode",
    value=False,
):

    st.subheader("Artifacts")

    st.write(artifacts)

    st.subheader("Prediction")

    st.write(st.session_state.prediction)

    st.subheader("Processed Data")

    st.write(st.session_state.processed_df)

    st.subheader("Feature Columns")

    st.write(artifacts.feature_columns)


# ================================================================
# SUCCESS MESSAGE
# ================================================================

if st.session_state.prediction is not None:

    st.success(
        "Prediction pipeline executed successfully."
    )


# ================================================================
# END
# ================================================================