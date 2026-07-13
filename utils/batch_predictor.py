"""
pages/3_Batch_Prediction.py
=========================================
Home Credit Risk Intelligence
Batch Prediction
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from config import (
    AppConfig,
    STREAMLIT_PAGE_CONFIG,
)

from utils.model_loader import (
    load_model_artifacts,
    ModelArtifactLoadError,
)

from utils.predictor import (
    predict_batch,
    PredictionError,
)

from utils.validator import (
    CSVValidator,
    build_default_credit_schema,
    ValidationFailedError,
)

from utils.helper import (
    inject_custom_css,
    render_hero_banner,
    render_section_divider,
    render_metric_card,
    render_alert,
)

# -------------------------------------------------------------
# Logging
# -------------------------------------------------------------

logger = logging.getLogger(__name__)

# -------------------------------------------------------------
# Streamlit Page
# -------------------------------------------------------------

st.set_page_config(**STREAMLIT_PAGE_CONFIG)

inject_custom_css()

st.markdown(
    render_hero_banner(),
    unsafe_allow_html=True,
)

st.title("📂 Batch Prediction")

st.caption(
    "Upload a CSV containing multiple applicants "
    "for bulk default-risk prediction."
)

st.markdown(
    render_section_divider(),
    unsafe_allow_html=True,
)

# -------------------------------------------------------------
# Load Artifacts
# -------------------------------------------------------------

try:

    artifacts = load_model_artifacts()

except ModelArtifactLoadError as e:

    st.error(str(e))

    st.stop()

# -------------------------------------------------------------
# Session State
# -------------------------------------------------------------

if "batch_df" not in st.session_state:
    st.session_state.batch_df = None

if "prediction_df" not in st.session_state:
    st.session_state.prediction_df = None

# -------------------------------------------------------------
# Upload CSV
# -------------------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Batch CSV",
    type=["csv"],
)

if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        schema = build_default_credit_schema(
            artifacts.feature_columns
        )

        validator = CSVValidator(schema)

        validation = validator.validate(df)

        validation.raise_if_invalid()

        st.session_state.batch_df = df

        st.success(
            f"Loaded {len(df)} applicants successfully."
        )

        st.dataframe(
            df.head(),
            width="stretch",
            hide_index=True,
        )

    except ValidationFailedError as e:

        st.error(str(e))

        st.stop()

    except Exception as e:

        st.exception(e)

        st.stop()
# -------------------------------------------------------------
# Run Batch Prediction
# -------------------------------------------------------------

if st.session_state.batch_df is not None:

    st.markdown(
        render_section_divider("Run Prediction"),
        unsafe_allow_html=True,
    )

    if st.button(
        "🚀 Predict All Applicants",
        type="primary",
        width="stretch",
    ):

        try:

            with st.spinner("Running batch prediction..."):

                prediction_df = predict_batch(
                    st.session_state.batch_df,
                    artifacts,
                )

                st.session_state.prediction_df = prediction_df

            st.success(
                f"Successfully scored "
                f"{len(prediction_df)} applicants."
            )

        except PredictionError as e:

            st.error(str(e))

        except Exception as e:

            logger.exception(e)

            st.exception(e)

# -------------------------------------------------------------
# Prediction Results
# -------------------------------------------------------------

if st.session_state.prediction_df is not None:

    result_df = st.session_state.prediction_df

    st.markdown(
        render_section_divider("Prediction Results"),
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)

    total = len(result_df)

    approved = (
        result_df["decision"]
        .eq("Approve")
        .sum()
    )

    declined = (
        result_df["decision"]
        .eq("Decline")
        .sum()
    )

    avg_probability = (
        result_df["probability"]
        .mean()
    )

    high_risk = (
        result_df["risk_tier"]
        .isin(
            [
                "High Risk",
                "Very High Risk",
            ]
        )
        .sum()
    )

    with col1:

        st.markdown(
            render_metric_card(
                "Applicants",
                f"{total:,}",
                icon="👥",
            ),
            unsafe_allow_html=True,
        )

    with col2:

        st.markdown(
            render_metric_card(
                "Approved",
                f"{approved:,}",
                icon="✅",
            ),
            unsafe_allow_html=True,
        )

    with col3:

        st.markdown(
            render_metric_card(
                "Declined",
                f"{declined:,}",
                icon="❌",
            ),
            unsafe_allow_html=True,
        )

    with col4:

        st.markdown(
            render_metric_card(
                "Average PD",
                f"{avg_probability:.2%}",
                icon="📈",
            ),
            unsafe_allow_html=True,
        )

    st.markdown(
        render_alert(
            (
                f"High / Very High Risk Applicants : "
                f"{high_risk}"
            ),
            alert_type="info",
        ),
        unsafe_allow_html=True,
    )

    st.dataframe(
        result_df,
        width="stretch",
        hide_index=True,
    )
# -------------------------------------------------------------
# Risk Distribution
# -------------------------------------------------------------

if st.session_state.prediction_df is not None:

    st.markdown(
        render_section_divider("Risk Distribution"),
        unsafe_allow_html=True,
    )

    result_df = st.session_state.prediction_df

    risk_summary = (
        result_df["risk_tier"]
        .value_counts()
        .reindex(
            [
                "Low Risk",
                "Medium Risk",
                "High Risk",
                "Very High Risk",
            ],
            fill_value=0,
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Applicants by Risk Tier")

        st.bar_chart(
            risk_summary,
            width="stretch",
        )

    with col2:

        st.subheader("Risk Distribution")

        st.dataframe(
            risk_summary.rename("Applicants"),
            width="stretch",
        )

# -------------------------------------------------------------
# Download Results
# -------------------------------------------------------------

if st.session_state.prediction_df is not None:

    st.markdown(
        render_section_divider("Export Results"),
        unsafe_allow_html=True,
    )

    csv = (
        st.session_state.prediction_df
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        label="📥 Download Predictions",
        data=csv,
        file_name="batch_prediction_results.csv",
        mime="text/csv",
        width="stretch",
    )

# -------------------------------------------------------------
# Reset
# -------------------------------------------------------------

if st.session_state.prediction_df is not None:

    if st.button(
        "🔄 Reset Batch Prediction",
        width="stretch",
    ):

        st.session_state.batch_df = None
        st.session_state.prediction_df = None

        st.rerun()

# -------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------

with st.sidebar:

    st.markdown("## 🏦 Home Credit")

    st.caption(AppConfig.APP_TAGLINE)

    st.markdown("---")

    st.metric(
        "Model",
        "LightGBM",
    )

    st.metric(
        "Applicants",
        len(st.session_state.batch_df)
        if st.session_state.batch_df is not None
        else 0,
    )

    st.metric(
        "Version",
        AppConfig.VERSION,
    )

    st.markdown("---")

    st.info(
        """
### Instructions

1. Upload a CSV file.

2. CSV must contain all required
model features.

3. Click **Predict All Applicants**.

4. Review the results.

5. Download the prediction file.
"""
    )

# -------------------------------------------------------------
# Footer
# -------------------------------------------------------------

st.markdown(
    render_section_divider(),
    unsafe_allow_html=True,
)

st.caption(
    f"{AppConfig.APP_NAME} • Version {AppConfig.VERSION}"
)

st.caption(
    "Batch predictions are generated using the trained "
    "LightGBM Home Credit model. Results are intended "
    "to support underwriting decisions and should be "
    "combined with business rules and manual review."
)

# -------------------------------------------------------------
# END OF FILE
# -------------------------------------------------------------            