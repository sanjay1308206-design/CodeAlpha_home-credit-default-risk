"""
pages/3_Batch_Prediction.py
============================
Production Batch Prediction page.

Workflow:
    Upload CSV -> Preview -> Validate -> Predict -> Statistics -> Download

All prediction logic lives in batch_predictor.py (predict_batch). This page
is presentation-only: it never scores applicants itself.
"""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils.model_loader import (
    load_model_artifacts,
    ModelArtifactLoadError,
)
from utils.predictor import predict_batch

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="Batch Prediction",
    page_icon="📊",
    layout="wide",
)
# --------------------------------------------------------------------------
# Load Model Artifacts
# --------------------------------------------------------------------------

try:
    artifacts = load_model_artifacts()

except ModelArtifactLoadError as e:
    st.error(f"Failed to load model artifacts: {e}")
    st.stop()

PRIMARY_COLOR = "#2563EB"
APPROVED_COLOR = "#16A34A"
DECLINED_COLOR = "#DC2626"
risk_tier_COLORS = {
    "Low": "#16A34A",
    "Medium": "#EAB308",
    "High": "#F97316",
    "Very High": "#DC2626",
}
HIGH_risk_tierS = {"High", "Very High"}

REQUIRED_COLUMNS_DISPLAY = [
    "Age", "Annual_Income", "Credit_Score", "Loan_Amount", "Loan_Term_Months",
    "Employment_Years", "Existing_Debt", "Employment_Type", "Home_Ownership",
    "Loan_Purpose",
]

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

if "bp_raw_df" not in st.session_state:
    st.session_state.bp_raw_df = None
if "bp_result_df" not in st.session_state:
    st.session_state.bp_result_df = None
if "bp_stage" not in st.session_state:
    st.session_state.bp_stage = "upload"  # upload -> validated -> predicted
if "bp_filename" not in st.session_state:
    st.session_state.bp_filename = None


def reset_pipeline() -> None:
    st.session_state.bp_raw_df = None
    st.session_state.bp_result_df = None
    st.session_state.bp_stage = "upload"
    st.session_state.bp_filename = None


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

st.title("📊 Batch Prediction")
st.caption("Upload a CSV of applicants to validate, score, and export risk decisions in bulk.")

steps = ["1. Upload", "2. Preview", "3. Validate", "4. Predict", "5. Statistics", "6. Download"]
stage_index = {
    "upload": 0,
    "uploaded": 1,
    "validated": 3,
    "predicted": 5,
}.get(st.session_state.bp_stage, 0)
st.progress((stage_index + 1) / len(steps), text=steps[min(stage_index, len(steps) - 1)])

st.divider()

# --------------------------------------------------------------------------
# Step 1: Upload
# --------------------------------------------------------------------------

st.subheader("1️⃣ Upload CSV")

with st.expander("Expected columns", expanded=False):
    st.write(
        "Your CSV should include the following columns "
        "(`Applicant_ID` is optional but recommended):"
    )
    st.code(", ".join(["Applicant_ID"] + REQUIRED_COLUMNS_DISPLAY), language="text")

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"], key="bp_uploader")

col_upload_a, col_upload_b = st.columns([1, 5])
with col_upload_a:
    if st.button("🔄 Reset", use_container_width="stretch"):
        reset_pipeline()
        st.rerun()

if uploaded_file is not None and (
    st.session_state.bp_filename != uploaded_file.name or st.session_state.bp_raw_df is None
):
    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read this file as CSV: {exc}")
        st.stop()

    if raw_df.empty:
        st.error("The uploaded CSV has no rows.")
        st.stop()

    st.session_state.bp_raw_df = raw_df
    st.session_state.bp_filename = uploaded_file.name
    st.session_state.bp_result_df = None
    st.session_state.bp_stage = "uploaded"

df = st.session_state.bp_raw_df

if df is None:
    st.info("Upload a CSV file to begin.")
    st.stop()

st.success(f"Loaded **{st.session_state.bp_filename}** — {len(df):,} row(s), {len(df.columns)} column(s).")

st.divider()

# --------------------------------------------------------------------------
# Step 2: Preview
# --------------------------------------------------------------------------

st.subheader("2️⃣ Preview Dataframe")

preview_tab, schema_tab = st.tabs(["Data preview", "Column info"])
with preview_tab:
    st.dataframe(df.head(50), use_container_width="stretch", height=320)
    st.caption(f"Showing first {min(50, len(df))} of {len(df):,} rows.")

with schema_tab:
    schema_info = pd.DataFrame(
        {
            "Column": df.columns,
            "Dtype": [str(t) for t in df.dtypes],
            "Missing": df.isna().sum().values,
            "Missing %": (df.isna().mean() * 100).round(1).values,
        }
    )
    st.dataframe(schema_info, use_container_width="stretch", hide_index=True)

st.divider()

# --------------------------------------------------------------------------
# Step 3: Validate
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Step 3: Validate
# --------------------------------------------------------------------------

st.subheader("3️⃣ Validate")

validate_col_a, validate_col_b = st.columns([1, 5])

with validate_col_a:
    run_validation = st.button(
        "✅ Run validation",
        type="secondary",
        width="stretch",
    )

if run_validation:

    missing = [
        col
        for col in artifacts.feature_columns
        if col not in df.columns
    ]

    if missing:

        st.session_state.bp_stage = "uploaded"

        st.error(
            f"""
Missing {len(missing)} required feature(s).

First missing columns:

{missing[:10]}
"""
        )

    else:

        st.session_state.bp_stage = "validated"

        st.success(
            "Validation passed. Dataset is ready for prediction."
        )

if st.session_state.bp_stage in ("validated", "predicted"):

    st.info(
        "✔️ Dataset previously passed validation."
    )

st.divider()
# --------------------------------------------------------------------------
# Step 4: Prediction
# --------------------------------------------------------------------------

st.subheader("4️⃣ Prediction")

predict_col_a, predict_col_b = st.columns([1, 5])
with predict_col_a:
    predict_disabled = st.session_state.bp_stage not in ("validated", "predicted")
    run_predict = st.button(
        "🚀 Run batch prediction",
        type="primary",
        use_container_width="stretch",
        disabled=predict_disabled,
    )

if predict_disabled:
    st.caption("Run validation successfully before predicting.")

if run_predict:
    with st.spinner("Scoring applicants — validating, engineering features, running model…"):
        try:
             result_df = predict_batch(df, artifacts)

        except Exception as exc:
              st.exception(exc)

        else:
            st.session_state.bp_result_df = result_df
            st.session_state.bp_stage = "predicted"

            st.success(
                f"Prediction complete for {len(result_df):,} applicant(s)."
            )

result_df = st.session_state.bp_result_df

if result_df is not None:
    with st.expander("View predictions table", expanded=True):
        display_cols = [c for c in result_df.columns]
        st.dataframe(
            result_df[display_cols].head(200),
            use_container_width="stretch",
            height=360,
            column_config={
                "probability": st.column_config.ProgressColumn(
                    "probability", min_value=0.0, max_value=1.0, format="%.2f"
                ),
            },
        )
        st.caption(f"Showing first {min(200, len(result_df))} of {len(result_df):,} rows.")

st.divider()

# --------------------------------------------------------------------------
# Step 5: Statistics
# --------------------------------------------------------------------------

st.subheader("5️⃣ Statistics")

if result_df is None:
    st.info("Run prediction to see statistics.")
else:
    total_applicants = len(result_df)
    approved = int((result_df["decision"] == "Approved").sum())
    declined = int((result_df["decision"] == "Declined").sum())
    avg_risk = float(result_df["probability"].mean())
    high_risk_pct = float(result_df["risk_tier"].isin(HIGH_risk_tierS).mean() * 100)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Applicants", f"{total_applicants:,}")
    m2.metric("Approved", f"{approved:,}", f"{approved / total_applicants:.1%}")
    m3.metric("Declined", f"{declined:,}", f"{declined / total_applicants:.1%}", delta_color="inverse")
    m4.metric("Average Risk", f"{avg_risk:.1%}")
    m5.metric("High Risk %", f"{high_risk_pct:.1f}%")

    st.markdown("#### Interactive charts")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        decision_counts = result_df["decision"].value_counts().reindex(["Approved", "Declined"]).fillna(0)
        fig_decision = go.Figure(
            data=[
                go.Pie(
                    labels=decision_counts.index,
                    values=decision_counts.values,
                    marker=dict(colors=[APPROVED_COLOR, DECLINED_COLOR]),
                    hole=0.55,
                    textinfo="label+percent",
                )
            ]
        )
        fig_decision.update_layout(
            title="Approved vs Declined",
            showlegend=True,
            margin=dict(t=50, b=10, l=10, r=10),
            height=340,
        )
        st.plotly_chart(fig_decision, use_container_width="stretch")

    with chart_col2:
        risk_counts = (
            result_df["risk_tier"]
            .value_counts()
            .reindex(["Low", "Medium", "High", "Very High"])
            .fillna(0)
            .astype(int)
        )
        fig_risk = go.Figure(
            data=[
                go.Bar(
                    x=risk_counts.index,
                    y=risk_counts.values,
                    marker_color=[risk_tier_COLORS[t] for t in risk_counts.index],
                    text=risk_counts.values,
                    textposition="outside",
                )
            ]
        )
        fig_risk.update_layout(
            title="Applicants by Risk Tier",
            xaxis_title="Risk Tier",
            yaxis_title="Applicants",
            margin=dict(t=50, b=10, l=10, r=10),
            height=340,
        )
        st.plotly_chart(fig_risk, use_container_width="stretch")

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        fig_hist = px.histogram(
            result_df,
            x="probability",
            nbins=30,
            color_discrete_sequence=[PRIMARY_COLOR],
        )
        fig_hist.update_layout(
            title="Default Probability Distribution",
            xaxis_title="Default Probability",
            yaxis_title="Applicants",
            xaxis_tickformat=".0%",
            margin=dict(t=50, b=10, l=10, r=10),
            height=340,
        )
        st.plotly_chart(fig_hist, use_container_width="stretch")

    with chart_col4:
        cross = (
            result_df.groupby(["risk_tier", "decision"])
            .size()
            .reset_index(name="Count")
        )
        fig_cross = px.bar(
            cross,
            x="risk_tier",
            y="Count",
            color="decision",
            barmode="group",
            category_orders={"risk_tier": ["Low", "Medium", "High", "Very High"]},
            color_discrete_map={"Approved": APPROVED_COLOR, "Declined": DECLINED_COLOR},
        )
        fig_cross.update_layout(
            title="decision Breakdown by Risk Tier",
            xaxis_title="Risk Tier",
            yaxis_title="Applicants",
            margin=dict(t=50, b=10, l=10, r=10),
            height=340,
        )
        st.plotly_chart(fig_cross, use_container_width="stretch")

st.divider()

# --------------------------------------------------------------------------
# Step 6: Download
# --------------------------------------------------------------------------

st.subheader("6️⃣ Download")

if result_df is None:
    st.info("Run prediction to enable download.")
else:
    csv_buffer = io.StringIO()
    result_df.to_csv(csv_buffer, index=False)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    st.download_button(
        label="⬇️ Download predictions.csv",
        data=csv_buffer.getvalue(),
        file_name=f"predictions_{timestamp}.csv",
        mime="text/csv",
        type="primary",
        use_container_width="content",
    )