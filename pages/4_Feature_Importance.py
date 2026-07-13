"""
pages/4_Feature_Importance.py
===============================

Feature Importance page: an interactive, searchable, filterable view of
the model's global feature importance ranking.

Renders:
    - A search box to filter features by name substring.
    - A multi-select filter by feature group (using the same grouping
      logic as the Predict/SHAP pages, via `config.FEATURE_GROUPS`, plus
      an "Other" bucket for anything unmatched).
    - A "Top N" slider controlling how many features the chart displays.
    - An interactive horizontal Plotly bar chart of the filtered result.
    - A sortable, searchable data table beneath the chart, with a CSV
      export of the currently filtered view.

All data comes from the precomputed `feature_importance.csv` artifact
loaded via `utils.model_loader`; if that artifact is missing or empty,
this page shows an honest empty state rather than fabricated bars.
"""

from __future__ import annotations

import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import AppConfig, Colors, FEATURE_GROUPS
from utils.helper import inject_custom_css, render_alert, render_section_divider
from utils.model_loader import ModelArtifactLoadError, load_model_artifacts

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title=f"Feature Importance · {AppConfig.APP_NAME}",
    page_icon=AppConfig.APP_ICON,
    layout="wide",
)

inject_custom_css()


def _assign_group(feature_name: str) -> str:
    """
    Assign a feature name to its display group, using
    `config.FEATURE_GROUPS` as the source of known groupings.

    Args:
        feature_name: The raw feature column name.

    Returns:
        The matching group name from `FEATURE_GROUPS`, or "Other" if the
        feature does not belong to any known group.
    """
    for group_name, group_cols in FEATURE_GROUPS.items():
        if feature_name in group_cols:
            return group_name
    return "Other"


def render_filters(feature_importance: pd.DataFrame) -> pd.DataFrame:
    """
    Render the search box, group filter, and Top-N slider, and return
    the resulting filtered/sorted subset.

    Args:
        feature_importance: Full feature importance DataFrame with
            "feature" and "importance" columns, sorted descending.

    Returns:
        The filtered DataFrame, still sorted by importance descending,
        limited to the selected Top-N count.
    """
    working_df = feature_importance.copy()
    working_df["group"] = working_df["feature"].apply(_assign_group)

    st.markdown(render_section_divider("Search & Filter"), unsafe_allow_html=True)
    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        search_term = st.text_input(
            "🔎 Search feature name", placeholder="e.g. EXT_SOURCE, AMT_CREDIT, DAYS_BIRTH"
        )

    with col2:
        available_groups = sorted(working_df["group"].unique())
        selected_groups = st.multiselect(
            "Filter by feature group", options=available_groups, default=available_groups
        )

    with col3:
        max_available = len(working_df)
        top_n = st.slider(
            "Top N features",
            min_value=1,
            max_value=max_available,
            value=min(15, max_available),
        )

    filtered = working_df[working_df["group"].isin(selected_groups)]
    if search_term:
        filtered = filtered[filtered["feature"].str.contains(search_term, case=False, na=False)]

    return filtered.sort_values("importance", ascending=False).head(top_n)


def render_importance_chart(filtered_df: pd.DataFrame) -> None:
    """
    Render an interactive horizontal Plotly bar chart of the filtered
    feature importance subset.

    Args:
        filtered_df: The filtered/sorted feature importance subset from
            `render_filters`.
    """
    st.markdown(render_section_divider("Importance Ranking"), unsafe_allow_html=True)

    if filtered_df.empty:
        st.markdown(
            render_alert(
                "No features match the current search/filter selection. "
                "Try broadening your search term or selecting more groups.",
                alert_type="info",
            ),
            unsafe_allow_html=True,
        )
        return

    chart_df = filtered_df.sort_values("importance")

    fig = go.Figure(
        go.Bar(
            x=chart_df["importance"],
            y=chart_df["feature"],
            orientation="h",
            marker=dict(
                color=chart_df["importance"],
                colorscale=[[0, Colors.PRIMARY_LIGHT], [1, Colors.PRIMARY_DARK]],
            ),
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=Colors.TEXT_PRIMARY),
        height=max(400, 24 * len(chart_df)),
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Importance",
    )
    st.plotly_chart(fig, width="stretch")


def render_data_table(filtered_df: pd.DataFrame, full_df: pd.DataFrame) -> None:
    """
    Render the filtered results as a data table, plus a CSV download of
    the currently filtered view.

    Args:
        filtered_df: The filtered/sorted feature importance subset.
        full_df: The complete, unfiltered feature importance DataFrame
            (used only to compute the total count for the caption).
    """
    st.markdown(render_section_divider("Detailed Table"), unsafe_allow_html=True)

    if filtered_df.empty:
        return

    display_df = filtered_df[["feature", "importance", "group"]].rename(
        columns={"feature": "Feature", "importance": "Importance", "group": "Group"}
    )
    st.dataframe(display_df, width="stretch", hide_index=True)
    st.caption(f"Showing {len(filtered_df):,} of {len(full_df):,} total features.")

    st.download_button(
        "⬇️ Download filtered results as CSV",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="feature_importance_filtered.csv",
        mime="text/csv",
    )


def main() -> None:
    """Render the full Feature Importance page."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-icon">🔍</div>
            <h1 class="hero-title">Global Feature Importance</h1>
            <p class="hero-subtitle">Explore what drives the model's decisions across the portfolio</p>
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

    feature_importance = artifacts.feature_importance
    if feature_importance.empty:
        st.markdown(
            render_alert(
                "No feature importance data was found. Ensure "
                "models/feature_importance.csv exists and contains "
                "'feature' and 'importance' columns.",
                alert_type="info",
                title="Feature importance unavailable",
            ),
            unsafe_allow_html=True,
        )
        return

    filtered_df = render_filters(feature_importance)
    render_importance_chart(filtered_df)
    render_data_table(filtered_df, feature_importance)


main()