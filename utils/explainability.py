"""
utils/explainability.py
========================

Responsible exclusively for generating SHAP-based explanations of the
model's predictions:
    - A cached SHAP TreeExplainer for the LightGBM model.
    - Local explanations (why did THIS applicant get THIS score) as a
      plain feature-contribution table, a waterfall plot, and a force
      plot.
    - Global explanations (what drives the model overall) as a summary
      plot.

This module never loads artifacts from disk (`utils/model_loader.py`)
and never runs the prediction itself (`utils/predictor.py`); it takes an
already-loaded model and already-preprocessed, model-ready DataFrame(s)
and produces explanation objects/figures. All matplotlib figures are
styled to match the dark, glassmorphic dashboard theme (transparent
background, light text/gridlines) so they can be dropped straight into
a themed card via `st.pyplot(fig, transparent=True)` without looking
like a default light-mode plot pasted onto a dark page.

Usage:
    from utils.model_loader import load_model_artifacts
    from utils.preprocessor import preprocess_input
    from utils.explainability import (
        get_explainer,
        get_local_contributions,
        generate_waterfall_figure,
        generate_summary_figure,
        generate_force_plot_html,
    )

    artifacts = load_model_artifacts()
    model_ready_row = preprocess_input(raw_applicant_df, artifacts)

    explainer = get_explainer(artifacts.model)
    contributions = get_local_contributions(explainer, model_ready_row)
    fig = generate_waterfall_figure(explainer, model_ready_row)
"""

from __future__ import annotations

import logging
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import shap

from config import Colors

logger = logging.getLogger(__name__)

#: Matplotlib cannot parse the CSS `rgba(...)` string format used by
#: `config.Colors.SURFACE_BORDER` (that token is CSS-only, for the HTML/
#: CSS dashboard chrome). This is the equivalent hairline border color
#: expressed as a plain hex value matplotlib can consume directly.
_MPL_BORDER_COLOR = "#2A3A55"

#: Module-level cache mapping id(model) -> fitted shap.TreeExplainer.
#: SHAP explainer construction inspects the full tree structure of the
#: model, which is non-trivial for a large LightGBM ensemble, so it is
#: built once per model instance and reused across every prediction.
_explainer_cache: dict[int, shap.TreeExplainer] = {}


class ExplainabilityError(Exception):
    """
    Raised when a SHAP explanation or plot cannot be generated.

    Wraps failures from explainer construction, SHAP value computation,
    or plot rendering, so calling UI code (the SHAP Explanation page)
    can show one clear message rather than a raw traceback.
    """


def get_explainer(model: Any) -> shap.TreeExplainer:
    """
    Build (or retrieve from cache) a SHAP TreeExplainer for the given
    model.

    Args:
        model: A fitted tree-based model (LightGBM, XGBoost, scikit-learn
            tree ensembles, etc.).

    Returns:
        A `shap.TreeExplainer` bound to `model`.

    Raises:
        ExplainabilityError: If the explainer cannot be constructed,
            typically because the model is not a supported tree-based
            estimator.
    """
    key = id(model)
    if key in _explainer_cache:
        return _explainer_cache[key]

    try:
        explainer = shap.TreeExplainer(model)
    except Exception as exc:  # noqa: BLE001
        message = (
            f"Failed to build SHAP TreeExplainer for model of type "
            f"'{type(model).__name__}'. SHAP's TreeExplainer requires a "
            f"supported tree-based model. Original error: {exc}"
        )
        logger.exception(message)
        raise ExplainabilityError(message) from exc

    _explainer_cache[key] = explainer
    return explainer


def _compute_explanation(
    explainer: shap.TreeExplainer, model_ready_df: pd.DataFrame
) -> shap.Explanation:
    """
    Run the explainer over a model-ready DataFrame and normalize the
    result to a `shap.Explanation` with a single 2D values array (i.e.
    the positive/default class for binary classifiers).

    Args:
        explainer: A `shap.TreeExplainer` from `get_explainer`.
        model_ready_df: Fully numeric, preprocessed feature matrix.

    Returns:
        A `shap.Explanation` object with `.values` shaped
        (n_rows, n_features) and `.data`/`.feature_names` populated.

    Raises:
        ExplainabilityError: If SHAP value computation fails.
    """
    if model_ready_df.empty:
        message = "Cannot compute SHAP values on an empty DataFrame (zero rows)."
        logger.error(message)
        raise ExplainabilityError(message)

    try:
        explanation = explainer(model_ready_df)
    except Exception as exc:  # noqa: BLE001
        message = f"SHAP value computation failed: {exc}"
        logger.exception(message)
        raise ExplainabilityError(message) from exc

    # Binary classifiers produce a 3D array (n_rows, n_features, n_classes)
    # in recent SHAP versions; select the positive (default) class so
    # every downstream plot/table works with a consistent 2D shape.
    if explanation.values.ndim == 3:
        positive_class_idx = explanation.values.shape[-1] - 1
        explanation = explanation[:, :, positive_class_idx]

    return explanation


def get_local_contributions(
    explainer: shap.TreeExplainer,
    model_ready_row: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Produce a plain, UI-friendly table of the top feature contributions
    for a single applicant's prediction.

    This is the data source for any custom HTML/CSS "top drivers" card
    on the Prediction page, independent of the matplotlib-based SHAP
    plots below.

    Args:
        explainer: A `shap.TreeExplainer` from `get_explainer`.
        model_ready_row: A single-row, preprocessed feature DataFrame.
        top_n: Number of top contributing features to return, ranked by
            absolute SHAP value.

    Returns:
        A DataFrame with columns ["feature", "value", "shap_value",
        "direction"], sorted by descending absolute SHAP value.
        "direction" is "increases risk" for positive contributions and
        "decreases risk" for negative ones.

    Raises:
        ExplainabilityError: If `model_ready_row` does not contain
            exactly one row, or SHAP computation fails.
    """
    if len(model_ready_row) != 1:
        message = (
            f"get_local_contributions expects exactly one row, got "
            f"{len(model_ready_row)}."
        )
        logger.error(message)
        raise ExplainabilityError(message)

    explanation = _compute_explanation(explainer, model_ready_row)
    row = explanation[0]

    contributions = pd.DataFrame(
        {
            "feature": row.feature_names,
            "value": row.data,
            "shap_value": row.values,
        }
    )
    contributions["direction"] = contributions["shap_value"].apply(
        lambda v: "increases risk" if v > 0 else "decreases risk"
    )
    contributions["abs_shap_value"] = contributions["shap_value"].abs()
    contributions = (
        contributions.sort_values("abs_shap_value", ascending=False)
        .drop(columns="abs_shap_value")
        .head(top_n)
        .reset_index(drop=True)
    )
    return contributions


def _apply_dark_theme(fig: plt.Figure) -> None:
    """
    Restyle a matplotlib figure to match the dashboard's dark,
    glassmorphic theme so SHAP plots don't appear as light-mode boxes
    dropped onto a dark page.

    Args:
        fig: The matplotlib Figure to restyle in place.
    """
    fig.patch.set_alpha(0.0)
    for ax in fig.axes:
        ax.patch.set_alpha(0.0)
        ax.tick_params(colors=Colors.TEXT_SECONDARY)
        ax.xaxis.label.set_color(Colors.TEXT_PRIMARY)
        ax.yaxis.label.set_color(Colors.TEXT_PRIMARY)
        ax.title.set_color(Colors.TEXT_PRIMARY)
        for spine in ax.spines.values():
            spine.set_color(_MPL_BORDER_COLOR)


def generate_waterfall_figure(
    explainer: shap.TreeExplainer,
    model_ready_row: pd.DataFrame,
    max_display: int = 10,
) -> plt.Figure:
    """
    Generate a SHAP waterfall plot explaining a single applicant's
    prediction.

    Args:
        explainer: A `shap.TreeExplainer` from `get_explainer`.
        model_ready_row: A single-row, preprocessed feature DataFrame.
        max_display: Maximum number of features to show individually
            before grouping the remainder into "other features".

    Returns:
        A matplotlib Figure ready to be rendered with
        `st.pyplot(fig, transparent=True)`.

    Raises:
        ExplainabilityError: If `model_ready_row` does not contain
            exactly one row, or plot generation fails.
    """
    if len(model_ready_row) != 1:
        message = f"Waterfall plot expects exactly one row, got {len(model_ready_row)}."
        logger.error(message)
        raise ExplainabilityError(message)

    explanation = _compute_explanation(explainer, model_ready_row)

    try:
        plt.close("all")
        shap.plots.waterfall(explanation[0], max_display=max_display, show=False)
        fig = plt.gcf()
        _apply_dark_theme(fig)
        fig.tight_layout()
    except Exception as exc:  # noqa: BLE001
        message = f"Failed to render SHAP waterfall plot: {exc}"
        logger.exception(message)
        raise ExplainabilityError(message) from exc

    return fig


def generate_summary_figure(
    explainer: shap.TreeExplainer,
    model_ready_df: pd.DataFrame,
    max_display: int = 15,
) -> plt.Figure:
    """
    Generate a SHAP summary (beeswarm) plot describing global feature
    impact across a sample of applicants.

    Args:
        explainer: A `shap.TreeExplainer` from `get_explainer`.
        model_ready_df: A multi-row, preprocessed feature DataFrame
            (typically a representative sample of the training or
            validation set, not the full dataset, for performance).
        max_display: Maximum number of top features to display.

    Returns:
        A matplotlib Figure ready to be rendered with
        `st.pyplot(fig, transparent=True)`.

    Raises:
        ExplainabilityError: If plot generation fails.
    """
    explanation = _compute_explanation(explainer, model_ready_df)

    try:
        plt.close("all")
        shap.summary_plot(
            explanation.values,
            explanation.data,
            feature_names=explanation.feature_names,
            max_display=max_display,
            show=False,
        )
        fig = plt.gcf()
        _apply_dark_theme(fig)
        fig.tight_layout()
    except Exception as exc:  # noqa: BLE001
        message = f"Failed to render SHAP summary plot: {exc}"
        logger.exception(message)
        raise ExplainabilityError(message) from exc

    return fig


def generate_force_plot_html(
    explainer: shap.TreeExplainer,
    model_ready_row: pd.DataFrame,
) -> str:
    """
    Generate a SHAP force plot for a single applicant as standalone HTML.

    The force plot is SHAP's own interactive JS/HTML visualizer rather
    than a matplotlib figure, so it is returned as an HTML string
    intended to be rendered via
    `st.components.v1.html(html_string, height=180)` rather than
    `st.pyplot`.

    Args:
        explainer: A `shap.TreeExplainer` from `get_explainer`.
        model_ready_row: A single-row, preprocessed feature DataFrame.

    Returns:
        A self-contained HTML string (including the required SHAP JS
        bundle) rendering the interactive force plot.

    Raises:
        ExplainabilityError: If `model_ready_row` does not contain
            exactly one row, or plot generation fails.
    """
    if len(model_ready_row) != 1:
        message = f"Force plot expects exactly one row, got {len(model_ready_row)}."
        logger.error(message)
        raise ExplainabilityError(message)

    explanation = _compute_explanation(explainer, model_ready_row)
    row = explanation[0]

    try:
        force_plot = shap.plots.force(
            row.base_values,
            row.values,
            row.data,
            feature_names=row.feature_names,
            matplotlib=False,
        )
        html_body = (
            f"<head>{shap.getjs()}</head><body>{force_plot.html()}</body>"
        )
    except Exception as exc:  # noqa: BLE001
        message = f"Failed to render SHAP force plot: {exc}"
        logger.exception(message)
        raise ExplainabilityError(message) from exc

    return html_body