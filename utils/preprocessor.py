"""
utils/preprocessor.py
======================

Responsible exclusively for transforming raw applicant data into the
exact numerical matrix the trained LightGBM model expects:
    1. Feature alignment  - reindex incoming data to the model's known
       column set (add missing columns as NaN, drop unexpected ones,
       enforce training-time column order).
    2. Missing value handling - apply the fitted numerical and
       categorical imputers.
    3. Categorical encoding - apply the fitted ordinal encoder.

This module never loads artifacts from disk itself (that is
`utils/model_loader.py`'s job) and never computes a prediction (that is
`utils/predictor.py`'s job). It receives an already-loaded
`ModelArtifacts` bundle and a raw `pandas.DataFrame`, and returns a
model-ready `pandas.DataFrame`. Keeping this boundary strict means the
same preprocessing path is used identically whether the input came from
the single-applicant Prediction form or a future batch-upload feature.

Usage:
    from utils.model_loader import load_model_artifacts
    from utils.preprocessor import preprocess_input

    artifacts = load_model_artifacts()
    model_ready_df = preprocess_input(raw_applicant_df, artifacts)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from utils.model_loader import ModelArtifacts

logger = logging.getLogger(__name__)


class PreprocessingError(Exception):
    """
    Raised when raw input data cannot be transformed into a model-ready
    format.

    Wrapping imputer/encoder/alignment failures in this domain-specific
    exception lets calling UI code (e.g. the Prediction page) show a
    single clear message rather than a raw sklearn traceback.
    """


def _get_fitted_columns(transformer: object, fallback: list[str]) -> list[str]:
    """
    Recover the list of column names a scikit-learn transformer was
    fitted on.

    Modern scikit-learn transformers fitted on a DataFrame expose a
    `feature_names_in_` attribute. If the transformer was instead fitted
    on a bare numpy array (no column names available), this falls back
    to the provided `fallback` list so the pipeline still works, at the
    cost of relying on positional column order being preserved upstream.

    Args:
        transformer: A fitted scikit-learn transformer (e.g. an imputer
            or encoder).
        fallback: Column names to use if the transformer has no
            `feature_names_in_` attribute.

    Returns:
        List of column names, in fitted order.
    """
    names = getattr(transformer, "feature_names_in_", None)
    if names is None:
        return list(fallback)
    return list(names)


def align_features(raw_df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """
    Reindex a raw DataFrame to exactly match the model's expected columns.

    Any column the model expects but that is absent from `raw_df` is
    added and filled with NaN (so it flows into the imputation step
    downstream, rather than raising immediately - this keeps the
    Prediction form tolerant of optional fields the user left blank).
    Any column present in `raw_df` but not expected by the model is
    dropped silently (e.g. an ID column that should never reach the
    model). Column order is enforced to match `feature_columns` exactly,
    since LightGBM (and many sklearn transformers) are sensitive to
    column order at inference time.

    Args:
        raw_df: Raw input data, one row per applicant.
        feature_columns: Ordered list of column names the model was
            trained on.

    Returns:
        A DataFrame with exactly `feature_columns` as its columns, in
        that order.

    Raises:
        PreprocessingError: If `raw_df` is empty (zero rows).
    """
    if raw_df.empty:
        message = "Cannot align an empty DataFrame (zero rows) to model features."
        logger.error(message)
        raise PreprocessingError(message)

    aligned = raw_df.reindex(columns=feature_columns)

    missing = set(feature_columns) - set(raw_df.columns)
    extra = set(raw_df.columns) - set(feature_columns)
    if missing:
        logger.info(
            "Input is missing %d expected column(s); filled with NaN for "
            "downstream imputation: %s",
            len(missing),
            sorted(missing),
        )
    if extra:
        logger.info(
            "Input had %d unexpected column(s), dropped: %s",
            len(extra),
            sorted(extra),
        )

    return aligned


def impute_missing_values(
    df: pd.DataFrame,
    num_imputer: object,
    cat_imputer: object,
) -> pd.DataFrame:
    """
    Fill missing values using the fitted numerical and categorical
    imputers.

    Numerical and categorical columns are identified from what each
    imputer was fitted on (via `feature_names_in_`), so this function
    stays correct even if the training pipeline's feature split changes,
    without needing a hard-coded column list here.

    Args:
        df: DataFrame already aligned to the model's expected columns
            (see `align_features`).
        num_imputer: Fitted imputer for numerical columns.
        cat_imputer: Fitted imputer for categorical columns.

    Returns:
        A copy of `df` with missing values filled.

    Raises:
        PreprocessingError: If either imputer fails to transform its
            corresponding columns.
    """
    result = df.copy()

    numeric_cols = [c for c in _get_fitted_columns(num_imputer, []) if c in result.columns]
    categorical_cols = [
        c for c in _get_fitted_columns(cat_imputer, []) if c in result.columns
    ]

    if numeric_cols:
        try:
            result[numeric_cols] = num_imputer.transform(result[numeric_cols])
        except Exception as exc:  # noqa: BLE001
            message = f"Numerical imputation failed on columns {numeric_cols}: {exc}"
            logger.exception(message)
            raise PreprocessingError(message) from exc

    if categorical_cols:
        try:
            result[categorical_cols] = cat_imputer.transform(result[categorical_cols])
        except Exception as exc:  # noqa: BLE001
            message = (
                f"Categorical imputation failed on columns {categorical_cols}: {exc}"
            )
            logger.exception(message)
            raise PreprocessingError(message) from exc

    return result


def encode_categorical(df: pd.DataFrame, ordinal_encoder: object) -> pd.DataFrame:
    """
    Apply the fitted ordinal encoder to the DataFrame's categorical
    columns.

    Args:
        df: DataFrame with missing values already imputed (see
            `impute_missing_values`).
        ordinal_encoder: Fitted `sklearn.preprocessing.OrdinalEncoder`.

    Returns:
        A copy of `df` with categorical columns replaced by their
        ordinal-encoded numeric representation.

    Raises:
        PreprocessingError: If encoding fails, most commonly because the
            input contains a category value that was never seen during
            training.
    """
    result = df.copy()
    categorical_cols = [
        c for c in _get_fitted_columns(ordinal_encoder, []) if c in result.columns
    ]

    if not categorical_cols:
        return result

    try:
        result[categorical_cols] = ordinal_encoder.transform(result[categorical_cols])
    except Exception as exc:  # noqa: BLE001
        message = (
            f"Categorical encoding failed on columns {categorical_cols}. This "
            f"usually means a value was submitted that the encoder never saw "
            f"during training. Original error: {exc}"
        )
        logger.exception(message)
        raise PreprocessingError(message) from exc

    return result


def preprocess_input(raw_df: pd.DataFrame, artifacts: "ModelArtifacts") -> pd.DataFrame:
    """
    Run the full preprocessing pipeline: align, impute, encode.

    This is the single public entry point most callers should use. It
    composes `align_features`, `impute_missing_values`, and
    `encode_categorical` in the correct order, and performs a final
    numeric cast so the result is safe to pass directly to
    `model.predict_proba`.

    Args:
        raw_df: Raw applicant data, one row per applicant, with column
            names matching (a subset or superset of) the original
            training feature names.
        artifacts: Loaded model artifacts bundle containing the imputers,
            encoder, and expected feature column list.

    Returns:
        A fully numeric, model-ready DataFrame with columns in the exact
        order `artifacts.feature_columns` specifies.

    Raises:
        PreprocessingError: If any stage of the pipeline fails.
    """
    aligned = align_features(raw_df, artifacts.feature_columns)
    imputed = impute_missing_values(aligned, artifacts.num_imputer, artifacts.cat_imputer)
    encoded = encode_categorical(imputed, artifacts.ordinal_encoder)

    try:
        model_ready = encoded.astype(np.float64)
    except Exception as exc:  # noqa: BLE001
        message = (
            "Final numeric cast failed after imputation/encoding. At least "
            f"one column still contains non-numeric values. Original error: {exc}"
        )
        logger.exception(message)
        raise PreprocessingError(message) from exc

    return model_ready[artifacts.feature_columns]