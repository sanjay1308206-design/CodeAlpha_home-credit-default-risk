"""
utils/model_loader.py
======================

Responsible exclusively for loading serialized artifacts from disk:
    - The trained LightGBM model
    - The fitted numerical imputer
    - The fitted categorical imputer
    - The fitted ordinal encoder
    - The list of feature columns the model expects, in order
    - The precomputed global feature-importance table

This module has no knowledge of Streamlit UI, prediction logic, or
explainability. Its single responsibility is: given the paths defined in
`config.py`, deserialize the artifacts and hand back well-typed Python
objects (or raise a clear, actionable exception if something is missing
or corrupt). `utils/predictor.py` and `utils/explainability.py` consume
the `ModelArtifacts` bundle produced here; they never touch disk paths
directly.

Loading is wrapped in `st.cache_resource` so the (potentially large)
model and encoders are deserialized once per server process rather than
on every page interaction/rerun.

Usage:
    from utils.model_loader import load_model_artifacts

    artifacts = load_model_artifacts()
    model = artifacts.model
    feature_columns = artifacts.feature_columns
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from config import AppConfig

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class ModelArtifactLoadError(Exception):
    """
    Raised when a required model artifact cannot be found or deserialized.

    Wrapping the underlying exception (FileNotFoundError, EOFError,
    joblib/pickle errors, etc.) in this domain-specific exception lets
    calling code (e.g. `app.py`) present a single, actionable error
    message to the user instead of leaking a raw traceback in the UI.
    """


@dataclass(frozen=True)
class ModelArtifacts:
    """
    Immutable bundle of every artifact required to run inference.

    Attributes:
        model: The trained LightGBM classifier (or any object exposing a
            scikit-learn-compatible `.predict_proba` method).
        num_imputer: Fitted imputer for numerical features.
        cat_imputer: Fitted imputer for categorical features.
        ordinal_encoder: Fitted ordinal encoder for categorical features.
        feature_columns: Ordered list of column names the model expects
            as input, used to align any incoming DataFrame before
            prediction.
        feature_importance: DataFrame with global feature importance
            scores, used by the Feature Importance page. Empty DataFrame
            if the file is missing (treated as optional, non-fatal).
    """

    model: Any
    num_imputer: Any
    cat_imputer: Any
    ordinal_encoder: Any
    feature_columns: list[str]
    feature_importance: pd.DataFrame


def _load_pickle(path: Path, *, artifact_name: str) -> Any:
    """
    Deserialize a single joblib/pickle artifact from disk.

    Args:
        path: Filesystem path to the serialized artifact.
        artifact_name: Human-readable name used in error messages/logs
            (e.g. "LightGBM model").

    Returns:
        The deserialized Python object.

    Raises:
        ModelArtifactLoadError: If the file does not exist, or if
            deserialization fails for any reason (corrupt file,
            incompatible library version, permission error, etc.).
    """
    if not path.exists():
        message = (
            f"Required artifact '{artifact_name}' not found at "
            f"'{path}'. Ensure the models/ directory contains all "
            f"expected .pkl files before starting the app."
        )
        logger.error(message)
        raise ModelArtifactLoadError(message)

    try:
        artifact = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - intentionally broad, re-raised typed
        message = (
            f"Failed to deserialize artifact '{artifact_name}' from "
            f"'{path}'. The file may be corrupted or saved with an "
            f"incompatible library version. Original error: {exc}"
        )
        logger.exception(message)
        raise ModelArtifactLoadError(message) from exc

    logger.info("Loaded artifact '%s' from '%s'.", artifact_name, path)
    return artifact


def _load_feature_importance(path: Path) -> pd.DataFrame:
    """
    Load the precomputed global feature-importance table.

    Unlike the model and encoders, this artifact is treated as optional:
    if it is missing, the app should still function (the Feature
    Importance page can show an empty-state message rather than crashing
    the entire application), so a missing file returns an empty
    DataFrame with the expected schema instead of raising.

    Args:
        path: Filesystem path to the feature importance CSV.

    Returns:
        A DataFrame with columns ["feature", "importance"], sorted by
        importance descending. Empty (but correctly-shaped) if the file
        is missing or unreadable.
    """
    
    expected_columns = ["feature", "importance"]

    if not path.exists():
        logger.warning(
            "Feature importance file not found at '%s'. The Feature "
            "Importance page will display an empty state.",
            path,
        )
        return pd.DataFrame(columns=expected_columns)

    try:
        df = pd.read_csv(path)
    except Exception:  # noqa: BLE001
        logger.exception(
            "Failed to read feature importance CSV at '%s'. Returning "
            "empty DataFrame.",
            path,
        )
        return pd.DataFrame(columns=expected_columns)

    missing_columns = set(expected_columns) - set(df.columns)
    if missing_columns:
        logger.warning(
            "Feature importance CSV at '%s' is missing expected columns "
            "%s. Returning empty DataFrame.",
            path,
            missing_columns,
        )
        return pd.DataFrame(columns=expected_columns)

    return df.sort_values("importance", ascending=False).reset_index(drop=True)


@st.cache_resource(show_spinner="Loading model and preprocessing artifacts...")
def load_model_artifacts() -> ModelArtifacts:
    """
    Load and cache every artifact required for inference and explanation.

    This is the single public entry point of this module. It is decorated
    with `st.cache_resource` so the potentially large model/encoder
    objects are deserialized exactly once per running server process
    (Streamlit reruns the script on every user interaction, so caching
    here is essential for performance).

    Returns:
        A fully populated `ModelArtifacts` instance.

    Raises:
        ModelArtifactLoadError: If any *required* artifact (model,
            imputers, encoder, feature columns) cannot be loaded. The
            feature-importance table is the only optional artifact.
    """
    model = _load_pickle(AppConfig.MODEL_PATH, artifact_name="LightGBM model")
    num_imputer = _load_pickle(
        AppConfig.NUM_IMPUTER_PATH, artifact_name="Numerical imputer"
    )
    cat_imputer = _load_pickle(
        AppConfig.CAT_IMPUTER_PATH, artifact_name="Categorical imputer"
    )
    ordinal_encoder = _load_pickle(
        AppConfig.ORDINAL_ENCODER_PATH, artifact_name="Ordinal encoder"
    )
    feature_columns = _load_pickle(
        AppConfig.FEATURE_COLUMNS_PATH, artifact_name="Feature columns"
    )

    if not isinstance(feature_columns, list):
        # Some training pipelines save this as a pandas Index or ndarray;
        # normalize to a plain list so downstream code has one consistent
        # type to reason about.
        feature_columns = list(feature_columns)

    feature_importance = _load_feature_importance(AppConfig.FEATURE_IMPORTANCE_PATH)

    return ModelArtifacts(
        model=model,
        num_imputer=num_imputer,
        cat_imputer=cat_imputer,
        ordinal_encoder=ordinal_encoder,
        feature_columns=feature_columns,
        feature_importance=feature_importance,
    )