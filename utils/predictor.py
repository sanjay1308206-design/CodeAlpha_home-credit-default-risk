"""
utils/predictor.py
===================

Responsible exclusively for turning model-ready features into a
business-meaningful prediction result:
    1. Run `model.predict_proba` to get the probability of default.
    2. Classify that probability into a risk tier (Low / Medium / High /
       Very High) using the thresholds defined in `config.RiskThresholds`.
    3. Attach a human-readable recommendation string from
       `config.RiskLabels`.
    4. Derive a binary approve/decline decision using the operating
       cutoff in `config.RiskThresholds.decision_CUTOFF`.

This module depends on `utils/preprocessor.py` to turn raw input into a
model-ready matrix, and on `utils/model_loader.py`'s `ModelArtifacts` for
the trained model itself, but has no knowledge of Streamlit, HTML
rendering, or SHAP - that belongs to the UI layer and
`utils/explainability.py` respectively.

Usage:
    from utils.model_loader import load_model_artifacts
    from utils.predictor import predict_single

    artifacts = load_model_artifacts()
    result = predict_single(raw_applicant_df, artifacts)
    print(result.probability, result.risk_tier, result.decision)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from config import RiskLabels, RiskThresholds
from utils.preprocessor import PreprocessingError, preprocess_input

if TYPE_CHECKING:
    from utils.model_loader import ModelArtifacts

logger = logging.getLogger(__name__)


class PredictionError(Exception):
    """
    Raised when a prediction cannot be produced.

    Wraps failures from either the preprocessing stage or the model's
    `predict_proba` call, so calling UI code can display one coherent
    error message regardless of where in the pipeline it originated.
    """


@dataclass(frozen=True)
class PredictionResult:
    """
    Structured result of a single applicant's default risk prediction.

    Attributes:
        probability: Predicted probability of default, in [0.0, 1.0].
        risk_tier: Human-readable risk tier label (e.g. "Low Risk"),
            derived from `probability` via `classify_risk`.
        recommendation: Suggested underwriting action text for the
            assigned risk tier, sourced from `config.RiskLabels`.
        decision: Binary decision string, either "Approve" or "Decline",
            derived by comparing `probability` against
            `config.RiskThresholds.decision_CUTOFF`.
        decision_cutoff: The probability cutoff used to derive
            `decision`, echoed back for transparency/auditability in the
            UI (e.g. "declined because probability 0.62 >= cutoff 0.50").
    """

    probability: float
    risk_tier: str
    recommendation: str
    decision: str
    decision_cutoff: float


def classify_risk(probability: float) -> str:
    """
    Map a default probability to a human-readable risk tier.

    Tiers are defined by the upper bounds in `config.RiskThresholds`:
    a probability strictly below `LOW` is "Low Risk", below `MEDIUM` is
    "Medium Risk", below `HIGH` is "High Risk", and anything at or above
    `HIGH` is "Very High Risk".

    Args:
        probability: Predicted probability of default, expected in
            [0.0, 1.0].

    Returns:
        One of "Low Risk", "Medium Risk", "High Risk", "Very High Risk".

    Raises:
        ValueError: If `probability` is not within [0.0, 1.0].
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            f"probability must be within [0.0, 1.0], got {probability!r}"
        )

    if probability < RiskThresholds.LOW:
        return RiskLabels.LOW
    if probability < RiskThresholds.MEDIUM:
        return RiskLabels.MEDIUM
    if probability < RiskThresholds.HIGH:
        return RiskLabels.HIGH
    return RiskLabels.VERY_HIGH


def _derive_decision(probability: float) -> str:
    """
    Convert a probability into a binary underwriting decision.

    Args:
        probability: Predicted probability of default.

    Returns:
        "Decline" if `probability` is at or above
        `RiskThresholds.decision_CUTOFF`, otherwise "Approve".
    """
    return "Decline" if probability >= RiskThresholds.decision_CUTOFF else "Approve"


def _extract_probability(model: object, model_ready_df: pd.DataFrame) -> pd.Series:
    """
    Run `predict_proba` and extract the probability of the positive
    (default) class as a Series aligned to `model_ready_df`'s index.

    Handles both the common binary-classifier output shape
    (n_samples, 2) - where column 1 is the positive class - and the
    edge case of a model that only outputs a single probability column.

    Args:
        model: A fitted classifier exposing `predict_proba`.
        model_ready_df: Preprocessed, fully numeric feature matrix.

    Returns:
        A pandas Series of default probabilities, one per row.

    Raises:
        PredictionError: If the model does not expose `predict_proba`,
            or the call raises for any reason.
    """
    if not hasattr(model, "predict_proba"):
        message = (
            f"Model of type '{type(model).__name__}' does not expose a "
            f"'predict_proba' method required to produce a probability."
        )
        logger.error(message)
        raise PredictionError(message)

    try:
        proba = model.predict_proba(model_ready_df)
    except Exception as exc:  # noqa: BLE001
        message = f"Model inference (predict_proba) failed: {exc}"
        logger.exception(message)
        raise PredictionError(message) from exc

    positive_class_col = 1 if proba.shape[1] > 1 else 0
    return pd.Series(proba[:, positive_class_col], index=model_ready_df.index)


def predict_single(raw_df: pd.DataFrame, artifacts: "ModelArtifacts") -> PredictionResult:
    """
    Produce a full prediction result for a single applicant.

    Args:
        raw_df: A single-row DataFrame of raw applicant data (as
            collected from the Prediction form).
        artifacts: Loaded model artifacts bundle.

    Returns:
        A `PredictionResult` with probability, risk tier, recommendation,
        and decision.

    Raises:
        PredictionError: If `raw_df` does not contain exactly one row,
            or if preprocessing/inference fails.
    """
    if len(raw_df) != 1:
        message = (
            f"predict_single expects exactly one row, got {len(raw_df)}. "
            f"Use predict_batch for multiple applicants."
        )
        logger.error(message)
        raise PredictionError(message)

    try:
        model_ready_df = preprocess_input(raw_df, artifacts)
    except PreprocessingError as exc:
        raise PredictionError(str(exc)) from exc

    probabilities = _extract_probability(artifacts.model, model_ready_df)
    probability = float(probabilities.iloc[0])

    risk_tier = classify_risk(probability)
    recommendation = RiskLabels().recommendationS.get(
        risk_tier, "No recommendation available for this risk tier."
    )

    return PredictionResult(
        probability=probability,
        risk_tier=risk_tier,
        recommendation=recommendation,
        decision=_derive_decision(probability),
        decision_cutoff=RiskThresholds.decision_CUTOFF,
    )


def predict_batch(raw_df: pd.DataFrame, artifacts: "ModelArtifacts") -> pd.DataFrame:
    """
    Produce predictions for multiple applicants at once.

    Intended for a future batch-upload feature (e.g. scoring a CSV of
    many applicants in one pass) without duplicating the preprocessing/
    inference/classification logic used by `predict_single`.

    Args:
        raw_df: A multi-row DataFrame of raw applicant data.
        artifacts: Loaded model artifacts bundle.

    Returns:
        A copy of `raw_df` with four additional columns appended:
        "probability", "risk_tier", "decision", and "recommendation".

    Raises:
        PredictionError: If `raw_df` is empty, or preprocessing/inference
            fails.
    """ 
    
    if raw_df.empty:
        message = "predict_batch received an empty DataFrame (zero rows)."
        logger.error(message)
        raise PredictionError(message)

    try:
        model_ready_df = preprocess_input(raw_df, artifacts)
    except PreprocessingError as exc:
        raise PredictionError(str(exc)) from exc

    probabilities = _extract_probability(artifacts.model, model_ready_df)

    result_df = raw_df.copy()
    result_df["probability"] = probabilities.values
    result_df["risk_tier"] = result_df["probability"].apply(classify_risk)
    result_df["decision"] = result_df["probability"].apply(_derive_decision)
    recommendations = RiskLabels().recommendationS
    result_df["recommendation"] = result_df["risk_tier"].map(
        lambda tier: recommendations.get(tier, "No recommendation available.")
    )

    return result_df