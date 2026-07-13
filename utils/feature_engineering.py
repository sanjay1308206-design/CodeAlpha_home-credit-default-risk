"""Feature engineering module for the Home Credit Risk Intelligence pipeline.

This module is responsible for transforming a raw applicant dataframe into an
enriched dataframe of engineered features that is ready to be handed off to
``utils.preprocessor`` for further preprocessing (encoding, scaling, imputation,
etc.) and eventually to ``utils.predictor`` for scoring.

Design goals
------------
1. **Single Responsibility** - this module only *creates features*. It does not
   impute, scale, encode, or otherwise preprocess data (that is
   ``utils/preprocessor.py``'s job), and it does not load models or explain
   predictions (that is ``utils/model_loader.py`` / ``utils/explainability.py``'s
   job).
2. **Open/Closed** - new feature groups can be added by writing a new
   ``FeatureTransformer`` subclass and registering it in the pipeline, without
   modifying existing, already-tested transformers. This is the primary
   mechanism for the "future-proofing" requirement: additional feature
   engineering logic should be added as new transformers, not by editing
   ``create_basic_features`` / ``create_ratio_features`` in place.
3. **Liskov Substitution** - every concrete transformer can be used anywhere a
   ``FeatureTransformer`` is expected, because they all honor the same
   contract: accept a dataframe, return a dataframe with the same or a
   superset of rows/index, and never mutate the input in place.
4. **Interface Segregation** - the public functional API
   (``validate_input_dataframe``, ``create_basic_features``,
   ``create_ratio_features``, ``create_engineered_features``,
   ``prepare_features``) is intentionally small and focused so that callers
   (e.g. ``app.py`` or ``utils/preprocessor.py``) only depend on what they
   actually need.
5. **Dependency Inversion** - the orchestration logic
   (``FeatureEngineeringPipeline`` / ``create_engineered_features``) depends on
   the ``FeatureTransformer`` abstraction, not on concrete transformer
   implementations. Concrete transformers are injected, with sensible
   defaults provided for convenience.

No values that are meaningful business/domain parameters (column names,
epsilon values used to guard against division by zero, feature toggles) are
hardcoded inline in the transformation logic. They are instead centralized in
``FeatureEngineeringConfig``, which can be constructed with defaults or
overridden by the caller (e.g. wired up from ``config.py``).

Typical usage
-------------
    from utils.feature_engineering import prepare_features

    engineered_df = prepare_features(raw_applicant_df)

Or, with a custom configuration and extra transformers registered for future
feature engineering work::

    from utils.feature_engineering import (
        FeatureEngineeringConfig,
        FeatureEngineeringPipeline,
        BasicFeatureTransformer,
        RatioFeatureTransformer,
        prepare_features,
    )

    config = FeatureEngineeringConfig(epsilon=1e-6)
    pipeline = FeatureEngineeringPipeline(
        transformers=[
            BasicFeatureTransformer(config),
            RatioFeatureTransformer(config),
            MyNewDomainTransformer(config),  # future extension point
        ],
        config=config,
    )
    engineered_df = prepare_features(raw_applicant_df, config=config, pipeline=pipeline)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Module-level logger.
#
# This module never calls ``logging.basicConfig`` itself: configuring logging
# handlers/formatters/levels is the responsibility of the application entry
# point (e.g. ``app.py``). This library-style module simply emits records
# through the standard logging hierarchy so it composes cleanly with whatever
# logging setup the host application uses.
# --------------------------------------------------------------------------- #
logger = logging.getLogger(__name__)


# =============================================================================
# Custom exceptions
# =============================================================================
class FeatureEngineeringError(Exception):
    """Base exception for all errors raised by this module.

    Catching this exception type allows callers (e.g. ``app.py``) to handle
    every feature-engineering-related failure with a single ``except`` clause,
    while still allowing more granular handling via the subclasses below.
    """


class InputValidationError(FeatureEngineeringError):
    """Raised when the raw input dataframe fails structural validation.

    Examples of validation failures include: the input not being a
    ``pandas.DataFrame``, the dataframe being empty, or the dataframe missing
    columns that are required for downstream feature creation.
    """


class MissingColumnsError(InputValidationError):
    """Raised when one or more columns required for feature creation are absent.

    Attributes:
        missing_columns: The list of column names that were expected but not
            found in the input dataframe.
    """

    def __init__(self, missing_columns: Sequence[str], context: str = "") -> None:
        """Initialize the exception with the offending column names.

        Args:
            missing_columns: Column names that are missing from the dataframe.
            context: Optional human-readable context (e.g. the name of the
                transformer that required the columns), included in the
                error message to speed up debugging.
        """
        self.missing_columns: List[str] = list(missing_columns)
        context_suffix = f" (required by {context})" if context else ""
        message = (
            f"Missing required column(s){context_suffix}: {self.missing_columns}"
        )
        super().__init__(message)


class FeatureComputationError(FeatureEngineeringError):
    """Raised when a feature transformer fails while computing a feature.

    This wraps the underlying exception so that callers get a clear signal
    that the failure happened during feature engineering, while still
    preserving the original traceback via exception chaining (``raise ... from``).
    """


# =============================================================================
# Configuration
# =============================================================================
@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Centralized, immutable configuration for feature engineering.

    All column names and numeric constants used by the transformers in this
    module are defined here rather than being hardcoded inline. This keeps
    the module compatible with datasets whose column names may differ
    slightly (e.g. renamed upstream) and makes tuning safe divisors a matter
    of configuration rather than code changes.

    The default values below reflect the standard Home Credit Default Risk
    application-table schema. Override any field to adapt this module to a
    different schema without touching the transformer implementations.

    Attributes:
        income_col: Column name for total applicant income.
        credit_col: Column name for the requested/granted credit amount.
        annuity_col: Column name for the loan annuity payment.
        goods_price_col: Column name for the price of the goods for which the
            loan is granted.
        days_birth_col: Column name for the applicant's age in days
            (negative, relative to the application date), as used by the
            Home Credit dataset.
        days_employed_col: Column name for the number of days the applicant
            has been employed (negative, relative to the application date).
        days_registration_col: Column name for days since the applicant last
            changed their registration.
        days_id_publish_col: Column name for days since the applicant's
            identity document was last changed.
        children_col: Column name for the number of children the applicant has.
        family_members_col: Column name for the total number of family members.
        epsilon: Small constant added to denominators to avoid division by
            zero / infinities when computing ratio features.
        days_employed_anomaly_value: Sentinel value used in the raw Home
            Credit dataset to flag "not employed" (365243 days). Rows with
            this value are treated as missing/anomalous rather than being
            converted into an implausible employment length.
        anomaly_fill_value: Value substituted for ``days_employed_anomaly_value``
            occurrences prior to feature computation.
    """

    # --- Source column names -------------------------------------------------
    income_col: str = "AMT_INCOME_TOTAL"
    credit_col: str = "AMT_CREDIT"
    annuity_col: str = "AMT_ANNUITY"
    goods_price_col: str = "AMT_GOODS_PRICE"
    days_birth_col: str = "DAYS_BIRTH"
    days_employed_col: str = "DAYS_EMPLOYED"
    days_registration_col: str = "DAYS_REGISTRATION"
    days_id_publish_col: str = "DAYS_ID_PUBLISH"
    children_col: str = "CNT_CHILDREN"
    family_members_col: str = "CNT_FAM_MEMBERS"

    # --- Numeric safety / domain constants ------------------------------------
    epsilon: float = 1e-6
    days_employed_anomaly_value: int = 365_243
    anomaly_fill_value: float = np.nan

    # --- Columns required for each feature group ------------------------------
    # Expressed as a mapping so new transformers can register their own
    # requirements without changing the dataclass shape.
    required_columns_by_group: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "basic": [
                "DAYS_BIRTH",
                "DAYS_EMPLOYED",
                "CNT_CHILDREN",
                "CNT_FAM_MEMBERS",
                "AMT_INCOME_TOTAL",
            ],
            "ratio": [
                "AMT_INCOME_TOTAL",
                "AMT_CREDIT",
                "AMT_ANNUITY",
                "AMT_GOODS_PRICE",
            ],
        }
    )

    def all_required_columns(self) -> List[str]:
        """Return the de-duplicated union of columns required by every group.

        Returns:
            A list of unique column names required across all registered
            feature groups, preserving first-seen order.
        """
        seen: Dict[str, None] = {}
        for columns in self.required_columns_by_group.values():
            for column in columns:
                seen.setdefault(column, None)
        return list(seen.keys())


def get_default_config() -> FeatureEngineeringConfig:
    """Build the default :class:`FeatureEngineeringConfig`.

    Provided as a function (rather than relying on callers instantiating the
    dataclass directly) so that, in the future, defaults could be sourced
    from ``config.py`` (e.g. environment-specific column mappings) without
    changing every call site.

    Returns:
        A ``FeatureEngineeringConfig`` populated with standard Home Credit
        Default Risk column names and safe numeric defaults.
    """
    return FeatureEngineeringConfig()


# =============================================================================
# Transformer abstraction (Strategy pattern)
# =============================================================================
class FeatureTransformer(ABC):
    """Abstract base class for a single, self-contained feature-creation step.

    Concrete subclasses implement :meth:`transform` to append one cohesive
    group of engineered features (e.g. "basic" features or "ratio" features)
    to a copy of the input dataframe.

    Contract:
        * Implementations MUST NOT mutate the input dataframe in place; they
          must operate on and return a copy (or a new dataframe).
        * Implementations MUST NOT drop or reorder existing columns/rows.
        * Implementations MUST raise :class:`MissingColumnsError` if a column
          they depend on is absent, via :meth:`require_columns`.
        * Implementations SHOULD only ever *add* new, uniquely-named columns.

    This abstraction is the module's primary extension point: to add new
    feature engineering logic in the future, create a new subclass and
    register an instance of it with :class:`FeatureEngineeringPipeline`,
    rather than editing existing transformers.
    """

    def __init__(self, config: FeatureEngineeringConfig) -> None:
        """Initialize the transformer with shared configuration.

        Args:
            config: The feature engineering configuration providing column
                names and numeric constants used during transformation.
        """
        self._config = config

    @property
    @abstractmethod
    def name(self) -> str:
        """A short, human-readable identifier for this transformer.

        Used in log messages and error contexts to make it obvious which
        transformer produced or failed to produce a given feature.
        """
        raise NotImplementedError

    @abstractmethod
    def required_columns(self) -> List[str]:
        """Return the list of input columns this transformer depends on.

        Returns:
            Column names that must be present in the dataframe passed to
            :meth:`transform`.
        """
        raise NotImplementedError

    @abstractmethod
    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute and attach this transformer's engineered features.

        Args:
            df: A dataframe that is guaranteed to already contain every
                column returned by :meth:`required_columns`. Implementations
                receive their own private copy and may mutate it freely.

        Returns:
            The dataframe with new feature columns appended.
        """
        raise NotImplementedError

    def require_columns(self, df: pd.DataFrame) -> None:
        """Validate that every required column is present in ``df``.

        Args:
            df: The dataframe to check.

        Raises:
            MissingColumnsError: If any column from :meth:`required_columns`
                is not present in ``df``.
        """
        missing = [column for column in self.required_columns() if column not in df.columns]
        if missing:
            raise MissingColumnsError(missing, context=self.name)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate inputs and compute this transformer's features.

        This is a template method: it performs the shared validation and
        logging/error-wrapping boilerplate, then delegates the actual feature
        math to :meth:`_compute`, which subclasses implement.

        Args:
            df: The input dataframe. Never mutated in place.

        Returns:
            A new dataframe equal to ``df`` plus this transformer's
            engineered feature columns.

        Raises:
            MissingColumnsError: If required columns are absent.
            FeatureComputationError: If an unexpected error occurs while
                computing features.
        """
        logger.debug("Running feature transformer '%s' on %d row(s).", self.name, len(df))
        self.require_columns(df)

        # Work on a defensive copy so transformers never mutate caller state
        # and so failures in one transformer cannot corrupt the dataframe
        # seen by subsequent transformers in the pipeline.
        working_df = df.copy()

        try:
            result_df = self._compute(working_df)
        except MissingColumnsError:
            # Already the right exception type; propagate unchanged.
            raise
        except Exception as exc:  # noqa: BLE001 - intentionally broad, re-wrapped below.
            logger.error("Transformer '%s' failed while computing features.", self.name, exc_info=True)
            raise FeatureComputationError(
                f"Transformer '{self.name}' failed to compute features: {exc}"
            ) from exc

        new_columns = [c for c in result_df.columns if c not in df.columns]
        logger.info(
            "Transformer '%s' added %d feature(s): %s",
            self.name,
            len(new_columns),
            new_columns,
        )
        return result_df


class BasicFeatureTransformer(FeatureTransformer):
    """Creates basic, single-source-column engineered features.

    Produces demographic and employment features derived directly from raw
    applicant fields, such as age in years and years of employment, plus
    simple per-capita and household-composition features.
    """

    @property
    def name(self) -> str:
        return "BasicFeatureTransformer"

    def required_columns(self) -> List[str]:
        return list(self._config.required_columns_by_group.get("basic", []))

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self._config

        # --- Age in years ---------------------------------------------------
        # DAYS_BIRTH is stored as a negative day-count relative to the
        # application date; convert to a positive age in years.
        df["AGE_YEARS"] = (-df[cfg.days_birth_col] / 365.25).astype(float)

        # --- Employment length in years -------------------------------------
        # The raw dataset encodes "currently unemployed / not applicable"
        # using a sentinel value (365243 days). We neutralize that sentinel
        # to NaN *before* converting to years, so it does not silently
        # produce a nonsensical ~1000-year employment length.
        days_employed = df[cfg.days_employed_col].replace(
            cfg.days_employed_anomaly_value, cfg.anomaly_fill_value
        )
        df["EMPLOYED_YEARS"] = (-days_employed / 365.25).astype(float)
        df["IS_EMPLOYED_ANOMALY"] = (
            df[cfg.days_employed_col] == cfg.days_employed_anomaly_value
        ).astype(int)

        # --- Household composition ------------------------------------------
        # Guard against division by zero when a household is reported with
        # zero family members by flooring the denominator with epsilon.
        family_members = df[cfg.family_members_col].astype(float)
        df["INCOME_PER_FAMILY_MEMBER"] = df[cfg.income_col] / (family_members + cfg.epsilon)

        # Non-child adults in the household (never negative).
        non_child_members = family_members - df[cfg.children_col].astype(float)
        df["ADULTS_IN_FAMILY"] = non_child_members.clip(lower=0)

        # Boolean-as-int flag: does the applicant have any children.
        df["HAS_CHILDREN"] = (df[cfg.children_col].astype(float) > 0).astype(int)

        return df


class RatioFeatureTransformer(FeatureTransformer):
    """Creates ratio-based engineered features from financial amount columns.

    These ratios are well-established, high-signal features in credit risk
    modeling: they normalize absolute monetary amounts (which vary widely in
    scale) into relative measures of affordability and leverage.
    """

    @property
    def name(self) -> str:
        return "RatioFeatureTransformer"

    def required_columns(self) -> List[str]:
        return list(self._config.required_columns_by_group.get("ratio", []))

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self._config

        income = df[cfg.income_col].astype(float)
        credit = df[cfg.credit_col].astype(float)
        annuity = df[cfg.annuity_col].astype(float)
        goods_price = df[cfg.goods_price_col].astype(float)

        # Credit relative to income: how many years of income the loan represents.
        df["CREDIT_INCOME_RATIO"] = credit / (income + cfg.epsilon)

        # Annuity relative to income: rough affordability / debt-burden signal.
        df["ANNUITY_INCOME_RATIO"] = annuity / (income + cfg.epsilon)

        # Implied loan term in periods (credit / annuity), a common proxy for
        # loan duration when an explicit term column is not provided.
        df["CREDIT_TERM"] = credit / (annuity + cfg.epsilon)

        # How much of the requested credit exceeds the goods price -
        # a positive gap can indicate financing beyond the purchased item.
        df["CREDIT_GOODS_PRICE_DIFF"] = credit - goods_price
        df["CREDIT_GOODS_PRICE_RATIO"] = credit / (goods_price + cfg.epsilon)

        # Annuity relative to credit: implied periodic repayment rate.
        df["ANNUITY_CREDIT_RATIO"] = annuity / (credit + cfg.epsilon)

        return df


# =============================================================================
# Pipeline (Dependency Inversion: depends on the FeatureTransformer abstraction)
# =============================================================================
class FeatureEngineeringPipeline:
    """Runs an ordered sequence of :class:`FeatureTransformer` instances.

    The pipeline is the single place responsible for orchestrating multiple
    feature groups, while remaining agnostic to what those groups actually
    compute. Extending the system with new feature engineering logic later
    means constructing the pipeline with additional transformers - no
    changes to this class are required.

    Attributes:
        transformers: The ordered list of transformers that will be applied,
            in sequence, to the input dataframe.
    """

    def __init__(
        self,
        transformers: Sequence[FeatureTransformer],
        config: Optional[FeatureEngineeringConfig] = None,
    ) -> None:
        """Initialize the pipeline.

        Args:
            transformers: Ordered collection of transformers to run.
            config: Configuration used for bookkeeping (currently unused
                directly by the pipeline itself, but accepted for
                forward-compatibility with future orchestration needs, e.g.
                conditionally skipping transformers based on feature flags).

        Raises:
            ValueError: If ``transformers`` is empty.
        """
        if not transformers:
            raise ValueError("FeatureEngineeringPipeline requires at least one transformer.")
        self.transformers: List[FeatureTransformer] = list(transformers)
        self._config = config or get_default_config()

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply every registered transformer to ``df`` in order.

        Args:
            df: The validated input dataframe.

        Returns:
            The dataframe after all transformers have been applied, in the
            order the transformers were registered. The original columns of
            ``df`` are preserved verbatim; only new columns are appended.

        Raises:
            MissingColumnsError: If a transformer's required columns are absent.
            FeatureComputationError: If a transformer fails during computation.
        """
        result_df = df
        for transformer in self.transformers:
            result_df = transformer.transform(result_df)
        return result_df


def _default_transformers(config: FeatureEngineeringConfig) -> List[FeatureTransformer]:
    """Build the default, ordered list of transformers.

    Kept as a private factory function so that :func:`create_engineered_features`
    and :func:`prepare_features` share a single source of truth for "what
    runs by default", while still allowing callers to override the list
    entirely for custom or future pipelines.

    Args:
        config: The feature engineering configuration to inject into each
            transformer.

    Returns:
        The default ordered list of transformers: basic features first
        (since ratio features do not depend on them, order here is chosen
        for readability/log clarity rather than a hard dependency), then
        ratio features.
    """
    return [
        BasicFeatureTransformer(config),
        RatioFeatureTransformer(config),
    ]


# =============================================================================
# Public functional API
# =============================================================================
def validate_input_dataframe(
    df: pd.DataFrame,
    required_columns: Optional[Sequence[str]] = None,
    config: Optional[FeatureEngineeringConfig] = None,
) -> None:
    """Validate that a raw applicant dataframe is structurally sound.

    Performs the following checks, in order, failing fast on the first
    violation:
        1. ``df`` is actually a ``pandas.DataFrame``.
        2. ``df`` is not empty (has at least one row and one column).
        3. ``df`` contains every column in ``required_columns`` (defaulting
           to the union of all columns required by the default feature
           groups in ``config``).

    Args:
        df: The raw applicant dataframe to validate.
        required_columns: Explicit list of columns that must be present. If
            ``None``, defaults to ``config.all_required_columns()``.
        config: Configuration providing default required columns when
            ``required_columns`` is not supplied. Defaults to
            :func:`get_default_config` if not provided.

    Raises:
        InputValidationError: If ``df`` is not a ``pandas.DataFrame`` or is empty.
        MissingColumnsError: If any required column is missing from ``df``.
    """
    cfg = config or get_default_config()

    if not isinstance(df, pd.DataFrame):
        message = f"Expected a pandas.DataFrame, got {type(df).__name__} instead."
        logger.error(message)
        raise InputValidationError(message)

    if df.empty or df.shape[1] == 0:
        message = "Input dataframe is empty; cannot perform feature engineering."
        logger.error(message)
        raise InputValidationError(message)

    columns_to_check = list(required_columns) if required_columns is not None else cfg.all_required_columns()
    missing = [column for column in columns_to_check if column not in df.columns]
    if missing:
        logger.error("Input dataframe is missing required columns: %s", missing)
        raise MissingColumnsError(missing, context="validate_input_dataframe")

    logger.debug(
        "Input dataframe validated successfully: %d row(s), %d column(s).",
        df.shape[0],
        df.shape[1],
    )


def create_basic_features(
    df: pd.DataFrame,
    config: Optional[FeatureEngineeringConfig] = None,
) -> pd.DataFrame:
    """Create basic demographic/employment engineered features.

    Wraps :class:`BasicFeatureTransformer` behind a simple functional
    interface for callers that only need this one feature group (e.g. for
    unit testing or partial pipelines).

    Args:
        df: Raw or partially-engineered applicant dataframe. Must already
            contain the columns declared under the ``"basic"`` group in
            ``config.required_columns_by_group``.
        config: Feature engineering configuration. Defaults to
            :func:`get_default_config` if not provided.

    Returns:
        A new dataframe equal to ``df`` plus basic engineered feature columns
        (e.g. ``AGE_YEARS``, ``EMPLOYED_YEARS``, ``INCOME_PER_FAMILY_MEMBER``).

    Raises:
        MissingColumnsError: If required source columns are absent.
        FeatureComputationError: If feature computation fails unexpectedly.
    """
    cfg = config or get_default_config()
    transformer = BasicFeatureTransformer(cfg)
    return transformer.transform(df)


def create_ratio_features(
    df: pd.DataFrame,
    config: Optional[FeatureEngineeringConfig] = None,
) -> pd.DataFrame:
    """Create ratio-based financial engineered features.

    Wraps :class:`RatioFeatureTransformer` behind a simple functional
    interface for callers that only need this one feature group.

    Args:
        df: Raw or partially-engineered applicant dataframe. Must already
            contain the columns declared under the ``"ratio"`` group in
            ``config.required_columns_by_group``.
        config: Feature engineering configuration. Defaults to
            :func:`get_default_config` if not provided.

    Returns:
        A new dataframe equal to ``df`` plus ratio engineered feature columns
        (e.g. ``CREDIT_INCOME_RATIO``, ``ANNUITY_INCOME_RATIO``, ``CREDIT_TERM``).

    Raises:
        MissingColumnsError: If required source columns are absent.
        FeatureComputationError: If feature computation fails unexpectedly.
    """
    cfg = config or get_default_config()
    transformer = RatioFeatureTransformer(cfg)
    return transformer.transform(df)


def create_engineered_features(
    df: pd.DataFrame,
    config: Optional[FeatureEngineeringConfig] = None,
    pipeline: Optional[FeatureEngineeringPipeline] = None,
) -> pd.DataFrame:
    """Run the full feature engineering pipeline over a raw applicant dataframe.

    This is the extension point intended for future feature engineering
    work: to add new feature groups, construct a custom
    :class:`FeatureEngineeringPipeline` (with your own
    :class:`FeatureTransformer` subclasses included) and pass it in via
    ``pipeline``. If ``pipeline`` is omitted, the default pipeline
    (:class:`BasicFeatureTransformer` followed by
    :class:`RatioFeatureTransformer`) is used.

    Args:
        df: The raw applicant dataframe, already validated via
            :func:`validate_input_dataframe`.
        config: Feature engineering configuration. Defaults to
            :func:`get_default_config` if not provided. Ignored if
            ``pipeline`` is supplied (the pipeline carries its own config).
        pipeline: An explicit pipeline to run instead of the default one.
            Enables injecting additional/custom transformers without
            modifying this function (Open/Closed Principle).

    Returns:
        A new dataframe containing all original columns plus every
        engineered feature column produced by the pipeline's transformers,
        in the order the transformers were run.

    Raises:
        MissingColumnsError: If a transformer's required columns are absent.
        FeatureComputationError: If any transformer fails during computation.
    """
    cfg = config or get_default_config()
    active_pipeline = pipeline or FeatureEngineeringPipeline(_default_transformers(cfg), config=cfg)

    logger.info(
        "Starting feature engineering pipeline with %d transformer(s) on %d row(s).",
        len(active_pipeline.transformers),
        len(df),
    )
    engineered_df = active_pipeline.run(df)
    logger.info(
        "Feature engineering pipeline complete. Output shape: %s (started at %s).",
        engineered_df.shape,
        df.shape,
    )
    return engineered_df


def prepare_features(
    df: pd.DataFrame,
    config: Optional[FeatureEngineeringConfig] = None,
    pipeline: Optional[FeatureEngineeringPipeline] = None,
    required_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """End-to-end entry point: validate, engineer, and order features.

    This is the primary function other modules (e.g. ``utils/preprocessor.py``
    or ``app.py``) should call. It composes the smaller building blocks in
    this module:

        1. :func:`validate_input_dataframe` - fail fast on structurally
           invalid input.
        2. :func:`create_engineered_features` - run the transformer pipeline.
        3. Column-order preservation - the original applicant columns are
           kept in their original order, immediately followed by newly
           engineered columns in the deterministic order they were produced.
           This guarantees a stable, reproducible column ordering for
           downstream preprocessing steps that may be order-sensitive
           (e.g. positional feature selection).

    Args:
        df: The raw applicant dataframe.
        config: Feature engineering configuration. Defaults to
            :func:`get_default_config` if not provided.
        pipeline: Optional custom pipeline (see :func:`create_engineered_features`).
        required_columns: Optional explicit list of columns required for
            validation. Defaults to the configuration's declared requirements.

    Returns:
        A new dataframe, ready for ``utils/preprocessor.py``, containing the
        original applicant columns (in their original order) followed by all
        engineered feature columns.

    Raises:
        InputValidationError: If ``df`` is not a valid, non-empty dataframe.
        MissingColumnsError: If required source columns are missing.
        FeatureComputationError: If feature computation fails unexpectedly.

    Example:
        >>> from utils.feature_engineering import prepare_features
        >>> engineered_df = prepare_features(raw_applicant_df)
    """
    cfg = config or get_default_config()

    # Step 1: structural validation. Fails fast with a clear, typed error
    # before any (potentially expensive) computation happens.
    validate_input_dataframe(df, required_columns=required_columns, config=cfg)

    # Preserve the original column order up front so we can reconstruct it
    # deterministically after new columns have been appended by the pipeline.
    original_column_order: List[str] = list(df.columns)

    # Step 2: run feature engineering.
    engineered_df = create_engineered_features(df, config=cfg, pipeline=pipeline)

    # Step 3: enforce column order = original columns (original order) +
    # newly engineered columns (order in which they were created).
    engineered_only_columns = [
        column for column in engineered_df.columns if column not in original_column_order
    ]
    ordered_columns = original_column_order + engineered_only_columns

    # Defensive check: every original column must still be present. If a
    # transformer ever violates the "never drop columns" contract, surface
    # that as a loud, actionable error rather than silently returning a
    # dataframe with an unexpected schema.
    missing_after_pipeline = [c for c in original_column_order if c not in engineered_df.columns]
    if missing_after_pipeline:
        message = (
            "Feature engineering pipeline dropped originally-present column(s): "
            f"{missing_after_pipeline}. Transformers must never remove columns."
        )
        logger.error(message)
        raise FeatureComputationError(message)

    result_df = engineered_df.loc[:, ordered_columns]

    logger.info(
        "prepare_features complete: %d original column(s) + %d engineered column(s) = "
        "%d total column(s), %d row(s).",
        len(original_column_order),
        len(engineered_only_columns),
        len(ordered_columns),
        len(result_df),
    )
    return result_df