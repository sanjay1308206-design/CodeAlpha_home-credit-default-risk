"""CSV validation utilities for the credit default prediction system.

This module provides a reusable, dependency-injectable validation pipeline
for CSV data submitted for either single-record or batch predictions. It is
transport-agnostic (no Flask, no Streamlit) so it can be imported by API
route handlers, CLI scripts, or background workers alike.

Typical usage example:

    schema = ColumnSchema(
        required_columns={"applicant_id": "any", "income": "float64"},
        id_column="applicant_id",
    )
    validator = CSVValidator(schema=schema)
    result = validator.validate(dataframe)

    if not result.is_valid:
        raise ValidationFailedError(result)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Set

import pandas as pd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class ValidationError(Exception):
    """Base class for all validation-related errors raised by this module.

    Attributes:
        message: Human-readable description of the failure.
    """

    def __init__(self, message: str) -> None:
        """Initializes the exception.

        Args:
            message: Human-readable description of the failure.
        """
        self.message = message
        super().__init__(self.message)


class EmptyDataFrameError(ValidationError):
    """Raised when the supplied DataFrame contains zero rows."""


class MissingColumnsError(ValidationError):
    """Raised when one or more required columns are absent.

    Attributes:
        missing_columns: The set of required columns that were not found.
    """

    def __init__(self, missing_columns: Set[str]) -> None:
        """Initializes the exception.

        Args:
            missing_columns: The set of required columns that were not found.
        """
        self.missing_columns = missing_columns
        super().__init__(f"Missing required columns: {sorted(missing_columns)}")


class ExtraColumnsError(ValidationError):
    """Raised when unexpected columns are present and strict mode is enabled.

    Attributes:
        extra_columns: The set of columns not defined in the schema.
    """

    def __init__(self, extra_columns: Set[str]) -> None:
        """Initializes the exception.

        Args:
            extra_columns: The set of columns not defined in the schema.
        """
        self.extra_columns = extra_columns
        super().__init__(f"Unexpected extra columns: {sorted(extra_columns)}")


class DataTypeError(ValidationError):
    """Raised when one or more columns fail dtype coercion/validation.

    Attributes:
        type_errors: Mapping of column name to a description of the
            mismatch (expected vs. actual dtype).
    """

    def __init__(self, type_errors: Dict[str, str]) -> None:
        """Initializes the exception.

        Args:
            type_errors: Mapping of column name to a description of the
                mismatch (expected vs. actual dtype).
        """
        self.type_errors = type_errors
        super().__init__(f"Datatype validation failed: {type_errors}")


class DuplicateIDError(ValidationError):
    """Raised when the ID column contains duplicate applicant identifiers.

    Attributes:
        duplicate_ids: The list of IDs that appear more than once.
    """

    def __init__(self, duplicate_ids: List[str]) -> None:
        """Initializes the exception.

        Args:
            duplicate_ids: The list of IDs that appear more than once.
        """
        self.duplicate_ids = duplicate_ids
        super().__init__(f"Duplicate applicant IDs found: {duplicate_ids}")


class ValidationFailedError(ValidationError):
    """Summarizes a failed :class:`ValidationResult` as a single exception.

    Useful for callers that prefer try/except flow over inspecting a
    result object.

    Attributes:
        result: The full structured validation result.
    """

    def __init__(self, result: "ValidationResult") -> None:
        """Initializes the exception.

        Args:
            result: The full structured validation result that triggered
                this exception.
        """
        self.result = result
        super().__init__("; ".join(result.errors) or "Validation failed")


# --------------------------------------------------------------------------- #
# Configuration / Schema
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ColumnSchema:
    """Defines the expected shape of an incoming CSV.

    This is injected into :class:`CSVValidator` so the same validator
    implementation can be reused across different models or endpoints
    (e.g., single prediction vs. batch prediction) simply by supplying a
    different schema. This keeps :class:`CSVValidator` closed for
    modification but open for extension (Open/Closed Principle).

    Attributes:
        required_columns: Mapping of column name to expected pandas dtype
            string (e.g., ``"int64"``, ``"float64"``, ``"object"``). Use
            ``"any"`` as the value to skip dtype checking for that column.
        id_column: Name of the column that uniquely identifies an
            applicant/record. Used for duplicate detection.
        allow_extra_columns: If False, any column not present in
            ``required_columns`` triggers an :class:`ExtraColumnsError`.
        coerce_numeric: If True, the validator will attempt to coerce
            numeric-like columns before failing a dtype check (e.g. a
            column read as ``object`` but containing only numeric strings).
    """

    required_columns: Dict[str, str]
    id_column: str
    allow_extra_columns: bool = False
    coerce_numeric: bool = True

    def column_names(self) -> Set[str]:
        """Returns the set of required column names.

        Returns:
            A set containing every key of ``required_columns``.
        """
        return set(self.required_columns.keys())


# --------------------------------------------------------------------------- #
# Result object
# --------------------------------------------------------------------------- #
@dataclass
class ValidationResult:
    """Structured outcome of a validation run.

    Attributes:
        is_valid: True if the DataFrame passed every enabled check.
        row_count: Number of rows in the validated DataFrame.
        errors: List of human-readable error messages (blocking issues).
        warnings: List of human-readable non-blocking notices.
        missing_columns: Required columns absent from the input.
        extra_columns: Columns present in the input but not in the schema.
        type_errors: Mapping of column name to dtype mismatch description.
        duplicate_ids: IDs found more than once in the ID column.
    """

    is_valid: bool = True
    row_count: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    missing_columns: Set[str] = field(default_factory=set)
    extra_columns: Set[str] = field(default_factory=set)
    type_errors: Dict[str, str] = field(default_factory=dict)
    duplicate_ids: List[str] = field(default_factory=list)

    def add_error(self, message: str) -> None:
        """Records a blocking error and flips ``is_valid`` to False.

        Args:
            message: Human-readable description of the error.
        """
        self.errors.append(message)
        self.is_valid = False

    def add_warning(self, message: str) -> None:
        """Records a non-blocking warning.

        Args:
            message: Human-readable description of the warning.
        """
        self.warnings.append(message)

    def raise_if_invalid(self) -> None:
        """Raises :class:`ValidationFailedError` if validation failed.

        Raises:
            ValidationFailedError: If ``is_valid`` is False.
        """
        if not self.is_valid:
            raise ValidationFailedError(self)

    def to_dict(self) -> Dict[str, object]:
        """Serializes the result into a JSON-friendly dictionary.

        Returns:
            A dictionary representation suitable for API responses.
        """
        return {
            "is_valid": self.is_valid,
            "row_count": self.row_count,
            "errors": self.errors,
            "warnings": self.warnings,
            "missing_columns": sorted(self.missing_columns),
            "extra_columns": sorted(self.extra_columns),
            "type_errors": self.type_errors,
            "duplicate_ids": self.duplicate_ids,
        }


# --------------------------------------------------------------------------- #
# Validator
# --------------------------------------------------------------------------- #
class CSVValidator:
    """Validates a pandas DataFrame parsed from an uploaded CSV.

    The validator is intentionally split into small, single-purpose
    private methods (Single Responsibility Principle) that are each called
    from the public :meth:`validate` orchestration method. Behavior is
    configured entirely through the injected :class:`ColumnSchema`, which
    makes this class trivially reusable for both single-record prediction
    (a one-row DataFrame) and batch prediction (an N-row DataFrame) without
    any changes to the validator itself.

    Attributes:
        schema: The column schema this validator enforces.
        fail_fast: If True, ``validate`` raises on the first error instead
            of accumulating a full report.
    """

    def __init__(self, schema: ColumnSchema, fail_fast: bool = False) -> None:
        """Initializes the validator.

        Args:
            schema: The column schema this validator should enforce.
            fail_fast: If True, raise immediately on the first failed
                check. If False (default), run every check and return a
                complete :class:`ValidationResult`.
        """
        self.schema = schema
        self.fail_fast = fail_fast

    def validate(self, dataframe: pd.DataFrame) -> ValidationResult:
        """Runs the full validation pipeline against a DataFrame.

        Args:
            dataframe: The parsed CSV data to validate.

        Returns:
            A populated :class:`ValidationResult` describing the outcome.

        Raises:
            ValidationError: If ``fail_fast`` is True and a check fails.
        """
        result = ValidationResult(row_count=len(dataframe))
        logger.info("Starting CSV validation for %d rows", result.row_count)

        try:
            self._check_not_empty(dataframe)
        except EmptyDataFrameError as exc:
            result.add_error(exc.message)
            logger.warning("Validation aborted early: %s", exc.message)
            if self.fail_fast:
                raise
            # No point checking columns/dtypes/duplicates on an empty frame.
            return result

        try:
            self._check_missing_columns(dataframe)
        except MissingColumnsError as exc:
            result.missing_columns = exc.missing_columns
            result.add_error(exc.message)
            logger.warning(exc.message)
            if self.fail_fast:
                raise
            # Downstream dtype/duplicate checks are unreliable without the
            # expected columns present, so skip them.
            return result

        try:
            self._check_extra_columns(dataframe)
        except ExtraColumnsError as exc:
            result.extra_columns = exc.extra_columns
            result.add_error(exc.message)
            logger.warning(exc.message)
            if self.fail_fast:
                raise
        else:
            extras = self._get_extra_columns(dataframe)
            if extras:
                result.extra_columns = extras
                result.add_warning(f"Ignoring unexpected columns: {sorted(extras)}")

        try:
            self._check_datatypes(dataframe)
        except DataTypeError as exc:
            result.type_errors = exc.type_errors
            result.add_error(exc.message)
            logger.warning(exc.message)
            if self.fail_fast:
                raise

        try:
            self._check_duplicate_ids(dataframe)
        except DuplicateIDError as exc:
            result.duplicate_ids = exc.duplicate_ids
            result.add_error(exc.message)
            logger.warning(exc.message)
            if self.fail_fast:
                raise

        if result.is_valid:
            logger.info("CSV validation passed for %d rows", result.row_count)
        else:
            logger.error(
                "CSV validation failed with %d error(s): %s",
                len(result.errors),
                result.errors,
            )

        return result

    # ------------------------------------------------------------------ #
    # Individual checks
    # ------------------------------------------------------------------ #
    def _check_not_empty(self, dataframe: pd.DataFrame) -> None:
        """Ensures the DataFrame has at least one row.

        Args:
            dataframe: The DataFrame to check.

        Raises:
            EmptyDataFrameError: If the DataFrame has zero rows.
        """
        if dataframe.empty or len(dataframe) == 0:
            raise EmptyDataFrameError("Uploaded CSV contains no data rows.")

    def _check_missing_columns(self, dataframe: pd.DataFrame) -> None:
        """Ensures every required column is present.

        Args:
            dataframe: The DataFrame to check.

        Raises:
            MissingColumnsError: If any required column is absent.
        """
        missing = self.schema.column_names() - set(dataframe.columns)
        if missing:
            raise MissingColumnsError(missing)

    def _get_extra_columns(self, dataframe: pd.DataFrame) -> Set[str]:
        """Computes columns present in the data but not in the schema.

        Args:
            dataframe: The DataFrame to inspect.

        Returns:
            The set of unexpected column names.
        """
        return set(dataframe.columns) - self.schema.column_names()

    def _check_extra_columns(self, dataframe: pd.DataFrame) -> None:
        """Enforces strict-mode rejection of unexpected columns.

        Args:
            dataframe: The DataFrame to check.

        Raises:
            ExtraColumnsError: If extra columns exist and
                ``schema.allow_extra_columns`` is False.
        """
        if self.schema.allow_extra_columns:
            return
        extras = self._get_extra_columns(dataframe)
        if extras:
            raise ExtraColumnsError(extras)

    def _check_datatypes(self, dataframe: pd.DataFrame) -> None:
        """Validates (and optionally coerces) each column's dtype.

        Args:
            dataframe: The DataFrame to check. Numeric coercion, when
                enabled via ``schema.coerce_numeric``, mutates this
                DataFrame in place for columns that can be safely cast.

        Raises:
            DataTypeError: If one or more columns cannot be reconciled
                with their expected dtype.
        """
        type_errors: Dict[str, str] = {}

        for column, expected_dtype in self.schema.required_columns.items():
            if expected_dtype == "any" or column not in dataframe.columns:
                continue

            actual_dtype = str(dataframe[column].dtype)
            if actual_dtype == expected_dtype:
                continue

            is_numeric_expected = expected_dtype in {
                "int64",
                "float64",
                "int32",
                "float32",
            }

            if is_numeric_expected and self.schema.coerce_numeric:
                coerced = pd.to_numeric(dataframe[column], errors="coerce")
                newly_invalid = coerced.isna() & ~dataframe[column].isna()
                if newly_invalid.any():
                    type_errors[column] = (
                        f"expected {expected_dtype}, got {actual_dtype} "
                        "(non-numeric values present)"
                    )
                else:
                    dataframe[column] = coerced.astype(expected_dtype)
                    logger.debug(
                        "Coerced column '%s' from %s to %s",
                        column,
                        actual_dtype,
                        expected_dtype,
                    )
            else:
                type_errors[column] = f"expected {expected_dtype}, got {actual_dtype}"

        if type_errors:
            raise DataTypeError(type_errors)

    def _check_duplicate_ids(self, dataframe: pd.DataFrame) -> None:
        """Ensures the ID column contains no duplicate values.

        Args:
            dataframe: The DataFrame to check.

        Raises:
            DuplicateIDError: If duplicate applicant IDs are found.
        """
        id_column = self.schema.id_column
        if id_column not in dataframe.columns:
            # Already reported by _check_missing_columns; avoid double-count.
            return

        duplicated_mask = dataframe[id_column].duplicated(keep=False)
        if duplicated_mask.any():
            duplicate_ids = (
                dataframe.loc[duplicated_mask, id_column]
                .astype(str)
                .unique()
                .tolist()
            )
            raise DuplicateIDError(duplicate_ids)


# --------------------------------------------------------------------------- #
# Convenience factory for this project's default credit model schema
# --------------------------------------------------------------------------- #
def build_default_credit_schema(
    feature_columns: Iterable[str],
    id_column: str = "applicant_id",
    numeric_dtype: str = "float64",
) -> ColumnSchema:
    """Builds the standard :class:`ColumnSchema` for the credit default model.

    Convenience factory so route handlers do not need to hand-roll a schema
    for the common case of "ID column + N numeric feature columns". Works
    equally well for single-record payloads (1 row) and batch CSV uploads
    (N rows) since :class:`CSVValidator` makes no assumption about row
    count beyond "at least one row".

    Args:
        feature_columns: Names of the model's expected feature columns.
        id_column: Name of the applicant identifier column. Defaults to
            ``"applicant_id"``.
        numeric_dtype: Expected dtype for every feature column. Defaults
            to ``"float64"``.

    Returns:
        A configured :class:`ColumnSchema` ready to pass into
        :class:`CSVValidator`.
    """
    required_columns: Dict[str, str] = {id_column: "any"}
    required_columns.update({col: numeric_dtype for col in feature_columns})
    return ColumnSchema(
        required_columns=required_columns,
        id_column=id_column,
        allow_extra_columns=False,
        coerce_numeric=True,
    )
