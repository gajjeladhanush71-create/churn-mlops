"""Data-contract validation, cleaning and profiling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .schema import (
    CATEGORY_VALUES,
    FEATURE_COLUMNS,
    ID_COLUMN,
    INTEGER_NUMERIC,
    NULLABLE_NUMERIC,
    NUMERIC_FEATURES,
    NUMERIC_RANGES,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)
from .utils import atomic_write_json, utc_now_iso


class DataValidationError(ValueError):
    """Raised when a dataset fails one or more hard validation checks."""

    def __init__(self, report: dict[str, Any]):
        self.report = report
        failures = report.get("errors", [])
        failed_names = [
            check["name"] for check in report.get("checks", []) if check.get("status") == "failed"
        ]
        detail = f": {', '.join(failed_names)}" if failed_names else ""
        super().__init__(f"Data validation failed with {len(failures)} error(s){detail}")


@dataclass
class ValidationResult:
    frame: pd.DataFrame | None
    report: dict[str, Any]


def _check(
    name: str,
    status: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "message": message,
        "details": details or {},
    }


def _numeric_profile(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce")
    valid = values.replace([np.inf, -np.inf], np.nan).dropna()
    if valid.empty:
        return {
            "count": 0,
            "missing": int(values.isna().sum()),
            "missing_rate": 1.0,
            "mean": None,
            "std": None,
            "min": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "max": None,
        }
    return {
        "count": int(valid.size),
        "missing": int(values.isna().sum()),
        "missing_rate": float(values.isna().mean()),
        "mean": float(valid.mean()),
        "std": float(valid.std(ddof=0)),
        "min": float(valid.min()),
        "p25": float(valid.quantile(0.25)),
        "p50": float(valid.quantile(0.50)),
        "p75": float(valid.quantile(0.75)),
        "max": float(valid.max()),
    }


def validate_dataset(
    frame: pd.DataFrame,
    config: Config,
    run_id: str | None = None,
    dataset_sha256: str | None = None,
) -> ValidationResult:
    """Validate ``frame`` against the churn data contract.

    Returns a ``ValidationResult`` with a report and (when hard checks passed) a
    cleaned, canonically typed frame. Hard failures are listed in
    ``report["errors"]``; callers decide whether to raise.
    """
    settings = config.raw["data"]["validation"]
    min_rows = int(settings.get("min_rows", 500))
    max_duplicate_rate = float(settings.get("max_duplicate_rate", 0.005))
    max_missing_fraction = float(settings.get("max_missing_fraction", 0.05))
    min_churn_rate = float(settings.get("min_churn_rate", 0.05))
    max_churn_rate = float(settings.get("max_churn_rate", 0.60))

    checks: list[dict[str, Any]] = []
    columns = list(frame.columns)
    present = set(columns)
    required = list(REQUIRED_COLUMNS)
    missing_columns = [c for c in required if c not in present]
    extra_columns = [c for c in columns if c not in set(required)]

    checks.append(
        _check(
            "dataset_size",
            "passed" if len(frame) >= min_rows else "failed",
            f"{len(frame)} rows (minimum {min_rows})",
            {"rows": int(len(frame)), "minimum": min_rows},
        )
    )
    checks.append(
        _check(
            "required_columns",
            "passed" if not missing_columns else "failed",
            "All required columns are present"
            if not missing_columns
            else f"Missing required columns: {missing_columns}",
            {"required": required, "missing": missing_columns, "extra": extra_columns},
        )
    )
    if extra_columns:
        checks.append(
            _check(
                "extra_columns",
                "warning",
                f"Extra columns will be ignored: {extra_columns}",
                {"columns": extra_columns},
            )
        )

    # --- ID checks ----------------------------------------------------------
    if ID_COLUMN in present:
        ids = frame[ID_COLUMN]
        null_ids = int(ids.isna().sum())
        str_ids = ids.astype("string").str.strip()
        empty_ids = int((str_ids == "").sum())
        duplicate_count = int(ids.duplicated().sum())
        duplicate_rate = duplicate_count / max(len(frame), 1)
        id_ok = null_ids == 0 and empty_ids == 0 and duplicate_rate <= max_duplicate_rate
        id_status = "passed" if id_ok else "failed"
        if id_ok and duplicate_count > 0:
            id_status = "warning"
        checks.append(
            _check(
                "customer_id_uniqueness",
                id_status,
                f"{null_ids} missing IDs, {empty_ids} empty IDs, "
                f"{duplicate_count} duplicate IDs ({duplicate_rate:.2%})",
                {
                    "null": null_ids,
                    "empty": empty_ids,
                    "duplicates": duplicate_count,
                    "duplicate_rate": duplicate_rate,
                    "max_duplicate_rate": max_duplicate_rate,
                },
            )
        )

    # --- Target checks ------------------------------------------------------
    if TARGET_COLUMN in present:
        raw_target = frame[TARGET_COLUMN]
        target_numeric = pd.to_numeric(raw_target, errors="coerce")
        invalid_target = int(
            (raw_target.notna() & (target_numeric.isna() | ~np.isfinite(target_numeric))).sum()
        )
        non_binary = int((target_numeric.notna() & ~target_numeric.isin([0, 1])).sum())
        missing_target = int(target_numeric.isna().sum())
        target_ok = invalid_target == 0 and non_binary == 0 and missing_target == 0
        checks.append(
            _check(
                "target_values",
                "passed" if target_ok else "failed",
                "Target contains only 0/1 values with no missingness"
                if target_ok
                else f"{invalid_target} non-numeric, {non_binary} non-binary, "
                f"{missing_target} missing target values",
                {
                    "invalid_numeric": invalid_target,
                    "non_binary": non_binary,
                    "missing": missing_target,
                },
            )
        )
        if target_ok:
            churn_rate = float(target_numeric.mean())
            balance_ok = min_churn_rate <= churn_rate <= max_churn_rate
            checks.append(
                _check(
                    "target_balance",
                    "passed" if balance_ok else "failed",
                    f"Positive rate {churn_rate:.2%} "
                    f"(allowed {min_churn_rate:.0%} - {max_churn_rate:.0%})",
                    {
                        "positive_rate": churn_rate,
                        "minimum": min_churn_rate,
                        "maximum": max_churn_rate,
                        "class_counts": {
                            "0": int((target_numeric == 0).sum()),
                            "1": int((target_numeric == 1).sum()),
                        },
                    },
                )
            )

    # --- Numeric feature checks --------------------------------------------
    for column in NUMERIC_FEATURES:
        if column not in present:
            continue
        raw = frame[column]
        numeric = pd.to_numeric(raw, errors="coerce")
        non_numeric = raw.notna() & numeric.isna()
        non_finite = numeric.notna() & ~np.isfinite(numeric)
        missing = numeric.isna()
        missing_rate = float(missing.mean())
        allowed_missing = max_missing_fraction if column in NULLABLE_NUMERIC else 0.0

        low, high = NUMERIC_RANGES[column]
        finite_values = numeric[~missing & ~non_finite]
        out_of_range = (finite_values < low) | (finite_values > high)
        non_integer = (
            ~np.isclose(finite_values, np.round(finite_values))
            if column in INTEGER_NUMERIC
            else pd.Series(False, index=finite_values.index)
        )
        invalid_count = int(non_numeric.sum() + non_finite.sum() + out_of_range.sum())
        non_integer_count = int(non_integer.sum())
        missing_excess = missing_rate > allowed_missing + 1e-12
        ok = invalid_count == 0 and non_integer_count == 0 and not missing_excess
        checks.append(
            _check(
                f"numeric:{column}",
                "passed" if ok else "failed",
                f"{column}: range [{low}, {high}], {missing_rate:.2%} missing, "
                f"{invalid_count} invalid, {non_integer_count} non-integer"
                + ("" if ok else f" (missing allowed <= {allowed_missing:.1%})"),
                {
                    "column": column,
                    "allowed_range": [low, high],
                    "missing": int(missing.sum()),
                    "missing_rate": missing_rate,
                    "allowed_missing_rate": allowed_missing,
                    "non_numeric": int(non_numeric.sum()),
                    "non_finite": int(non_finite.sum()),
                    "out_of_range": int(out_of_range.sum()),
                    "non_integer": non_integer_count,
                    "min": float(finite_values.min()) if not finite_values.empty else None,
                    "max": float(finite_values.max()) if not finite_values.empty else None,
                },
            )
        )

    # --- Categorical feature checks ----------------------------------------
    for column in CATEGORY_VALUES:
        if column not in present:
            continue
        raw = frame[column]
        missing = raw.isna()
        non_null = raw[~missing].astype(str)
        allowed = CATEGORY_VALUES[column]
        unknown = sorted(set(non_null.unique()) - set(allowed))
        unknown_count = int((~non_null.isin(allowed)).sum())
        ok = int(missing.sum()) == 0 and unknown_count == 0
        unknown_text = f" {unknown}" if unknown else ""
        checks.append(
            _check(
                f"categorical:{column}",
                "passed" if ok else "failed",
                f"{column}: {int(missing.sum())} missing, {unknown_count} unknown"
                f"{unknown_text} (allowed: {', '.join(allowed)})",
                {
                    "column": column,
                    "allowed_values": allowed,
                    "missing": int(missing.sum()),
                    "unknown_values": unknown,
                    "unknown_count": unknown_count,
                },
            )
        )

    errors = [c["message"] for c in checks if c["status"] == "failed"]
    warnings = [c["message"] for c in checks if c["status"] == "warning"]
    passed = not errors

    cleaned: pd.DataFrame | None = None
    summary: dict[str, Any] = {
        "rows_in": int(len(frame)),
        "columns_in": int(len(columns)),
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
    }
    if passed:
        cleaned = frame.loc[:, required].copy()
        cleaned[ID_COLUMN] = cleaned[ID_COLUMN].astype(str).str.strip()
        cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN], keep="last").reset_index(drop=True)
        cleaned[TARGET_COLUMN] = (
            pd.to_numeric(cleaned[TARGET_COLUMN], errors="raise").astype(int)
        )
        for column in NUMERIC_FEATURES:
            values = pd.to_numeric(cleaned[column], errors="raise").astype(float)
            if column in INTEGER_NUMERIC:
                cleaned[column] = values.astype(int)
            else:
                cleaned[column] = values
        for column in CATEGORY_VALUES:
            cleaned[column] = cleaned[column].astype(str)
        summary.update(
            {
                "rows_after_cleaning": int(len(cleaned)),
                "rows_dropped_as_duplicates": int(len(frame) - len(cleaned)),
                "target_rate": float(cleaned[TARGET_COLUMN].mean()),
                "class_counts": {
                    str(k): int(v)
                    for k, v in cleaned[TARGET_COLUMN].value_counts().sort_index().items()
                },
                "missing_by_column": {
                    column: int(cleaned[column].isna().sum())
                    for column in FEATURE_COLUMNS
                    if int(cleaned[column].isna().sum()) > 0
                },
                "numeric_profile": {
                    column: _numeric_profile(cleaned[column]) for column in NUMERIC_FEATURES
                },
                "categorical_profile": {
                    column: {
                        str(k): int(v) for k, v in cleaned[column].value_counts().items()
                    }
                    for column in CATEGORY_VALUES
                },
            }
        )

    report: dict[str, Any] = {
        "report_type": "data_validation",
        "generated_at": utc_now_iso(),
        "run_id": run_id,
        "dataset_sha256": dataset_sha256,
        "passed": passed,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
    }
    return ValidationResult(frame=cleaned if passed else None, report=report)


def save_validation_report(report: dict[str, Any], path: str | Path) -> Path:
    return atomic_write_json(path, report)


def require_valid(result: ValidationResult) -> pd.DataFrame:
    """Return the cleaned frame or raise ``DataValidationError``."""
    if not result.report["passed"] or result.frame is None:
        raise DataValidationError(result.report)
    return result.frame


def validate_features_for_inference(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a feature-only inference frame and return canonical dtypes.

    Unlike batch training validation, missing values are allowed only for the
    nullable numeric features, and every other contract violation is rejected.
    Extra columns (for example ``customer_id``) are ignored by the caller.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Input is missing required feature columns: {missing}")
    if len(frame) == 0:
        return frame.loc[:, FEATURE_COLUMNS].copy()

    cleaned = frame.loc[:, FEATURE_COLUMNS].copy()
    problems: list[str] = []
    for column in NUMERIC_FEATURES:
        raw = cleaned[column]
        numeric = pd.to_numeric(raw, errors="coerce")
        non_numeric = raw.notna() & numeric.isna()
        if non_numeric.any():
            problems.append(f"{column}: {int(non_numeric.sum())} non-numeric value(s)")
        non_finite = numeric.notna() & ~np.isfinite(numeric)
        if non_finite.any():
            problems.append(f"{column}: {int(non_finite.sum())} non-finite value(s)")
        missing_mask = numeric.isna()
        if column not in NULLABLE_NUMERIC and missing_mask.any():
            problems.append(f"{column}: missing values are not allowed")
        low, high = NUMERIC_RANGES[column]
        finite = numeric[~missing_mask & ~non_finite]
        out_of_range = finite[(finite < low) | (finite > high)]
        if not out_of_range.empty:
            problems.append(
                f"{column}: {len(out_of_range)} value(s) outside [{low}, {high}]"
            )
        if column in INTEGER_NUMERIC:
            non_integer = finite[~np.isclose(finite, np.round(finite))]
            if not non_integer.empty:
                problems.append(f"{column}: {len(non_integer)} non-integer value(s)")
        cleaned[column] = numeric.astype(float)
    for column, allowed in CATEGORY_VALUES.items():
        raw = cleaned[column]
        if raw.isna().any():
            problems.append(f"{column}: missing values are not allowed")
        non_null = raw.dropna().astype(str)
        unknown = sorted(set(non_null.unique()) - set(allowed))
        if unknown:
            problems.append(f"{column}: unknown value(s) {unknown}; allowed: {allowed}")
        cleaned[column] = raw.astype(str)
    if problems:
        raise ValueError("Invalid inference input: " + "; ".join(problems))
    return cleaned.reset_index(drop=True)
