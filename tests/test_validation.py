import json

import numpy as np
import pandas as pd
import pytest

from churn_mlops.data import generate_churn_data
from churn_mlops.schema import FEATURE_COLUMNS, REQUIRED_COLUMNS, TARGET_COLUMN
from churn_mlops.utils import read_json, utc_now_iso
from churn_mlops.validation import (
    DataValidationError,
    require_valid,
    save_validation_report,
    validate_dataset,
    validate_features_for_inference,
)


def _valid_frame(rows: int = 400) -> pd.DataFrame:
    return generate_churn_data(n_rows=rows, seed=3)


def _check_status(report, name):
    for check in report["checks"]:
        if check["name"] == name:
            return check["status"]
    raise AssertionError(f"Check not found: {name}")


def test_validation_passes_and_returns_canonical_frame(test_config):
    raw = _valid_frame()
    result = validate_dataset(raw, test_config, run_id="test-run", dataset_sha256="abc123")
    report = result.report

    assert report["passed"] is True
    assert report["errors"] == []
    assert report["run_id"] == "test-run"
    assert report["dataset_sha256"] == "abc123"
    assert _check_status(report, "dataset_size") == "passed"
    assert _check_status(report, "required_columns") == "passed"
    assert _check_status(report, "target_balance") == "passed"
    assert report["summary"]["rows_in"] == 400
    assert report["summary"]["rows_after_cleaning"] == 400
    assert set(report["summary"]["numeric_profile"]) == {
        "age",
        "tenure_months",
        "monthly_spend",
        "avg_monthly_usage_hours",
        "support_tickets",
        "late_payments",
        "num_products",
        "satisfaction_score",
        "last_login_days",
    }

    clean = require_valid(result)
    assert list(clean.columns) == REQUIRED_COLUMNS
    assert clean["tenure_months"].dtype.kind in "iu"
    assert clean[TARGET_COLUMN].dtype.kind in "iu"
    # Serialisable as strict JSON.
    json.dumps(report, allow_nan=False)


def test_extra_columns_produce_warning_and_are_dropped(test_config):
    raw = _valid_frame()
    raw["unexpected_note"] = "ignore me"
    result = validate_dataset(raw, test_config)
    assert result.report["passed"] is True
    assert any("Extra columns" in w for w in result.report["warnings"])
    assert "unexpected_note" not in require_valid(result).columns


def test_duplicate_ids_above_tolerance_fail_and_small_tolerance_is_cleaned(tmp_path, test_config):
    raw = _valid_frame(rows=600)
    # 2 duplicates / ~602 => 0.33%, under the 0.5% tolerance: cleaned with a warning.
    small = pd.concat([raw, raw.iloc[[0, 1]]], ignore_index=True)
    result = validate_dataset(small, test_config)
    assert result.report["passed"] is True
    assert _check_status(result.report, "customer_id_uniqueness") == "warning"
    assert result.report["summary"]["rows_dropped_as_duplicates"] == 2
    assert len(require_valid(result)) == 600

    # 30 duplicates far exceed the tolerance: hard failure.
    large = pd.concat([raw, raw.iloc[:30]], ignore_index=True)
    failed = validate_dataset(large, test_config)
    assert failed.report["passed"] is False
    assert failed.frame is None
    assert _check_status(failed.report, "customer_id_uniqueness") == "failed"
    with pytest.raises(DataValidationError):
        require_valid(failed)
    assert not (tmp_path / "unused").exists()


def test_invalid_rows_fail_with_specific_errors(test_config):
    raw = _valid_frame(rows=300)
    raw.loc[0, "contract_type"] = "weekly"
    raw["tenure_months"] = raw["tenure_months"].astype(float)
    raw["late_payments"] = raw["late_payments"].astype(float)
    raw.loc[1, "tenure_months"] = -4
    raw.loc[2, "late_payments"] = 2.5
    raw.loc[3, TARGET_COLUMN] = 2
    raw["age"] = np.nan
    result = validate_dataset(raw, test_config)
    report = result.report

    assert report["passed"] is False
    assert result.frame is None
    assert _check_status(report, "categorical:contract_type") == "failed"
    assert _check_status(report, "numeric:tenure_months") == "failed"
    assert _check_status(report, "numeric:late_payments") == "failed"
    assert _check_status(report, "target_values") == "failed"
    assert _check_status(report, "numeric:age") == "failed"
    assert len(report["errors"]) >= 5
    assert any("weekly" in error for error in report["errors"])


def test_missing_required_column_fails_gracefully(test_config):
    raw = _valid_frame().drop(columns=["monthly_spend", "contract_type"])
    result = validate_dataset(raw, test_config)
    assert result.report["passed"] is False
    assert _check_status(result.report, "required_columns") == "failed"
    details = next(
        c["details"] for c in result.report["checks"] if c["name"] == "required_columns"
    )
    assert details["missing"] == ["monthly_spend", "contract_type"]


def test_missing_optional_values_within_limit_pass_and_excess_fails(test_config):
    raw = _valid_frame(rows=400)
    raw["satisfaction_score"] = raw["satisfaction_score"].fillna(3.0)
    raw.loc[0:2, "satisfaction_score"] = np.nan  # 3/400 = 0.75% <= 5%
    ok = validate_dataset(raw, test_config)
    assert ok.report["passed"] is True
    assert require_valid(ok)["satisfaction_score"].isna().sum() == 3

    too_many = raw.copy()
    too_many.loc[0:25, "satisfaction_score"] = np.nan  # 26/400 = 6.5% > 5%
    failed = validate_dataset(too_many, test_config)
    assert failed.report["passed"] is False
    assert _check_status(failed.report, "numeric:satisfaction_score") == "failed"


def test_save_validation_report_writes_json(tmp_path, test_config):
    result = validate_dataset(_valid_frame(), test_config, run_id="save-test")
    path = save_validation_report(result.report, tmp_path / "reports" / "validation.json")
    assert path.is_file()
    loaded = read_json(path)
    assert loaded["passed"] is True
    assert loaded["run_id"] == "save-test"


def test_validate_features_for_inference():
    row = generate_churn_data(n_rows=1, seed=4).iloc[0].to_dict()
    features = {column: row[column] for column in FEATURE_COLUMNS}
    features["age"] = None  # nullable
    features["satisfaction_score"] = float("nan")  # nullable and imputed
    extra = pd.DataFrame([dict(features, customer_id="X-1", note="ignored")])
    clean = validate_features_for_inference(extra)
    assert list(clean.columns) == FEATURE_COLUMNS
    assert np.isnan(clean.loc[0, "age"])
    assert np.isnan(clean.loc[0, "satisfaction_score"])

    missing_required = pd.DataFrame([features]).drop(columns=["tenure_months"])
    with pytest.raises(ValueError, match="missing required feature columns"):
        validate_features_for_inference(missing_required)

    bad = pd.DataFrame([features])
    bad.loc[0, "contract_type"] = "weekly"
    with pytest.raises(ValueError, match="unknown value"):
        validate_features_for_inference(bad)

    bad = pd.DataFrame([features])
    bad.loc[0, "support_tickets"] = np.nan
    with pytest.raises(ValueError, match="missing values are not allowed"):
        validate_features_for_inference(bad)

    bad = pd.DataFrame([features])
    bad.loc[0, "age"] = 10
    with pytest.raises(ValueError, match="outside"):
        validate_features_for_inference(bad)

    bad = pd.DataFrame([{**features, "last_login_days": "not-a-number"}])
    with pytest.raises(ValueError, match="non-numeric"):
        validate_features_for_inference(bad)
