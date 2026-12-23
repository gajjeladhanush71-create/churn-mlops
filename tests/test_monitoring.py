import json

import numpy as np
import pandas as pd
import pytest

from churn_mlops.data import generate_churn_data
from churn_mlops.inference import ModelService
from churn_mlops.monitoring import (
    MonitoringError,
    run_monitoring,
    save_monitoring_report,
)
from churn_mlops.profiles import (
    EDGE_MAX,
    EDGE_MIN,
    bin_proportions,
    make_bin_edges,
    psi_from_proportions,
    psi_status,
)
from churn_mlops.utils import read_json


def test_bin_proportions_and_psi_math():
    edges = [EDGE_MIN, 2.0, EDGE_MAX]
    props = bin_proportions([1, 2, 3], edges)
    assert props.tolist() == pytest.approx([1 / 3, 2 / 3])

    assert bin_proportions([], edges).tolist() == [0.0, 0.0]
    assert bin_proportions([np.nan, 2.0], edges).tolist() == pytest.approx([0.0, 1.0])

    assert psi_from_proportions([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-12)
    psi_shifted = psi_from_proportions([0.5, 0.5], [0.9, 0.1])
    expected = 0.4 * np.log(0.9 / 0.5) - 0.4 * np.log(0.1 / 0.5)
    assert psi_shifted == pytest.approx(float(expected), abs=1e-9)
    assert psi_shifted > 0.5

    assert psi_status(0.05, 0.1, 0.25) == "stable"
    assert psi_status(0.15, 0.1, 0.25) == "moderate"
    assert psi_status(0.30, 0.1, 0.25) == "significant"


def test_make_bin_edges_is_json_safe_and_handles_constants():
    edges = make_bin_edges([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n_bins=5)
    assert edges[0] == EDGE_MIN
    assert edges[-1] == EDGE_MAX
    assert edges == sorted(edges)
    json.dumps(edges, allow_nan=False)

    constant = make_bin_edges([7.0] * 20, n_bins=10)
    assert constant[0] == EDGE_MIN
    assert constant[-1] == EDGE_MAX
    assert constant[1] < 7.0 < constant[2]
    props = bin_proportions([7.0, 7.0, 7.0], constant)
    assert props[1] == pytest.approx(1.0)
    # Values far below the constant reference land in a different bin.
    shifted_props = bin_proportions([1.0, 1.0, 1.0], constant)
    assert shifted_props[0] == pytest.approx(1.0)


def test_monitoring_in_distribution_vs_severe_drift(trained_copy):
    config = trained_copy["config"]
    stable_batch = generate_churn_data(n_rows=2500, seed=555, drift_weight=0.0)
    stable_report = run_monitoring(config, data_frame=stable_batch, source_name="pytest_stable")

    assert stable_report["report_type"] == "monitoring"
    assert stable_report["source"]["rows"] == 2500
    assert stable_report["current"]["labeled_rows"] == 2500
    assert len(stable_report["features"]) == 14
    assert stable_report["features"] == sorted(
        stable_report["features"], key=lambda item: item["psi"], reverse=True
    )
    assert stable_report["summary"]["prediction_drift"]["drifted"] is False
    assert stable_report["summary"]["prediction_drift"]["status"] == "stable"
    assert stable_report["summary"]["performance"] is not None
    assert stable_report["summary"]["performance"]["rows"] == 2500
    assert stable_report["summary"]["triggers"]["feature_drift"] is False
    assert stable_report["summary"]["triggers"]["performance_drop"] is False
    assert stable_report["retrain_recommended"] is False
    assert stable_report["reasons"] == []

    drifted_batch = generate_churn_data(n_rows=1500, seed=556, drift_weight=1.0)
    drift_report = run_monitoring(config, data_frame=drifted_batch, source_name="pytest_drift")
    summary = drift_report["summary"]

    assert summary["triggers"]["feature_drift"] is True
    assert summary["triggers"]["prediction_drift"] is True
    assert drift_report["retrain_recommended"] is True
    assert summary["drifted_feature_count"] >= 4
    assert summary["feature_drift_share"] >= 0.30
    assert {"satisfaction_score", "tenure_months", "support_tickets"} <= set(
        summary["drifted_features"]
    )
    drifted = {item["feature"]: item for item in drift_report["features"]}
    assert drifted["satisfaction_score"]["status"] == "significant"
    assert drifted["satisfaction_score"]["psi"] > 0.25
    assert drift_report["current"]["predicted_churn_rate"] > 0.85
    assert drift_report["current"]["predicted_churn_rate"] > (
        stable_report["current"]["predicted_churn_rate"] + 0.3
    )
    assert len(summary["reasons"]) >= 2
    assert all(isinstance(reason, str) and reason for reason in summary["reasons"])

    archive = save_monitoring_report(config, drift_report)
    assert archive.is_file()
    latest = read_json(config.path_of("paths.reports") / "monitoring_report.json")
    assert latest["report_id"] == drift_report["report_id"]
    assert latest["retrain_recommended"] is True


def test_monitoring_uses_prediction_log_and_needs_data(trained_copy):
    config = trained_copy["config"]
    with pytest.raises(MonitoringError, match="Prediction log is empty"):
        run_monitoring(config)

    service = ModelService(config)
    frame = generate_churn_data(n_rows=300, seed=707, drift_weight=0.0)
    service.predict_with_logging(frame, source="pytest", request_id="req-monitor-1")
    report = run_monitoring(config)

    assert report["source"]["type"] == "prediction_log"
    assert report["source"]["rows"] == 300
    assert report["source"]["requests"] == 1
    assert report["current"]["rows"] == 300
    assert report["current"]["labeled_rows"] == 300
    assert report["summary"]["performance"] is not None
    assert report["summary"]["performance"]["rows"] == 300
    assert report["model"]["version"] == service.registry.get_production()["version"]
    assert 0.0 <= report["summary"]["feature_drift_share"] <= 1.0


def test_monitoring_unlabeled_batch_skips_performance(trained_copy):
    config = trained_copy["config"]
    frame = generate_churn_data(n_rows=120, seed=808).drop(columns=["churned"])
    report = run_monitoring(config, data_frame=frame, source_name="pytest_unlabeled")
    assert report["current"]["labeled_rows"] == 0
    assert report["current"]["actual_churn_rate"] is None
    assert report["summary"]["performance"] is None
    assert report["summary"]["triggers"]["performance_drop"] is False
