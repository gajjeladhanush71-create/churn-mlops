import json
from pathlib import Path

import pandas as pd

from churn_mlops import cli
from churn_mlops.data import generate_churn_data
from churn_mlops.pipeline import run_pipeline
from churn_mlops.registry import ModelRegistry
from churn_mlops.utils import read_json


def test_pipeline_end_to_end_promotion_and_tie_does_not_promote(tmp_path, config_factory):
    config = config_factory(tmp_path / "proj")
    root = config.root

    first = run_pipeline(config=config)
    assert first.status == "succeeded", first.error
    assert first.manifest["error"] is None
    assert [stage["name"] for stage in first.manifest["stages"]] == [
        "ingest",
        "validate",
        "train_evaluate",
        "register",
    ]
    assert all(stage["status"] == "passed" for stage in first.manifest["stages"])
    assert first.manifest_path.is_file()
    assert read_json(root / "artifacts" / "pipeline_runs" / "latest.json")["run_id"] == first.run_id

    summary = first.manifest["summary"]
    assert summary["candidate_version"] == "v1"
    assert summary["candidate_stage"] == "production"
    assert summary["promoted"] is True
    assert summary["production_version_before"] is None
    assert summary["production_version_after"] == "v1"
    assert summary["quality_gates_passed"] is True
    assert summary["selected_model"] in {"logistic_regression", "hist_gradient_boosting"}
    assert summary["test_metrics"]["roc_auc"] >= 0.55
    assert summary["test_metrics"]["f1"] >= 0.30
    assert 0.20 <= summary["threshold"] <= 0.80
    dataset_id = summary["dataset_id"]
    assert dataset_id.startswith("churn-")

    # Data lineage artifacts.
    raw_manifest = read_json(root / "data" / "raw" / "manifest.json")
    assert raw_manifest["rows"] == 1600
    assert raw_manifest["sha256"] == summary["dataset_sha256"]
    assert (root / raw_manifest["snapshot_path"]).is_file()
    validated_manifest = read_json(root / "data" / "validated" / "manifest.json")
    assert validated_manifest["rows"] == 1600
    assert validated_manifest["raw_sha256"] == raw_manifest["sha256"]
    clean = pd.read_csv(root / "data" / "validated" / "churn.csv")
    assert len(clean) == 1600
    assert clean["customer_id"].is_unique

    # Reports, plots and model card.
    reports = root / "artifacts" / "reports"
    validation_report = read_json(reports / "validation_report.json")
    assert validation_report["passed"] is True
    evaluation = read_json(reports / "evaluation.json")
    assert evaluation["run_id"] == first.run_id
    assert evaluation["quality_gates"]["passed"] is True
    assert len(evaluation["candidates"]) == 2
    assert evaluation["artifacts"]["model"] == "model.joblib"
    assert len(evaluation["artifacts"]["plots"]) == 5
    assert len({c["model_name"] for c in evaluation["candidates"]}) == 2
    staging = root / "artifacts" / "staging" / first.run_id
    for plot_name in (
        "roc_curve.png",
        "precision_recall_curve.png",
        "confusion_matrix.png",
        "feature_importance.png",
        "calibration_curve.png",
    ):
        assert (staging / "plots" / plot_name).is_file()
        assert (staging / "plots" / plot_name).stat().st_size > 1000
    model_card = (reports / "model_card.md").read_text(encoding="utf-8")
    assert "Model Card" in model_card
    assert "`v1`" in model_card
    assert "Quality gates" in model_card
    assert "Holdout test performance" in model_card

    # Registry and tracking.
    registry = ModelRegistry(config)
    production = registry.get_production()
    assert production["version"] == "v1"
    assert production["stage"] == "production"
    assert production["promotion"]["promoted"] is True
    assert production["metrics"]["test"]["roc_auc"] == summary["test_metrics"]["roc_auc"]
    assert registry.artifact_path(production).is_file()
    assert registry.artifact_path(production, "model_card").is_file()
    assert registry.artifact_path(production, "reference_profile").is_file()
    tracking_runs = list((root / "mlruns").glob("*.json"))
    # Two candidate runs + one final champion run.
    assert len(tracking_runs) == 3
    final_runs = [
        read_json(path)
        for path in tracking_runs
        if read_json(path).get("run_type") == "training_final"
    ]
    assert len(final_runs) == 1
    assert final_runs[0]["metrics"]["test_roc_auc"] == summary["test_metrics"]["roc_auc"]

    # An identical rerun passes the gates but ties the champion and is not promoted.
    second = run_pipeline(config=config)
    assert second.status == "succeeded", second.error
    second_summary = second.manifest["summary"]
    assert second_summary["candidate_version"] == "v2"
    assert second_summary["candidate_stage"] == "candidate"
    assert second_summary["promoted"] is False
    assert second_summary["production_version_before"] == "v1"
    assert second_summary["production_version_after"] == "v1"
    assert second_summary["test_metrics"]["roc_auc"] == summary["test_metrics"]["roc_auc"]
    assert "did not beat champion v1" in second_summary["promotion_reason"]
    assert second_summary["dataset_sha256"] == summary["dataset_sha256"]
    assert len(list((root / "data" / "raw" / "snapshots").glob("*.csv"))) == 1

    assert registry.get_production()["version"] == "v1"
    assert registry.get("v1")["stage"] == "production"
    assert registry.get("v2")["stage"] == "candidate"
    assert len(registry.list_models()) == 2


def test_pipeline_rejects_candidate_when_quality_gates_fail(tmp_path, config_factory):
    config = config_factory(tmp_path / "proj")
    config.raw["quality_gates"]["min_roc_auc"] = 0.999
    result = run_pipeline(config=config)

    assert result.status == "succeeded", result.error
    summary = result.manifest["summary"]
    assert summary["quality_gates_passed"] is False
    assert summary["candidate_version"] == "v1"
    assert summary["candidate_stage"] == "rejected"
    assert summary["promoted"] is False
    assert summary["production_version_after"] is None
    assert "Quality gates failed" in summary["promotion_reason"]

    registry = ModelRegistry(config)
    assert registry.get_production() is None
    record = registry.get("v1")
    assert record["stage"] == "rejected"
    failed = [gate["name"] for gate in record["quality_gates"]["gates"] if not gate["passed"]]
    assert "roc_auc" in failed


def test_pipeline_validation_failure_is_recorded_and_no_model_is_registered(
    tmp_path, config_factory
):
    config = config_factory(tmp_path / "proj")
    bad = generate_churn_data(n_rows=500, seed=17)
    bad.loc[0, "contract_type"] = "weekly"
    bad_path = tmp_path / "bad_batch.csv"
    bad.to_csv(bad_path, index=False)

    result = run_pipeline(config=config, input_path=bad_path)

    assert result.status == "failed"
    assert "DataValidationError" in (result.error or "")
    assert [stage["name"] for stage in result.manifest["stages"]] == ["ingest", "validate"]
    assert result.manifest["stages"][0]["status"] == "passed"
    assert result.manifest["stages"][1]["status"] == "failed"
    assert "categorical:contract_type" in result.manifest["stages"][1]["error"]
    assert result.manifest_path.is_file()
    latest = read_json(config.path_of("paths.pipeline_runs") / "latest.json")
    assert latest["status"] == "failed"
    assert latest["error"] == result.error

    report = read_json(config.output_dir("reports") / "validation_report.json")
    assert report["passed"] is False
    assert any("weekly" in error for error in report["errors"])
    assert not (config.output_dir("reports") / "evaluation.json").exists()
    assert not (config.path_of("registry.dir") / "registry.json").exists()
    assert not (config.path_of("paths.tracking")).exists() or not list(
        config.path_of("paths.tracking").glob("*.json")
    )


def test_cli_monitor_auto_retrain_runs_pipeline_from_labeled_drift_batch(
    trained_copy, capsys
):
    config = trained_copy["config"]
    batch = generate_churn_data(n_rows=500, seed=99, drift_weight=1.0, id_prefix="DRF")
    batch_path = config.output_dir("incoming") / "churn_drift_batch.csv"
    batch.to_csv(batch_path, index=False)

    exit_code = cli.main(
        [
            "--config",
            str(config.source_path),
            "monitor",
            "--input",
            str(batch_path),
            "--auto-retrain",
        ]
    )
    output = capsys.readouterr().out

    assert exit_code == 0, output
    assert "Retrain recommended: YES" in output
    assert "Auto-retrain triggered" in output
    assert "Retrain pipeline:" in output
    assert "SUCCEEDED" in output

    report = read_json(config.output_dir("reports") / "monitoring_report.json")
    assert report["retrain_recommended"] is True
    latest_run = read_json(config.path_of("paths.pipeline_runs") / "latest.json")
    assert latest_run["status"] == "succeeded"
    assert [stage["name"] for stage in latest_run["stages"]] == [
        "ingest",
        "validate",
        "train_evaluate",
        "register",
    ]
    registry = ModelRegistry(config)
    models = registry.list_models()
    assert len(models) == 2
    production = registry.get_production()
    assert production["version"] in {"v1", "v2"}
    assert latest_run["summary"]["dataset_id"].startswith("churn-")
    combined = pd.read_csv(config.output_dir("incoming") / "retrain_combined.csv")
    assert len(combined) == 2100
    assert combined["customer_id"].is_unique
