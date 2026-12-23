from __future__ import annotations

import builtins
from pathlib import Path

import pandas as pd
import pytest

from churn_mlops import cli
from churn_mlops.maintenance import (
    SCOPES,
    ResetError,
    collect_project_inventory,
    reset_project,
)
from churn_mlops.prediction_log import append_prediction_log, summarize_prediction_log
from churn_mlops.registry import ModelRegistry
from churn_mlops.tracking import LocalTracker

GENERATED_DIRS = ("data", "models", "mlruns", "monitoring", "artifacts")


def _add_prediction(config) -> None:
    features = pd.DataFrame(
        [
            {
                "age": 34,
                "tenure_months": 8,
                "monthly_spend": 89.5,
                "avg_monthly_usage_hours": 27.4,
                "support_tickets": 2,
                "late_payments": 1,
                "contract_type": "month_to_month",
                "payment_method": "electronic_check",
                "internet_service": "fiber_optic",
                "has_tech_support": "No",
                "is_autopay": "No",
                "num_products": 1,
                "satisfaction_score": 2.0,
                "last_login_days": 21,
            }
        ]
    )
    predictions = pd.DataFrame(
        [
            {
                "churn_probability": 0.61,
                "churn_prediction": 1,
                "risk_band": "high",
                "threshold": 0.37,
                "predicted_at": "2026-01-01T00:00:00+00:00",
            }
        ]
    )
    append_prediction_log(
        config,
        features,
        predictions=predictions,
        request_id="req-test",
        source="test",
        model_version="v1",
    )


def test_inventory_lists_generated_locations_without_creating_them(test_config):
    inventory = collect_project_inventory(test_config)

    assert [row["key"] for row in inventory] == [
        "raw",
        "validated",
        "incoming",
        "models",
        "tracking",
        "monitoring",
        "artifacts",
    ]
    assert [row["path"] for row in inventory] == [
        "data/raw",
        "data/validated",
        "data/incoming",
        "models",
        "mlruns",
        "monitoring",
        "artifacts",
    ]
    assert [row["in_data_scope"] for row in inventory] == [
        True,
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert all(row["exists"] is False and row["files"] == 0 for row in inventory)
    for name in GENERATED_DIRS:
        assert not (test_config.root / name).exists()


def test_full_reset_removes_generated_state_and_keeps_project_files(trained_copy):
    config = trained_copy["config"]
    root = trained_copy["root"]
    _add_prediction(config)
    (root / "README.md").write_text("# keep me\n", encoding="utf-8")
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "keep.py").write_text("print('keep')\n", encoding="utf-8")

    result = reset_project(config, scope="full")

    assert result["scope"] == "full"
    assert result["dry_run"] is False
    assert result["freed_bytes"] > 0
    assert set(result["removed"]) >= {
        "data/raw",
        "data/validated",
        "data/incoming",
        "models",
        "mlruns",
        "monitoring",
        "artifacts",
    }
    assert "data" in result["cleaned_directories"]
    for name in GENERATED_DIRS:
        assert not (root / name).exists(), f"{name} should have been removed"
    assert (root / "config" / "config.yaml").is_file()
    assert (root / "README.md").read_text(encoding="utf-8") == "# keep me\n"
    assert (root / "src" / "keep.py").is_file()

    inventory = collect_project_inventory(config)
    assert all(row["exists"] is False for row in inventory)


def test_data_scope_reset_removes_only_data_directories(trained_copy):
    config = trained_copy["config"]
    root = trained_copy["root"]
    _add_prediction(config)

    result = reset_project(config, scope="data")

    assert result["scope"] == "data"
    assert set(result["removed"]) == {"data/raw", "data/validated", "data/incoming"}
    assert not (root / "data").exists()
    assert "data" in result["cleaned_directories"]
    for name in ("models", "mlruns", "monitoring", "artifacts"):
        assert (root / name).exists(), f"{name} should be kept by the data scope"
    assert (root / "models" / "registry.json").is_file()
    assert (root / "config" / "config.yaml").is_file()


def test_reset_dry_run_changes_nothing(trained_copy):
    config = trained_copy["config"]
    root = trained_copy["root"]
    _add_prediction(config)
    log_before = (root / "monitoring" / "predictions.jsonl").read_text(encoding="utf-8")

    plan = reset_project(config, scope="full", dry_run=True)

    assert plan["dry_run"] is True
    assert plan["freed_bytes"] == 0
    assert plan["removed"] == []
    targets = {target["path"]: target for target in plan["targets"]}
    assert set(targets) == {
        "data/raw",
        "data/validated",
        "data/incoming",
        "models",
        "mlruns",
        "monitoring",
        "artifacts",
    }
    for path in ("data/raw", "data/validated", "models", "mlruns", "monitoring", "artifacts"):
        assert targets[path]["exists"] and targets[path]["files"] > 0, path
    if targets["data/incoming"]["exists"]:
        # Trained projects can contain an empty incoming folder; it is still cleaned.
        assert targets["data/incoming"]["files"] == 0
    for name in GENERATED_DIRS:
        assert (root / name).exists()
    assert (
        (root / "monitoring" / "predictions.jsonl").read_text(encoding="utf-8") == log_before
    )


def test_reset_rejects_unknown_scope_and_unsafe_targets(trained_copy, tmp_path):
    config = trained_copy["config"]
    root = trained_copy["root"]

    with pytest.raises(ResetError, match="Unknown reset scope"):
        reset_project(config, scope="everything")
    assert SCOPES == ("full", "data")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("do not delete", encoding="utf-8")

    original_monitoring = config.raw["paths"]["monitoring"]
    config.raw["paths"]["monitoring"] = str(outside)
    try:
        with pytest.raises(ResetError, match="not inside the project root"):
            reset_project(config, scope="full")
        # Validation happens before deletion, so nothing was touched.
        assert (outside / "keep.txt").is_file()
        assert (root / "data").exists()
        assert (root / "models" / "registry.json").is_file()
    finally:
        config.raw["paths"]["monitoring"] = original_monitoring

    original_artifacts = config.raw["paths"]["artifacts"]
    config.raw["paths"]["artifacts"] = "."
    try:
        with pytest.raises(ResetError, match="not inside the project root"):
            reset_project(config, scope="full")
        assert (root / "config" / "config.yaml").is_file()
        assert (root / "models" / "registry.json").is_file()
    finally:
        config.raw["paths"]["artifacts"] = original_artifacts


def test_read_helpers_do_not_recreate_directories_after_reset(trained_copy):
    config = trained_copy["config"]
    root = trained_copy["root"]

    reset_project(config, scope="full")

    registry = ModelRegistry(config)
    assert registry.get_production() is None
    assert registry.list_models() == []
    tracker = LocalTracker(config.path_of("paths.tracking"))
    assert tracker.list_runs() == []
    assert tracker.summary_rows() == []
    summary = summarize_prediction_log(config)
    assert summary["total_predictions"] == 0
    inventory = collect_project_inventory(config)
    assert all(row["exists"] is False for row in inventory)

    for name in GENERATED_DIRS:
        assert not (root / name).exists(), f"reading state recreated {name}"


def test_cli_reset_dry_run_prompt_and_confirmation(trained_copy, capsys, monkeypatch):
    config_path = trained_copy["config_path"]
    root = trained_copy["root"]

    assert cli.main(["--config", str(config_path), "reset", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "Dry run" in output and "would remove" in output
    assert (root / "models" / "registry.json").is_file()
    assert (root / "data").exists()

    monkeypatch.setattr(builtins, "input", lambda _prompt: "no")
    assert cli.main(["--config", str(config_path), "reset"]) == 1
    output = capsys.readouterr().out
    assert "Aborted" in output
    assert (root / "models" / "registry.json").is_file()
    assert (root / "data").exists()

    monkeypatch.setattr(builtins, "input", lambda _prompt: "reset")
    assert cli.main(["--config", str(config_path), "reset"]) == 0
    output = capsys.readouterr().out
    assert "Reset complete" in output
    assert "removed models" in output
    for name in GENERATED_DIRS:
        assert not (root / name).exists()
    assert config_path.is_file()

    # A second reset is a harmless no-op.
    assert cli.main(["--config", str(config_path), "reset", "--yes"]) == 0
    output = capsys.readouterr().out
    assert "Nothing to reset" in output
