"""End-to-end pipeline orchestration with a persistent run manifest."""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .config import Config, load_config
from .data import build_retrain_dataset, write_synthetic_dataset
from .modeling import train_and_evaluate
from .registry import ModelRegistry
from .utils import (
    atomic_write_json,
    display_path,
    new_run_id,
    read_json,
    sha256_file,
    utc_now_iso,
)
from .validation import (
    DataValidationError,
    require_valid,
    save_validation_report,
    validate_dataset,
)


@dataclass
class PipelineResult:
    run_id: str
    status: str
    manifest: dict[str, Any]
    manifest_path: Path
    error: str | None = None


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def run_pipeline(
    config_path: str | os.PathLike[str] | None = None,
    *,
    config: Config | None = None,
    input_path: str | os.PathLike[str] | None = None,
    regenerate_data: bool = False,
) -> PipelineResult:
    """Run ingest -> validate -> train/evaluate -> register.

    Stage failures are captured in the returned result and persisted in the run
    manifest instead of raising, so orchestration and CLI callers can inspect
    the failed stage. Configuration errors still raise.
    """
    if config is None:
        config = load_config(config_path)
    if input_path is not None and regenerate_data:
        raise ValueError("input_path and regenerate_data cannot be used together")

    reports_dir = config.output_dir("reports")
    staging_root = config.output_dir("staging")
    pipeline_runs_dir = config.output_dir("pipeline_runs")
    config.output_dir("tracking")
    config.output_dir("monitoring")
    config.output_dir("incoming")
    raw_path_cfg = config.path_of("data.raw_path")
    validated_path_cfg = config.path_of("data.validated_path")
    raw_path_cfg.parent.mkdir(parents=True, exist_ok=True)
    validated_path_cfg.parent.mkdir(parents=True, exist_ok=True)

    run_id = new_run_id("pipe")
    started_at = utc_now_iso()
    started = time.perf_counter()
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "pipeline": config.raw["project"].get("name", "churn-mlops"),
        "status": "running",
        "started_at": started_at,
        "finished_at": None,
        "duration_seconds": None,
        "config_path": display_path(config.source_path, config.root),
        "stages": [],
        "summary": {},
        "error": None,
    }

    def _finalize(status: str, error: str | None = None) -> PipelineResult:
        manifest["status"] = status
        manifest["error"] = error
        manifest["finished_at"] = utc_now_iso()
        manifest["duration_seconds"] = round(time.perf_counter() - started, 3)
        archive_path = atomic_write_json(pipeline_runs_dir / f"{run_id}.json", manifest)
        atomic_write_json(pipeline_runs_dir / "latest.json", manifest)
        return PipelineResult(
            run_id=run_id,
            status=status,
            manifest=manifest,
            manifest_path=archive_path,
            error=error,
        )

    def _run_stage(
        name: str, function: Callable[[], tuple[Any, dict[str, Any]]]
    ) -> Any:
        stage_started = time.perf_counter()
        stage: dict[str, Any] = {
            "name": name,
            "status": "running",
            "started_at": utc_now_iso(),
            "duration_seconds": None,
            "details": {},
            "error": None,
        }
        try:
            value, details = function()
        except Exception as exc:  # noqa: BLE001 - stage errors are recorded and returned
            stage["status"] = "failed"
            stage["duration_seconds"] = round(time.perf_counter() - stage_started, 3)
            stage["error"] = f"{type(exc).__name__}: {exc}"
            manifest["stages"].append(stage)
            raise
        stage["status"] = "passed"
        stage["duration_seconds"] = round(time.perf_counter() - stage_started, 3)
        stage["details"] = details
        manifest["stages"].append(stage)
        return value

    # ---------------------------------------------------------------- ingest
    def stage_ingest() -> tuple[dict[str, Any], dict[str, Any]]:
        data_cfg = config.raw["data"]
        source_cfg = str(data_cfg.get("source", "synthetic"))
        synthetic_cfg = data_cfg.get("synthetic", {}) or {}
        seed = int(synthetic_cfg.get("seed", config.raw["project"].get("seed", 42)))

        if input_path is not None:
            source_file = Path(input_path).expanduser()
            if not source_file.is_absolute():
                source_file = (Path.cwd() / source_file).resolve()
            if not source_file.is_file():
                raise FileNotFoundError(f"Input dataset not found: {source_file}")
            source_kind = "file"
            generated = False
        elif regenerate_data or not raw_path_cfg.is_file():
            if source_cfg != "synthetic":
                raise FileNotFoundError(
                    f"Raw dataset not found at {raw_path_cfg} and data.source is '{source_cfg}'"
                )
            write_synthetic_dataset(
                raw_path_cfg,
                n_rows=int(synthetic_cfg.get("n_rows", 12_000)),
                seed=seed,
                drift_weight=0.0,
                id_prefix="CUS",
            )
            source_file = raw_path_cfg
            source_kind = "synthetic"
            generated = True
        else:
            source_file = raw_path_cfg
            source_kind = "synthetic" if source_cfg == "synthetic" else "file"
            generated = False

        frame = pd.read_csv(source_file)
        digest = sha256_file(source_file)
        snapshot_dir = raw_path_cfg.parent / "snapshots"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = snapshot_dir / f"{raw_path_cfg.stem}_{digest[:12]}.csv"
        if not snapshot_path.exists():
            shutil.copy2(source_file, snapshot_path)
        ingested_at = utc_now_iso()
        dataset_manifest: dict[str, Any] = {
            "dataset_id": f"{raw_path_cfg.stem}-{digest[:12]}",
            "source": source_kind,
            "source_path": display_path(source_file, config.root),
            "snapshot_path": display_path(snapshot_path, config.root),
            "sha256": digest,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "seed": seed if source_kind == "synthetic" else None,
            "generated_this_run": generated,
            "ingested_at": ingested_at,
            "run_id": run_id,
        }
        manifests_dir = raw_path_cfg.parent / "manifests"
        manifests_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(manifests_dir / f"{run_id}.json", dataset_manifest)
        atomic_write_json(raw_path_cfg.parent / "manifest.json", dataset_manifest)
        details = {
            "dataset_id": dataset_manifest["dataset_id"],
            "source": source_kind,
            "sha256": digest,
            "rows": int(len(frame)),
            "snapshot_path": dataset_manifest["snapshot_path"],
            "generated_this_run": generated,
        }
        return dataset_manifest, details

    ingest_manifest: dict[str, Any] = {}
    validated_state: dict[str, Any] = {}
    training_state: dict[str, Any] = {}
    registry_state: dict[str, Any] = {}

    try:
        ingest_manifest = _run_stage("ingest", stage_ingest)

        # ----------------------------------------------------------- validate
        def stage_validate() -> tuple[dict[str, Any], dict[str, Any]]:
            source_file = config.resolve(ingest_manifest["source_path"])
            raw_frame = pd.read_csv(source_file)
            result = validate_dataset(
                raw_frame,
                config,
                run_id=run_id,
                dataset_sha256=ingest_manifest["sha256"],
            )
            report = result.report
            report_path = save_validation_report(
                report, reports_dir / f"validation_{run_id}.json"
            )
            save_validation_report(report, reports_dir / "validation_report.json")
            if not report["passed"]:
                raise DataValidationError(report)
            cleaned = require_valid(result).reset_index(drop=True)
            _atomic_write_csv(cleaned, validated_path_cfg)
            validated_sha = sha256_file(validated_path_cfg)
            snapshot_dir = validated_path_cfg.parent / "snapshots"
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            snapshot_path = snapshot_dir / f"{validated_path_cfg.stem}_{validated_sha[:12]}.csv"
            if not snapshot_path.exists():
                shutil.copy2(validated_path_cfg, snapshot_path)
            validated_at = utc_now_iso()
            validated_manifest = {
                "run_id": run_id,
                "path": display_path(validated_path_cfg, config.root),
                "snapshot_path": display_path(snapshot_path, config.root),
                "sha256": validated_sha,
                "rows": int(len(cleaned)),
                "columns": int(len(cleaned.columns)),
                "target_rate": float(cleaned["churned"].mean()),
                "validated_at": validated_at,
                "raw_sha256": ingest_manifest["sha256"],
            }
            atomic_write_json(validated_path_cfg.parent / "manifest.json", validated_manifest)
            dataset_manifest = {
                **ingest_manifest,
                "validated_sha256": validated_sha,
                "validated_rows": int(len(cleaned)),
                "validated_snapshot": display_path(snapshot_path, config.root),
                "validated_at": validated_at,
            }
            details = {
                "passed": True,
                "report_path": display_path(report_path, config.root),
                "warnings": report["warnings"],
                "validated_sha256": validated_sha,
                "validated_rows": int(len(cleaned)),
                "rows_dropped_as_duplicates": int(
                    report["summary"].get("rows_dropped_as_duplicates", 0)
                ),
                "target_rate": float(cleaned["churned"].mean()),
            }
            value = {
                "frame": cleaned,
                "report": report,
                "dataset_manifest": dataset_manifest,
                "report_path": report_path,
            }
            return value, details

        validated_state = _run_stage("validate", stage_validate)

        # --------------------------------------------------- train and evaluate
        def stage_train_evaluate() -> tuple[dict[str, Any], dict[str, Any]]:
            staging_dir = staging_root / run_id
            evaluation = train_and_evaluate(
                validated_state["frame"],
                config,
                run_id,
                validated_state["dataset_manifest"],
                staging_dir,
            )
            atomic_write_json(reports_dir / f"evaluation_{run_id}.json", evaluation)
            atomic_write_json(reports_dir / "evaluation.json", evaluation)
            shutil.copy2(staging_dir / "model_card.md", reports_dir / "model_card.md")
            test = evaluation["metrics"]["test"]
            details = {
                "selected_model": evaluation["selected_model"]["model_name"],
                "threshold": evaluation["selected_model"]["threshold"],
                "candidates_evaluated": len(evaluation["candidates"]),
                "test_metrics": {
                    key: test.get(key)
                    for key in ("roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy", "r2")
                },
                "quality_gates_passed": evaluation["quality_gates"]["passed"],
                "staging_dir": display_path(staging_dir, config.root),
                "evaluation_report": display_path(
                    reports_dir / f"evaluation_{run_id}.json", config.root
                ),
            }
            value = {"evaluation": evaluation, "staging_dir": staging_dir}
            return value, details

        training_state = _run_stage("train_evaluate", stage_train_evaluate)

        # ----------------------------------------------------------- register
        def stage_register() -> tuple[dict[str, Any], dict[str, Any]]:
            registry = ModelRegistry(config)
            before = registry.get_production()
            before_version = before["version"] if before else None
            record = registry.register(
                training_state["staging_dir"],
                training_state["evaluation"],
                run_id,
            )
            after = registry.get_production()
            card_path = registry.artifact_path(record, "model_card")
            if card_path.is_file():
                shutil.copy2(card_path, reports_dir / "model_card.md")
            details = {
                "version": record["version"],
                "stage": record["stage"],
                "promoted": record["promotion"]["promoted"],
                "reason": record["promotion"]["reason"],
                "production_version_before": before_version,
                "production_version_after": after["version"] if after else None,
            }
            value = {
                "record": record,
                "production_before": before_version,
                "production_after": after["version"] if after else None,
            }
            return value, details

        registry_state = _run_stage("register", stage_register)

        evaluation = training_state["evaluation"]
        record = registry_state["record"]
        test = evaluation["metrics"]["test"]
        manifest["summary"] = {
            "dataset_id": ingest_manifest["dataset_id"],
            "dataset_sha256": ingest_manifest["sha256"],
            "selected_model": evaluation["selected_model"]["model_name"],
            "threshold": evaluation["selected_model"]["threshold"],
            "test_metrics": {
                key: test.get(key)
                for key in ("roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy", "r2")
            },
            "quality_gates_passed": evaluation["quality_gates"]["passed"],
            "candidate_version": record["version"],
            "candidate_stage": record["stage"],
            "promoted": record["promotion"]["promoted"],
            "promotion_reason": record["promotion"]["reason"],
            "production_version_before": registry_state["production_before"],
            "production_version_after": registry_state["production_after"],
        }
        return _finalize("succeeded")
    except Exception as exc:  # noqa: BLE001 - persisted in the manifest for callers
        message = f"{type(exc).__name__}: {exc}"
        manifest["summary"] = {
            **manifest.get("summary", {}),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
        return _finalize("failed", message)


def retrain_from_batch(
    config: Config,
    batch_path: str | os.PathLike[str],
) -> tuple[PipelineResult, dict[str, Any]]:
    """Combine historical training data with a labeled batch, then rerun the pipeline."""
    raw_path = config.path_of("data.raw_path")
    if not raw_path.is_file():
        raise FileNotFoundError(f"Historical dataset not found: {raw_path}")
    batch = Path(batch_path).expanduser()
    if not batch.is_absolute():
        batch = (Path.cwd() / batch).resolve()
    if not batch.is_file():
        raise FileNotFoundError(f"Retraining batch not found: {batch}")
    incoming_dir = config.output_dir("incoming")
    combined_path = incoming_dir / "retrain_combined.csv"
    info = build_retrain_dataset(raw_path, batch, combined_path)
    result = run_pipeline(config=config, input_path=combined_path)
    return result, info


def load_latest_pipeline_run(config: Config) -> dict[str, Any] | None:
    path = config.path_of("paths.pipeline_runs") / "latest.json"
    if not path.is_file():
        return None
    return read_json(path)
