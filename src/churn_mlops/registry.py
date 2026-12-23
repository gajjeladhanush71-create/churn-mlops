"""File-based model registry with stages, quality gates and lineage."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .config import Config
from .reporting import build_model_card
from .utils import (
    atomic_write_json,
    atomic_write_text,
    display_path,
    read_json,
    sha256_file,
    utc_now_iso,
)

STAGES = ("production", "candidate", "archived", "rejected")


class RegistryError(RuntimeError):
    """Raised when a registry operation is invalid."""


def _version_number(version: str) -> int:
    try:
        return int(str(version).lstrip("vV"))
    except ValueError:
        return 0


class ModelRegistry:
    def __init__(self, config: Config):
        self.config = config
        self.dir = config.path_of("registry.dir")
        self.path = self.dir / "registry.json"

    # ------------------------------------------------------------------ storage
    def _empty(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "updated_at": utc_now_iso(),
            "production": None,
            "models": [],
        }

    def load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return self._empty()
        registry = read_json(self.path)
        if not isinstance(registry, dict) or not isinstance(registry.get("models"), list):
            raise RegistryError(f"Registry file is malformed: {self.path}")
        registry.setdefault("production", None)
        registry.setdefault("schema_version", 1)
        return registry

    def _save(self, registry: dict[str, Any]) -> None:
        registry["updated_at"] = utc_now_iso()
        atomic_write_json(self.path, registry)

    # ------------------------------------------------------------------ queries
    def list_models(self) -> list[dict[str, Any]]:
        models = list(self.load()["models"])
        models.sort(key=lambda m: _version_number(m["version"]), reverse=True)
        return models

    def get(self, version: str) -> dict[str, Any]:
        for record in self.load()["models"]:
            if record["version"] == version:
                return record
        raise RegistryError(f"Model version not found: {version}")

    def get_production(self) -> dict[str, Any] | None:
        registry = self.load()
        version = registry.get("production")
        if not version:
            return None
        for record in registry["models"]:
            if record["version"] == version:
                return record
        raise RegistryError(f"Registry points to missing production version: {version}")

    def artifact_path(self, record: dict[str, Any], key: str = "artifact") -> Path:
        if key == "artifact":
            raw = (record.get("artifact") or {}).get("path")
        else:
            raw = record.get(key)
        if not raw:
            raise RegistryError(f"Model {record.get('version')} has no '{key}' path")
        return self.config.resolve(raw)

    # ---------------------------------------------------------------- lifecycle
    def _find(self, registry: dict[str, Any], version: str) -> dict[str, Any]:
        for record in registry["models"]:
            if record["version"] == version:
                return record
        raise RegistryError(f"Model version not found: {version}")

    def _archive_current(self, registry: dict[str, Any]) -> str | None:
        previous = registry.get("production")
        if not previous:
            return None
        try:
            previous_record = self._find(registry, previous)
        except RegistryError:
            return previous
        if previous_record["stage"] == "production":
            previous_record["stage"] = "archived"
            previous_record["updated_at"] = utc_now_iso()
        return previous

    def register(
        self,
        staging_dir: str | Path,
        evaluation: dict[str, Any],
        run_id: str,
        model_card: str | None = None,
    ) -> dict[str, Any]:
        """Register a staged model, promote it if gates and champion comparison pass."""
        staging = Path(staging_dir).resolve()
        if not (staging / "model.joblib").is_file():
            raise RegistryError(f"Staging directory has no model.joblib: {staging}")
        registry = self.load()
        next_number = max((_version_number(m["version"]) for m in registry["models"]), default=0) + 1
        version = f"v{next_number}"
        target_dir = self.dir / version
        if target_dir.exists():
            raise RegistryError(f"Model directory already exists: {target_dir}")
        shutil.copytree(staging, target_dir)

        # Render the model card again now that the version is known.
        card_text = model_card or build_model_card(evaluation, evaluation.get("dataset") or {}, version=None)
        card_text = card_text.replace("pending registry assignment", f"`{version}`")
        atomic_write_text(target_dir / "model_card.md", card_text)

        now = utc_now_iso()
        test_metrics = evaluation["metrics"]["test"]
        primary_metric = str(self.config.raw["registry"].get("primary_metric", "roc_auc"))
        min_improvement = float(self.config.raw["registry"].get("min_improvement", 0.0))
        candidate_metric = float(test_metrics.get(primary_metric) or 0.0)
        gates = evaluation.get("quality_gates") or {"passed": False, "gates": []}
        gates_passed = bool(gates.get("passed", False))

        production_before = registry.get("production")
        champion_record = (
            self._find(registry, production_before) if production_before else None
        )
        champion_metric: float | None = None
        if champion_record is not None:
            champion_metric = float(
                (champion_record.get("metrics") or {}).get("test", {}).get(primary_metric)
                or 0.0
            )

        stage = "candidate"
        promoted = False
        if not gates_passed:
            stage = "rejected"
            failed = [g["name"] for g in gates.get("gates", []) if not g.get("passed")]
            reason = f"Quality gates failed: {', '.join(failed) if failed else 'unknown'}"
        elif champion_record is None:
            stage = "production"
            promoted = True
            reason = "First candidate to pass all quality gates"
        else:
            improvement = candidate_metric - float(champion_metric or 0.0)
            beats_champion = improvement > 0.0 and candidate_metric >= float(
                champion_metric or 0.0
            ) + min_improvement
            if beats_champion:
                stage = "production"
                promoted = True
                reason = (
                    f"Beat champion {production_before} by {improvement:+.4f} "
                    f"{primary_metric} (required >= {min_improvement:.4f})"
                )
            else:
                stage = "candidate"
                promoted = False
                reason = (
                    f"Passed quality gates but did not beat champion {production_before}: "
                    f"candidate {candidate_metric:.4f} vs champion "
                    f"{float(champion_metric or 0.0):.4f} {primary_metric} "
                    f"(required improvement >= {min_improvement:.4f})"
                )

        previous_production: str | None = None
        if promoted:
            previous_production = self._archive_current(registry)
            registry["production"] = version

        model_path = target_dir / "model.joblib"
        record: dict[str, Any] = {
            "version": version,
            "stage": stage,
            "created_at": now,
            "updated_at": now,
            "pipeline_run_id": run_id,
            "model_name": evaluation["selected_model"]["model_name"],
            "threshold": float(evaluation["selected_model"]["threshold"]),
            "primary_metric": primary_metric,
            "metrics": {
                "train": evaluation["metrics"]["train"],
                "validation": evaluation["metrics"]["validation"],
                "test": test_metrics,
            },
            "quality_gates": gates,
            "best_params": evaluation["selected_model"].get("best_params", {}),
            "dataset": evaluation.get("dataset") or {},
            "artifact": {
                "path": display_path(model_path, self.config.root),
                "sha256": sha256_file(model_path),
                "size_bytes": int(model_path.stat().st_size),
            },
            "model_card": display_path(target_dir / "model_card.md", self.config.root),
            "evaluation_report": display_path(target_dir / "evaluation.json", self.config.root),
            "reference_profile": display_path(
                target_dir / "reference_profile.json", self.config.root
            ),
            "promotion": {
                "promoted": promoted,
                "reason": reason,
                "previous_production": previous_production,
                "candidate_metric": candidate_metric,
                "champion_metric_before": champion_metric,
                "min_improvement": min_improvement,
            },
        }
        registry["models"].append(record)
        self._save(registry)
        return record

    def promote(
        self,
        version: str,
        force: bool = False,
        reason: str = "Manual promotion",
    ) -> dict[str, Any]:
        registry = self.load()
        record = self._find(registry, version)
        if record["stage"] == "production":
            return record
        if not (record.get("quality_gates") or {}).get("passed") and not force:
            raise RegistryError(
                f"Model {version} did not pass quality gates; pass force=True to override"
            )
        previous = self._archive_current(registry)
        record["stage"] = "production"
        record["updated_at"] = utc_now_iso()
        record["promotion"] = {
            **(record.get("promotion") or {}),
            "promoted": True,
            "reason": reason,
            "previous_production": previous,
            "manually_promoted": True,
        }
        registry["production"] = version
        self._save(registry)
        return record

    def rollback(self, version: str | None = None) -> dict[str, Any]:
        """Restore an archived model (by default, the latest archived model)."""
        registry = self.load()
        current = registry.get("production")
        target_version = version
        if target_version is None:
            if not current:
                raise RegistryError("No production model exists to roll back from")
            current_record = self._find(registry, current)
            previous = (current_record.get("promotion") or {}).get("previous_production")
            if previous:
                target_version = previous
            else:
                archived = [
                    m["version"]
                    for m in registry["models"]
                    if m["stage"] == "archived" and m["version"] != current
                ]
                if not archived:
                    raise RegistryError("No archived model is available for rollback")
                target_version = max(archived, key=_version_number)
        if target_version == current:
            raise RegistryError(f"Model {target_version} is already in production")
        return self.promote(target_version, force=False, reason=f"Rollback from {current}")
