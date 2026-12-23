"""Inspect and safely reset generated project state.

The pipeline writes to the directories declared in ``config.yaml`` (``data/``,
``models/``, ``mlruns/``, ``monitoring/`` and ``artifacts/``). None of them is
authored by hand, so they can be removed to return the workspace to a clean
checkout. This module centralises that clean-up with safety checks so the CLI
and dashboard never delete anything outside the project root.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .config import Config
from .utils import display_path, utc_now_iso

SCOPES = ("full", "data")


class ResetError(RuntimeError):
    """Raised when a reset request is unsafe or cannot be completed."""


def _inventory_entries(config: Config) -> list[dict[str, Any]]:
    """Return every generated location with its human-readable metadata."""
    return [
        {
            "key": "raw",
            "label": "Raw data",
            "description": "Dataset, content-addressed snapshots and lineage manifests.",
            "path": config.path_of("data.raw_path").parent,
            "scopes": ["data"],
        },
        {
            "key": "validated",
            "label": "Validated data",
            "description": "Cleaned, contract-checked training dataset and manifest.",
            "path": config.path_of("data.validated_path").parent,
            "scopes": ["data"],
        },
        {
            "key": "incoming",
            "label": "Incoming batches",
            "description": "Drift demo batches, retrain combinations and batch predictions.",
            "path": config.path_of("paths.incoming"),
            "scopes": ["data"],
        },
        {
            "key": "models",
            "label": "Models & registry",
            "description": "Versioned model bundles, reference profiles, model cards and registry.json.",
            "path": config.path_of("registry.dir"),
            "scopes": [],
        },
        {
            "key": "tracking",
            "label": "Experiment tracking",
            "description": "Local mlruns/ records for every candidate and champion.",
            "path": config.path_of("paths.tracking"),
            "scopes": [],
        },
        {
            "key": "monitoring",
            "label": "Prediction log",
            "description": "Append-only predictions.jsonl written by the API, CLI and dashboard.",
            "path": config.path_of("paths.monitoring"),
            "scopes": [],
        },
        {
            "key": "artifacts",
            "label": "Reports, staging & runs",
            "description": "Validation/evaluation reports, plots, staging copies and run manifests.",
            "path": config.path_of("paths.artifacts"),
            "scopes": [],
        },
    ]


def _tree_stats(path: Path) -> tuple[int, int]:
    """Return ``(file_count, total_bytes)`` for a file or directory."""
    try:
        exists = path.exists()
    except OSError:
        return 0, 0
    if not exists:
        return 0, 0
    if path.is_file() or path.is_symlink():
        try:
            return 1, path.stat().st_size
        except OSError:
            return 0, 0
    files = 0
    size = 0
    for child in path.rglob("*"):
        try:
            if child.is_file() and not child.is_symlink():
                files += 1
                size += child.stat().st_size
        except OSError:
            continue
    return files, size


def collect_project_inventory(config: Config) -> list[dict[str, Any]]:
    """Describe every generated location without creating or deleting anything."""
    rows: list[dict[str, Any]] = []
    for entry in _inventory_entries(config):
        files, size = _tree_stats(entry["path"])
        rows.append(
            {
                "key": entry["key"],
                "label": entry["label"],
                "description": entry["description"],
                "path": display_path(entry["path"], config.root),
                "exists": bool(entry["path"].exists()),
                "files": files,
                "size_bytes": size,
                "in_data_scope": "data" in entry["scopes"],
            }
        )
    return rows


def _is_within(root: Path, target: Path) -> bool:
    try:
        target.relative_to(root)
    except ValueError:
        return False
    return True


def _targets_for_scope(config: Config, scope: str) -> list[tuple[str, Path]]:
    if scope not in SCOPES:
        raise ResetError(f"Unknown reset scope '{scope}'. Choose one of: {', '.join(SCOPES)}")
    targets: list[tuple[str, Path]] = []
    for entry in _inventory_entries(config):
        if scope == "full" or "data" in entry["scopes"]:
            targets.append((entry["label"], entry["path"]))
    return targets


def _validated_targets(
    root: Path, targets: list[tuple[str, Path]]
) -> list[tuple[str, Path]]:
    """Resolve, de-duplicate and safety-check reset targets."""
    resolved_root = root.resolve()
    validated: list[tuple[str, Path]] = []
    for label, path in targets:
        target = Path(path).expanduser().resolve()
        if target == resolved_root or not _is_within(resolved_root, target):
            raise ResetError(
                f"Refusing to reset '{label}' at {target}: it is not inside the "
                f"project root {resolved_root}."
            )
        if any(existing == target for _, existing in validated):
            continue
        # Skip paths already covered by a parent directory in the list.
        if any(parent in target.parents for _, parent in validated):
            continue
        # Drop children that are covered by this (more general) target.
        validated = [
            (existing_label, existing)
            for existing_label, existing in validated
            if target not in existing.parents
        ]
        validated.append((label, target))
    return validated


def _cleanup_empty_parents(root: Path, targets: list[Path]) -> list[Path]:
    """Remove generated parent folders (for example ``data/``) once they are empty."""
    resolved_root = root.resolve()
    removed: list[Path] = []
    for target in targets:
        parent = target.parent
        while parent != resolved_root and _is_within(resolved_root, parent):
            try:
                if parent.is_dir() and not any(parent.iterdir()):
                    parent.rmdir()
                    removed.append(parent)
                    parent = parent.parent
                else:
                    break
            except OSError:
                break
    return removed


def reset_project(
    config: Config,
    *,
    scope: str = "full",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Delete generated data, models, logs and artifacts for ``config``.

    ``scope="full"`` removes every generated location (data, models, tracking,
    monitoring log and artifacts); ``scope="data"`` removes only the raw,
    validated and incoming data directories. Source code, configuration, tests
    and documentation are never touched. Every target must live inside the
    project root, otherwise :class:`ResetError` is raised before anything is
    deleted.
    """
    root = config.root.resolve()
    targets = _validated_targets(root, _targets_for_scope(config, scope))
    planned: list[dict[str, Any]] = []
    for label, target in targets:
        files, size = _tree_stats(target)
        planned.append(
            {
                "label": label,
                "path": display_path(target, root),
                "exists": bool(target.exists() or target.is_symlink()),
                "files": files,
                "size_bytes": size,
            }
        )

    if dry_run:
        return {
            "scope": scope,
            "dry_run": True,
            "reset_at": utc_now_iso(),
            "project_root": str(root),
            "freed_bytes": 0,
            "targets": planned,
            "removed": [],
            "cleaned_directories": [],
        }

    removed: list[str] = []
    freed = 0
    for item, (_, target) in zip(planned, targets):
        if not (target.exists() or target.is_symlink()):
            continue
        try:
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        except OSError as exc:
            raise ResetError(
                f"Could not remove {display_path(target, root)}: {exc}"
            ) from exc
        removed.append(item["path"])
        freed += item["size_bytes"]

    cleaned = _cleanup_empty_parents(root, [target for _, target in targets])
    return {
        "scope": scope,
        "dry_run": False,
        "reset_at": utc_now_iso(),
        "project_root": str(root),
        "freed_bytes": freed,
        "targets": planned,
        "removed": removed,
        "cleaned_directories": [display_path(path, root) for path in cleaned],
    }
