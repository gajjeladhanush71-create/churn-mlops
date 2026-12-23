"""Configuration loading and path resolution."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ENV_CONFIG = "CHURN_MLOPS_CONFIG"
DEFAULT_CONFIG_RELATIVE = Path("config") / "config.yaml"


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing or invalid."""


@dataclass
class Config:
    """Loaded YAML configuration plus the project root used for relative paths."""

    raw: dict[str, Any]
    root: Path
    source_path: Path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def copy_raw(self) -> dict[str, Any]:
        return copy.deepcopy(self.raw)

    def resolve(self, value: str | os.PathLike[str]) -> Path:
        """Resolve a path from the config relative to the project root."""
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        return (self.root / path).resolve()

    def path_of(self, dotted_key: str) -> Path:
        """Resolve a dotted config key, for example ``data.raw_path``."""
        node: Any = self.raw
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                raise ConfigError(f"Missing configuration key: {dotted_key}")
            node = node[part]
        if not isinstance(node, (str, os.PathLike)):
            raise ConfigError(f"Configuration key is not a path: {dotted_key}")
        return self.resolve(node)

    def output_dir(self, key: str) -> Path:
        path = self.path_of(f"paths.{key}")
        path.mkdir(parents=True, exist_ok=True)
        return path


def _candidate_paths() -> list[Path]:
    candidates: list[Path] = []
    env_value = os.environ.get(ENV_CONFIG)
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.append(Path.cwd() / DEFAULT_CONFIG_RELATIVE)
    # src/churn_mlops/config.py -> project root is two levels above the package.
    candidates.append(Path(__file__).resolve().parents[2] / DEFAULT_CONFIG_RELATIVE)
    return candidates


def find_config_path(config_path: str | os.PathLike[str] | None = None) -> Path:
    if config_path is not None:
        candidate = Path(config_path).expanduser().resolve()
        if not candidate.is_file():
            raise ConfigError(f"Config file not found: {candidate}")
        return candidate
    for candidate in _candidate_paths():
        resolved = candidate.expanduser().resolve()
        if resolved.is_file():
            return resolved
    checked = ", ".join(str(p) for p in _candidate_paths())
    raise ConfigError(f"Could not find config.yaml. Checked: {checked}")


def _require_mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"Config section '{key}' is missing or is not a mapping")
    return value


def validate_config(raw: dict[str, Any]) -> None:
    required_sections = [
        "project",
        "data",
        "training",
        "quality_gates",
        "registry",
        "monitoring",
        "paths",
    ]
    for section in required_sections:
        _require_mapping(raw, section)
    split = _require_mapping(_require_mapping(raw, "data"), "split")
    for key in ("test_size", "val_size"):
        value = split.get(key)
        if not isinstance(value, (int, float)) or not 0 < float(value) < 0.5:
            raise ConfigError(f"data.split.{key} must be between 0 and 0.5")
    if float(split["test_size"]) + float(split["val_size"]) >= 0.9:
        raise ConfigError("data.split test_size + val_size must be below 0.9")
    candidates = _require_mapping(raw, "training").get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ConfigError("training.candidates must be a non-empty list")
    if _require_mapping(raw, "training").get("cv_folds", 0) < 2:
        raise ConfigError("training.cv_folds must be at least 2")
    paths = _require_mapping(raw, "paths")
    for key in (
        "artifacts",
        "tracking",
        "monitoring",
        "reports",
        "staging",
        "pipeline_runs",
        "incoming",
    ):
        if not paths.get(key):
            raise ConfigError(f"paths.{key} is required")


def load_config(config_path: str | os.PathLike[str] | None = None) -> Config:
    path = find_config_path(config_path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - defensive branch
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file must contain a YAML mapping: {path}")
    validate_config(raw)
    # Convention: <project>/config/config.yaml. An explicit project.root wins.
    root = Path((raw.get("project") or {}).get("root") or path.parent.parent).resolve()
    return Config(raw=raw, root=root, source_path=path)
