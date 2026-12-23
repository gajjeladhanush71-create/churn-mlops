"""Shared pytest fixtures. Tests run against isolated temporary projects."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from churn_mlops.config import Config, load_config
from churn_mlops.pipeline import run_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def write_test_config(
    root: Path,
    *,
    candidates: list[str] | None = None,
    n_rows: int = 1600,
    cv_folds: int = 2,
    search_iterations: int = 1,
    low_gates: bool = True,
) -> Path:
    """Write a small, fast, isolated config under ``root/config/config.yaml``."""
    base = load_config(BASE_CONFIG_PATH)
    raw: dict[str, Any] = base.copy_raw()
    raw["project"] = {"name": "churn-mlops-tests", "seed": 7}
    raw["data"]["raw_path"] = "data/raw/churn.csv"
    raw["data"]["validated_path"] = "data/validated/churn.csv"
    raw["data"]["synthetic"] = {"n_rows": n_rows, "seed": 11}
    raw["data"]["split"] = {"test_size": 0.2, "val_size": 0.2}
    raw["data"]["validation"]["min_rows"] = 200
    chosen = candidates or ["logistic_regression", "hist_gradient_boosting"]
    raw["training"]["cv_folds"] = cv_folds
    raw["training"]["n_jobs"] = 1
    raw["training"]["candidates"] = chosen
    raw["training"]["search_iterations"] = {name: search_iterations for name in chosen}
    if low_gates:
        raw["quality_gates"] = {
            "min_roc_auc": 0.55,
            "min_precision": 0.20,
            "min_recall": 0.30,
            "min_f1": 0.30,
            "max_overfit_gap": 0.60,
        }
    raw["registry"]["min_improvement"] = 0.0
    raw["simulation"] = {"drift_rows": 500, "drift_seed": 99}
    config_dir = root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return config_path


@pytest.fixture
def config_factory():
    def _make(root: Path, **kwargs: Any) -> Config:
        return load_config(write_test_config(root, **kwargs))

    return _make


@pytest.fixture
def test_config(tmp_path: Path, config_factory) -> Config:
    return config_factory(tmp_path / "proj")


@pytest.fixture(scope="session")
def trained_project(tmp_path_factory) -> dict[str, Any]:
    """Run one real (small) pipeline and share it read-only across tests."""
    root = tmp_path_factory.mktemp("trained_project")
    config_path = write_test_config(root)
    result = run_pipeline(config_path=config_path)
    assert result.status == "succeeded", result.error
    return {
        "root": root,
        "config_path": config_path,
        "config": load_config(config_path),
        "result": result,
    }


@pytest.fixture
def trained_copy(tmp_path: Path, trained_project) -> dict[str, Any]:
    """A writable copy of the trained project, isolated per test."""
    target = tmp_path / "project"
    shutil.copytree(trained_project["root"], target)
    config_path = target / "config" / "config.yaml"
    return {"root": target, "config_path": config_path, "config": load_config(config_path)}
