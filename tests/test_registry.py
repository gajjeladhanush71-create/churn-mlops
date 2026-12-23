from pathlib import Path

import pytest

from churn_mlops.registry import ModelRegistry, RegistryError
from churn_mlops.utils import read_json, sha256_file


def _evaluation(
    auc: float,
    *,
    gates_passed: bool = True,
    f1: float = 0.62,
    precision: float = 0.58,
    recall: float = 0.70,
) -> dict:
    test = {
        "roc_auc": auc,
        "pr_auc": round(auc - 0.1, 4),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": 0.74,
    }
    gates = [
        {"name": "roc_auc", "metric": "roc_auc", "value": auc, "op": ">=", "threshold": 0.7, "passed": gates_passed},
        {"name": "quality", "metric": "f1", "value": f1, "op": ">=", "threshold": 0.5, "passed": True},
    ]
    return {
        "run_id": "run-x",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "dataset": {"sha256": "abc", "rows": 100, "source": "synthetic"},
        "split": {
            "train_rows": 60,
            "validation_rows": 20,
            "test_rows": 20,
            "train_positive_rate": 0.3,
            "validation_positive_rate": 0.3,
            "test_positive_rate": 0.3,
        },
        "selection": {"threshold_metric": "f1"},
        "selected_model": {
            "model_name": "logistic_regression",
            "threshold": 0.42,
            "best_params": {"C": 1.0, "class_weight": None},
        },
        "metrics": {
            "train": {"roc_auc": min(auc + 0.02, 0.99)},
            "validation": {"roc_auc": auc},
            "test": test,
        },
        "baseline_prior": {"metrics": {"test": {"roc_auc": 0.5, "f1": 0.0}}},
        "quality_gates": {"passed": gates_passed, "overfit_gap": 0.02, "gates": gates},
        "feature_importance": {
            "kind": "absolute_coefficient",
            "top_features": [{"feature": "tenure_months", "importance": 0.5, "share": 0.5}],
        },
    }


def _stage(root: Path, name: str, auc: float, *, gates_passed: bool = True):
    staging = root / "staging" / name
    staging.mkdir(parents=True, exist_ok=True)
    payload = f"fake-model-{name}-{auc}".encode()
    (staging / "model.joblib").write_bytes(payload)
    evaluation = _evaluation(auc, gates_passed=gates_passed)
    return staging, evaluation, sha256_file(staging / "model.joblib")


def _register(registry: ModelRegistry, root: Path, name: str, auc: float, **kwargs):
    staging, evaluation, digest = _stage(root, name, auc, **kwargs)
    record = registry.register(
        staging,
        evaluation,
        run_id=f"run-{name}",
        model_card=f"# Model Card\n\n- **Registry version:** pending registry assignment\n",
    )
    return record, digest


def test_first_model_passing_gates_becomes_production(tmp_path, config_factory):
    config = config_factory(tmp_path / "proj")
    registry = ModelRegistry(config)
    assert registry.get_production() is None

    record, digest = _register(registry, tmp_path / "proj", "first", 0.84)

    assert record["version"] == "v1"
    assert record["stage"] == "production"
    assert record["promotion"]["promoted"] is True
    assert registry.get_production()["version"] == "v1"
    model_dir = config.path_of("registry.dir") / "v1"
    assert (model_dir / "model.joblib").is_file()
    assert record["artifact"]["sha256"] == digest
    card_text = (model_dir / "model_card.md").read_text(encoding="utf-8")
    assert "`v1`" in card_text
    assert "pending registry assignment" not in card_text
    raw_registry = read_json(registry.path)
    assert raw_registry["production"] == "v1"
    assert len(raw_registry["models"]) == 1


def test_lower_or_tied_candidate_is_not_promoted_and_better_candidate_is(tmp_path, config_factory):
    config = config_factory(tmp_path / "proj")
    root = tmp_path / "proj"
    registry = ModelRegistry(config)

    first, _ = _register(registry, root, "first", 0.85)
    lower, _ = _register(registry, root, "lower", 0.80)
    tied, _ = _register(registry, root, "tied", 0.85)
    better, _ = _register(registry, root, "better", 0.88)

    assert first["stage"] == "production"
    assert lower["version"] == "v2"
    assert lower["stage"] == "candidate"
    assert lower["promotion"]["promoted"] is False
    assert tied["version"] == "v3"
    assert tied["stage"] == "candidate"
    assert better["version"] == "v4"
    assert better["stage"] == "production"
    assert better["promotion"]["promoted"] is True
    assert better["promotion"]["previous_production"] == "v1"

    assert registry.get("v1")["stage"] == "archived"
    assert registry.get("v2")["stage"] == "candidate"
    assert registry.get("v3")["stage"] == "candidate"
    assert registry.get_production()["version"] == "v4"
    assert [m["version"] for m in registry.list_models()] == ["v4", "v3", "v2", "v1"]


def test_minimum_improvement_margin_is_enforced(tmp_path, config_factory):
    config = config_factory(tmp_path / "proj")
    config.raw["registry"]["min_improvement"] = 0.01
    registry = ModelRegistry(config)
    root = tmp_path / "proj"
    _register(registry, root, "first", 0.85)
    tiny, _ = _register(registry, root, "tiny", 0.855)
    big, _ = _register(registry, root, "big", 0.87)

    assert tiny["stage"] == "candidate"
    assert big["stage"] == "production"
    assert registry.get_production()["version"] == "v3"


def test_failed_quality_gates_are_rejected_even_with_high_auc(tmp_path, config_factory):
    config = config_factory(tmp_path / "proj")
    registry = ModelRegistry(config)
    root = tmp_path / "proj"
    good, _ = _register(registry, root, "good", 0.82)
    rejected, _ = _register(registry, root, "rejected", 0.99, gates_passed=False)

    assert good["stage"] == "production"
    assert rejected["version"] == "v2"
    assert rejected["stage"] == "rejected"
    assert rejected["promotion"]["promoted"] is False
    assert "Quality gates failed" in rejected["promotion"]["reason"]
    assert registry.get_production()["version"] == "v1"


def test_manual_promote_force_and_rollback(tmp_path, config_factory):
    config = config_factory(tmp_path / "proj")
    registry = ModelRegistry(config)
    root = tmp_path / "proj"
    _register(registry, root, "first", 0.85)
    lower, _ = _register(registry, root, "lower", 0.80)
    rejected, _ = _register(registry, root, "rejected", 0.95, gates_passed=False)

    with pytest.raises(RegistryError):
        registry.promote(rejected["version"])

    promoted = registry.promote(lower["version"], reason="Reviewed manually")
    assert promoted["stage"] == "production"
    assert registry.get_production()["version"] == "v2"
    assert registry.get("v1")["stage"] == "archived"

    rolled_back = registry.rollback()
    assert rolled_back["version"] == "v1"
    assert registry.get_production()["version"] == "v1"
    assert registry.get("v2")["stage"] == "archived"

    forced = registry.promote(rejected["version"], force=True, reason="Risk sign-off")
    assert forced["stage"] == "production"
    assert registry.get_production()["version"] == "v3"


def test_registry_errors_for_unknown_version_and_missing_artifact(tmp_path, config_factory):
    config = config_factory(tmp_path / "proj")
    registry = ModelRegistry(config)
    with pytest.raises(RegistryError, match="not found"):
        registry.get("v99")
    with pytest.raises(RegistryError, match="no model.joblib"):
        registry.register(tmp_path / "missing", _evaluation(0.9), run_id="run-missing")
    with pytest.raises(RegistryError, match="No production model"):
        registry.rollback()
