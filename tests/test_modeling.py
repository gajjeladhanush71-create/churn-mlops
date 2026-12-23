import copy

import numpy as np
import pytest

from churn_mlops.modeling import (
    ModelingError,
    compute_metrics,
    evaluate_quality_gates,
    select_threshold,
)


def test_select_threshold_maximises_f1_on_separable_scores():
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    probs = [0.05, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85, 0.95]
    threshold, score = select_threshold(y, probs, metric="f1", low=0.2, high=0.8, step=0.01)
    assert score == 1.0
    assert 0.35 < threshold <= 0.65
    # Tie-break prefers the threshold closest to 0.5.
    assert threshold == 0.5

    with pytest.raises(ModelingError):
        select_threshold(y, probs, metric="accuracy")
    with pytest.raises(ModelingError):
        select_threshold(y, probs, low=0.8, high=0.2)


def test_compute_metrics_returns_confusion_matrix_and_ranking_scores():
    y = np.array([0, 0, 1, 1, 0, 1])
    probs = np.array([0.05, 0.60, 0.55, 0.90, 0.20, 0.40])
    metrics = compute_metrics(y, probs, threshold=0.5)

    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-6)
    assert metrics["precision"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["recall"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["f1"] == pytest.approx(2 / 3, abs=1e-6)
    assert 0.5 < metrics["roc_auc"] < 1.0
    assert 0.0 < metrics["r2"] < 1.0
    assert metrics["threshold"] == 0.5
    assert metrics["predicted_positive_rate"] == pytest.approx(3 / 6, abs=1e-6)


def test_compute_metrics_handles_single_class_gracefully():
    metrics = compute_metrics([0, 0, 0], [0.1, 0.2, 0.3], threshold=0.5)
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert metrics["log_loss"] is None
    assert metrics["r2"] is not None
    assert metrics["accuracy"] == 1.0
    assert metrics["confusion_matrix"] == {"tn": 3, "fp": 0, "fn": 0, "tp": 0}


def test_quality_gates_pass_and_fail(test_config):
    train = {"roc_auc": 0.86, "precision": 0.60, "recall": 0.70, "f1": 0.64}
    test = {"roc_auc": 0.82, "precision": 0.58, "recall": 0.68, "f1": 0.62}
    passed = evaluate_quality_gates(train, test, test_config)
    assert passed["passed"] is True
    assert passed["overfit_gap"] == pytest.approx(0.04)
    assert {g["name"] for g in passed["gates"]} == {
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "overfit_gap",
    }

    strict_raw = copy.deepcopy(test_config.raw)
    strict_raw["quality_gates"] = {
        "min_roc_auc": 0.90,
        "min_precision": 0.60,
        "min_recall": 0.60,
        "min_f1": 0.60,
        "max_overfit_gap": 0.01,
    }
    strict = copy.copy(test_config)
    strict.raw = strict_raw
    failed = evaluate_quality_gates(train, test, strict)
    assert failed["passed"] is False
    by_name = {g["name"]: g for g in failed["gates"]}
    assert by_name["roc_auc"]["passed"] is False
    assert by_name["precision"]["passed"] is False
    assert by_name["recall"]["passed"] is True
    assert by_name["f1"]["passed"] is True
    assert by_name["overfit_gap"]["passed"] is False
    assert failed["overfit_gap"] == pytest.approx(0.04)
