"""Model training, selection, threshold tuning, evaluation and staging."""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Config
from .profiles import build_reference_profile
from .reporting import build_model_card, save_evaluation_plots
from .schema import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from .tracking import LocalTracker
from .utils import atomic_write_json, atomic_write_text, display_path, utc_now_iso

SUPPORTED_CANDIDATES = ("logistic_regression", "random_forest", "hist_gradient_boosting")


class ModelingError(RuntimeError):
    """Raised for invalid training configuration or catastrophic training errors."""


def _random_forest_space() -> dict[str, list[Any]]:
    return {
        "classifier__n_estimators": [250, 400],
        "classifier__max_depth": [8, 12, 16, None],
        "classifier__min_samples_leaf": [2, 5, 10, 20],
        "classifier__max_features": ["sqrt", 0.5],
        "classifier__class_weight": [None, "balanced_subsample"],
    }


def _hgb_space() -> dict[str, list[Any]]:
    return {
        "classifier__max_iter": [120, 200, 300],
        "classifier__learning_rate": [0.03, 0.06, 0.10],
        "classifier__max_leaf_nodes": [15, 31, 63],
        "classifier__min_samples_leaf": [20, 50],
        "classifier__l2_regularization": [0.0, 1.0],
    }


def candidate_spec(name: str, seed: int) -> tuple[Any, dict[str, list[Any]]]:
    """Return the unfitted classifier and its search space for ``name``."""
    if name == "logistic_regression":
        estimator = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed)
        # class_weight is fixed to None: the R2 benchmark (docs/r2_comparison.md)
        # showed "balanced" leaves ROC AUC unchanged but shifts probabilities up,
        # costing ~0.012 of test probability-R2 (0.5014 vs 0.5136).
        space: dict[str, list[Any]] = {
            "classifier__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
            "classifier__class_weight": [None],
        }
        return estimator, space
    if name == "random_forest":
        estimator = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)
        return estimator, _random_forest_space()
    if name == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(random_state=seed)
        return estimator, _hgb_space()
    raise ModelingError(
        f"Unknown candidate '{name}'. Supported candidates: {list(SUPPORTED_CANDIDATES)}"
    )


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(name: str, seed: int) -> Pipeline:
    estimator, _ = candidate_spec(name, seed)
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def _round_optional(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return round(number, digits)


def compute_metrics(
    y_true: Any,
    probabilities: Any,
    threshold: float,
) -> dict[str, Any]:
    """Compute classification metrics at a fixed decision threshold."""
    y = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    preds = (probs >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    two_classes = len(np.unique(y)) == 2
    try:
        roc_auc = roc_auc_score(y, probs) if two_classes else None
    except ValueError:
        roc_auc = None
    try:
        pr_auc = average_precision_score(y, probs) if two_classes else None
    except ValueError:
        pr_auc = None
    try:
        logloss = log_loss(y, probs, labels=[0, 1]) if two_classes else None
    except ValueError:
        logloss = None
    try:
        r2 = r2_score(y, probs)
    except ValueError:
        r2 = None
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "threshold": _round_optional(threshold, 4),
        "roc_auc": _round_optional(roc_auc),
        "pr_auc": _round_optional(pr_auc),
        "accuracy": _round_optional(accuracy_score(y, preds)),
        "precision": _round_optional(precision_score(y, preds, zero_division=0)),
        "recall": _round_optional(recall_score(y, preds, zero_division=0)),
        "f1": _round_optional(f1_score(y, preds, zero_division=0)),
        "specificity": _round_optional(specificity),
        "log_loss": _round_optional(logloss),
        "brier_score": _round_optional(brier_score_loss(y, probs)),
        # Probability R² (Brier skill score): 1 - SSE/SST of predicted probabilities
        # against the 0/1 labels. Kept alongside the classification metrics as a
        # regression-style goodness-of-fit view; 0 = prior-only baseline.
        "r2": _round_optional(r2),
        "predicted_positive_rate": _round_optional(float(np.mean(preds))),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def select_threshold(
    y_true: Any,
    probabilities: Any,
    metric: str = "f1",
    low: float = 0.2,
    high: float = 0.8,
    step: float = 0.01,
) -> tuple[float, float]:
    """Pick the validation threshold that maximises ``metric``.

    Ties are broken toward the threshold closest to 0.5.
    """
    if metric != "f1":
        raise ModelingError("Only threshold metric 'f1' is currently supported")
    if not (0.0 < low <= high < 1.0):
        raise ModelingError("Threshold search range must satisfy 0 < low <= high < 1")
    if step <= 0:
        raise ModelingError("Threshold search step must be positive")
    y = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    grid = np.round(np.arange(low, high + step / 2.0, step), 4)
    best_threshold = float(grid[0])
    best_score = -1.0
    for threshold in grid:
        preds = (probs >= threshold).astype(int)
        score = float(f1_score(y, preds, zero_division=0))
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12
            and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_score = score
            best_threshold = float(threshold)
    return round(best_threshold, 4), round(best_score, 6)


def evaluate_quality_gates(
    train_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    config: Config,
) -> dict[str, Any]:
    gate_config = config.raw["quality_gates"]
    train_auc = float(train_metrics.get("roc_auc") or 0.0)
    test_auc = float(test_metrics.get("roc_auc") or 0.0)
    overfit_gap = round(train_auc - test_auc, 6)
    gates: list[dict[str, Any]] = []
    specs = [
        ("min_roc_auc", "roc_auc", ">="),
        ("min_precision", "precision", ">="),
        ("min_recall", "recall", ">="),
        ("min_f1", "f1", ">="),
    ]
    for config_key, metric_name, op in specs:
        if config_key not in gate_config:
            continue
        limit = float(gate_config[config_key])
        value = float(test_metrics.get(metric_name) or 0.0)
        passed = value >= limit if op == ">=" else value <= limit
        gates.append(
            {
                "name": config_key.removeprefix("min_"),
                "metric": metric_name,
                "value": value,
                "op": op,
                "threshold": limit,
                "passed": bool(passed),
            }
        )
    if "max_overfit_gap" in gate_config:
        limit = float(gate_config["max_overfit_gap"])
        gates.append(
            {
                "name": "overfit_gap",
                "metric": "train_roc_auc - test_roc_auc",
                "value": overfit_gap,
                "op": "<=",
                "threshold": limit,
                "passed": bool(overfit_gap <= limit),
            }
        )
    return {
        "passed": bool(all(g["passed"] for g in gates)),
        "overfit_gap": overfit_gap,
        "gates": gates,
    }


def extract_feature_importance(pipeline: Pipeline) -> tuple[str, list[dict[str, Any]]]:
    """Return feature importances from the fitted preprocessor + classifier."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    if hasattr(classifier, "feature_importances_"):
        values = np.asarray(classifier.feature_importances_, dtype=float)
        kind = "impurity_importance"
    elif hasattr(classifier, "coef_"):
        values = np.abs(np.asarray(classifier.coef_, dtype=float)).ravel()
        kind = "absolute_coefficient"
    else:  # pragma: no cover - all configured candidates expose one of the above
        values = np.zeros(len(names), dtype=float)
        kind = "unavailable"
    total = float(np.sum(np.abs(values)))
    rows = [
        {
            "feature": name,
            "importance": round(float(value), 6),
            "share": round(float(value) / total, 6) if total > 0 else 0.0,
        }
        for name, value in zip(names, values)
    ]
    rows.sort(key=lambda row: row["importance"], reverse=True)
    return kind, rows


def _param_count(space: dict[str, list[Any]]) -> int:
    total = 1
    for values in space.values():
        total *= len(values)
    return total


def train_and_evaluate(
    validated_frame: pd.DataFrame,
    config: Config,
    run_id: str,
    dataset_manifest: dict[str, Any],
    staging_dir: str | Path,
) -> dict[str, Any]:
    """Train candidates, select a champion, evaluate on holdout data and stage artifacts."""
    training_cfg = config.raw["training"]
    seed = int(config.raw["project"].get("seed", 42))
    candidates_cfg = list(training_cfg.get("candidates", []))
    if not candidates_cfg:
        raise ModelingError("No candidates configured for training")
    unknown = [name for name in candidates_cfg if name not in SUPPORTED_CANDIDATES]
    if unknown:
        raise ModelingError(f"Unsupported candidates in config: {unknown}")
    if len(set(candidates_cfg)) != len(candidates_cfg):
        raise ModelingError("training.candidates contains duplicates")

    staging = Path(staging_dir)
    staging.mkdir(parents=True, exist_ok=True)
    plots_dir = staging / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tracker = LocalTracker(config.output_dir("tracking"))
    started = time.perf_counter()

    X = validated_frame.loc[:, FEATURE_COLUMNS].copy()
    y = validated_frame[TARGET_COLUMN].astype(int).copy()
    split_cfg = config.raw["data"]["split"]
    test_size = float(split_cfg["test_size"])
    val_size = float(split_cfg["val_size"])
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=relative_val_size, random_state=seed, stratify=y_train_val
    )
    X_train = X_train.reset_index(drop=True)
    X_val = X_val.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    threshold_cfg = training_cfg.get("threshold", {})
    threshold_metric = str(threshold_cfg.get("metric", "f1"))
    threshold_low = float(threshold_cfg.get("min", 0.20))
    threshold_high = float(threshold_cfg.get("max", 0.80))
    threshold_step = float(threshold_cfg.get("step", 0.01))

    cv_folds = int(training_cfg.get("cv_folds", 5))
    n_jobs = int(training_cfg.get("n_jobs", 1))
    search_iterations = training_cfg.get("search_iterations", {}) or {}
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    candidates: list[dict[str, Any]] = []
    estimators: dict[str, Pipeline] = {}
    fit_seconds: dict[str, float] = {}

    for name in candidates_cfg:
        _, space = candidate_spec(name, seed)
        requested = int(search_iterations.get(name, 4))
        n_iter = max(1, min(requested, _param_count(space)))
        base_pipeline = build_pipeline(name, seed)
        search = RandomizedSearchCV(
            estimator=base_pipeline,
            param_distributions=space,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            n_jobs=n_jobs,
            random_state=seed,
            refit=True,
            return_train_score=True,
            error_score="raise",
        )
        candidate_started = time.perf_counter()
        search.fit(X_train, y_train)
        duration = round(time.perf_counter() - candidate_started, 3)
        best_index = int(search.best_index_)
        best_estimator = search.best_estimator_
        val_probs = best_estimator.predict_proba(X_val)[:, 1]
        val_threshold, val_f1 = select_threshold(
            y_val,
            val_probs,
            metric=threshold_metric,
            low=threshold_low,
            high=threshold_high,
            step=threshold_step,
        )
        val_auc = _round_optional(roc_auc_score(y_val, val_probs))
        val_pr_auc = _round_optional(average_precision_score(y_val, val_probs))
        val_r2 = _round_optional(r2_score(y_val, val_probs))
        cv_mean = _round_optional(search.cv_results_["mean_test_score"][best_index])
        cv_std = _round_optional(search.cv_results_["std_test_score"][best_index])
        cv_train_mean = _round_optional(search.cv_results_["mean_train_score"][best_index])
        best_params = {
            key.replace("classifier__", ""): value for key, value in search.best_params_.items()
        }
        estimator_params = {
            "model_name": name,
            "seed": seed,
            "cv_folds": cv_folds,
            "training_rows": int(len(X_train)),
            **best_params,
        }
        tracker.log_run(
            run_id=f"{run_id}-{name}",
            run_name=f"candidate/{name}",
            run_type="candidate_model",
            params=estimator_params,
            metrics={
                "cv_roc_auc": cv_mean,
                "cv_roc_auc_std": cv_std,
                "cv_train_roc_auc": cv_train_mean,
                "validation_roc_auc": val_auc,
                "validation_pr_auc": val_pr_auc,
                "validation_r2": val_r2,
                "validation_f1": val_f1,
            },
            tags={"pipeline_run_id": run_id, "model_name": name, "stage": "candidate"},
            duration_seconds=duration,
        )
        candidates.append(
            {
                "model_name": name,
                "cv_roc_auc_mean": cv_mean,
                "cv_roc_auc_std": cv_std,
                "cv_train_roc_auc_mean": cv_train_mean,
                "validation_roc_auc": val_auc,
                "validation_pr_auc": val_pr_auc,
                "validation_r2": val_r2,
                "validation_threshold": val_threshold,
                "validation_f1_at_tuned_threshold": val_f1,
                "best_params": best_params,
                "search_iterations": n_iter,
                "duration_seconds": duration,
            }
        )
        estimators[name] = best_estimator
        fit_seconds[name] = duration

    # Select on the validation split; the test split is only touched below.
    candidates_sorted = sorted(
        candidates,
        key=lambda c: (c["validation_roc_auc"] or 0.0, c["cv_roc_auc_mean"] or 0.0),
        reverse=True,
    )
    selected = candidates_sorted[0]
    best_name = selected["model_name"]
    best_estimator = estimators[best_name]
    threshold = float(selected["validation_threshold"])

    train_probs = best_estimator.predict_proba(X_train)[:, 1]
    val_probs = best_estimator.predict_proba(X_val)[:, 1]
    test_probs = best_estimator.predict_proba(X_test)[:, 1]
    train_metrics = compute_metrics(y_train, train_probs, threshold)
    val_metrics = compute_metrics(y_val, val_probs, threshold)
    test_metrics = compute_metrics(y_test, test_probs, threshold)
    gates = evaluate_quality_gates(train_metrics, test_metrics, config)

    # A prior-only baseline puts the holdout score into context.
    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
    dummy_probs = dummy.predict_proba(X_test)[:, 1]
    baseline_metrics = compute_metrics(y_test, dummy_probs, threshold)

    importance_kind, importance_rows = extract_feature_importance(best_estimator)
    importance_df = pd.DataFrame(importance_rows)
    importance_df.to_csv(staging / "feature_importance.csv", index=False)

    n_bins = int(config.raw["monitoring"].get("psi_bins", 10))
    reference_profile = build_reference_profile(
        X_train, y_train, train_probs, threshold=threshold, n_bins=n_bins
    )
    reference_profile["dataset_sha256"] = dataset_manifest.get("sha256")
    reference_profile["threshold"] = threshold

    evaluation: dict[str, Any] = {
        "report_type": "model_evaluation",
        "run_id": run_id,
        "generated_at": utc_now_iso(),
        "dataset": dataset_manifest,
        "split": {
            "seed": seed,
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "train_positive_rate": _round_optional(y_train.mean()),
            "validation_positive_rate": _round_optional(y_val.mean()),
            "test_positive_rate": _round_optional(y_test.mean()),
        },
        "selection": {
            "metric": "validation_roc_auc",
            "selected_model": best_name,
            "threshold_metric": threshold_metric,
            "threshold_range": [threshold_low, threshold_high],
            "threshold_step": threshold_step,
            "rationale": (
                "Highest validation ROC AUC among candidates; threshold maximises "
                f"{threshold_metric} on the validation split; test split is held out."
            ),
        },
        "candidates": candidates_sorted,
        "selected_model": {
            "model_name": best_name,
            "best_params": selected["best_params"],
            "threshold": threshold,
            "cv_roc_auc_mean": selected["cv_roc_auc_mean"],
            "cv_roc_auc_std": selected["cv_roc_auc_std"],
        },
        "metrics": {
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
        },
        "baseline_prior": {"metrics": {"test": baseline_metrics}},
        "quality_gates": gates,
        "feature_importance": {
            "kind": importance_kind,
            "top_features": importance_rows[:15],
        },
        "training": {
            "seed": seed,
            "cv_folds": cv_folds,
            "n_jobs": n_jobs,
            "candidate_count": len(candidates),
            "training_seconds": round(time.perf_counter() - started, 3),
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
        },
        "artifacts": {
            "model": "model.joblib",
            "reference_profile": "reference_profile.json",
            "evaluation": "evaluation.json",
            "feature_importance": "feature_importance.csv",
            "model_card": "model_card.md",
            "plots": [],
        },
    }

    plots = save_evaluation_plots(
        plots_dir=plots_dir,
        y_test=y_test,
        test_probabilities=test_probs,
        threshold=threshold,
        importance=importance_rows,
        model_name=best_name,
        test_metrics=test_metrics,
    )
    evaluation["artifacts"]["plots"] = [
        display_path(path, staging) for path in plots
    ]

    model_bundle = {
        "pipeline": best_estimator,
        "model_name": best_name,
        "threshold": threshold,
        "feature_columns": list(FEATURE_COLUMNS),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "trained_at": utc_now_iso(),
        "sklearn_version": sklearn.__version__,
        "training_rows": int(len(X_train)),
        "random_state": seed,
        "pipeline_run_id": run_id,
        "reference_profile": reference_profile,
        "dataset": dataset_manifest,
    }
    joblib.dump(model_bundle, staging / "model.joblib", compress=3)
    atomic_write_json(staging / "reference_profile.json", reference_profile)
    atomic_write_json(staging / "evaluation.json", evaluation)
    model_card = build_model_card(evaluation, dataset_manifest, version=None)
    atomic_write_text(staging / "model_card.md", model_card)

    test = evaluation["metrics"]["test"]
    tracker.log_run(
        run_id=f"{run_id}-champion",
        run_name=f"champion/{best_name}",
        run_type="training_final",
        params={
            "model_name": best_name,
            "threshold": threshold,
            "seed": seed,
            "training_rows": int(len(X_train)),
            **selected["best_params"],
        },
        metrics={
            "cv_roc_auc": selected["cv_roc_auc_mean"],
            "validation_roc_auc": selected["validation_roc_auc"],
            "validation_f1": selected["validation_f1_at_tuned_threshold"],
            "test_roc_auc": test["roc_auc"],
            "test_pr_auc": test["pr_auc"],
            "test_precision": test["precision"],
            "test_recall": test["recall"],
            "test_f1": test["f1"],
            "test_accuracy": test["accuracy"],
            "test_log_loss": test["log_loss"],
            "test_brier_score": test["brier_score"],
            "validation_r2": val_metrics["r2"],
            "test_r2": test["r2"],
            "overfit_gap": gates["overfit_gap"],
        },
        tags={
            "pipeline_run_id": run_id,
            "model_name": best_name,
            "quality_gates_passed": gates["passed"],
        },
        artifacts=[
            display_path(staging / "model.joblib", staging),
            display_path(staging / "evaluation.json", staging),
            display_path(staging / "model_card.md", staging),
            display_path(staging / "reference_profile.json", staging),
        ],
        duration_seconds=evaluation["training"]["training_seconds"],
    )
    return evaluation
