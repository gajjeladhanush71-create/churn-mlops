"""Drift, performance and prediction-log monitoring for the production model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .inference import LoadedModel, ModelService
from .modeling import compute_metrics
from .prediction_log import (
    prediction_log_to_features,
    predictions_log_path,
    read_prediction_log,
)
from .profiles import bin_proportions, psi_from_proportions, psi_status
from .schema import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from .utils import atomic_write_json, new_run_id, utc_now_iso
from .validation import validate_features_for_inference


class MonitoringError(RuntimeError):
    """Raised when monitoring input is missing or unusable."""


def _extract_actual(frame: pd.DataFrame) -> pd.Series | None:
    column = None
    if TARGET_COLUMN in frame.columns:
        column = TARGET_COLUMN
    elif "actual_churn" in frame.columns:
        column = "actual_churn"
    if column is None:
        return None
    numeric = pd.to_numeric(frame[column], errors="coerce").reset_index(drop=True)
    return numeric.where(numeric.isin([0, 1]), other=np.nan)


def _numeric_feature_result(
    feature: str,
    reference: dict[str, Any],
    current: pd.Series,
    *,
    action_threshold: float,
    moderate_threshold: float,
    significant_threshold: float,
    missing_delta_threshold: float,
) -> dict[str, Any]:
    edges = [float(edge) for edge in reference["bin_edges"]]
    ref_props = [float(p) for p in reference["proportions"]]
    series = pd.to_numeric(current, errors="coerce")
    cur_props = bin_proportions(series, edges)
    psi = psi_from_proportions(ref_props, cur_props)
    ref_missing = float(reference.get("missing_rate", 0.0))
    cur_missing = float(series.isna().mean())
    missing_delta = cur_missing - ref_missing
    missing_shift = abs(missing_delta) >= missing_delta_threshold
    drifted_by: list[str] = []
    if psi >= action_threshold:
        drifted_by.append("psi")
    if missing_shift:
        drifted_by.append("missingness")
    return {
        "feature": feature,
        "type": "numeric",
        "psi": round(float(psi), 6),
        "status": psi_status(psi, moderate_threshold, significant_threshold),
        "drifted": bool(drifted_by),
        "drifted_by": drifted_by,
        "missing_rate_reference": round(ref_missing, 6),
        "missing_rate_current": round(cur_missing, 6),
        "missing_rate_delta": round(missing_delta, 6),
        "reference_mean": reference.get("mean"),
        "current_mean": round(float(series.mean()), 6) if series.notna().any() else None,
        "bin_edges": edges,
        "reference_proportions": [round(p, 6) for p in ref_props],
        "current_proportions": [round(float(p), 6) for p in cur_props],
    }


def _categorical_feature_result(
    feature: str,
    reference: dict[str, Any],
    current: pd.Series,
    *,
    action_threshold: float,
    moderate_threshold: float,
    significant_threshold: float,
    missing_delta_threshold: float,
) -> dict[str, Any]:
    ref_dict = {str(k): float(v) for k, v in reference["proportions"].items()}
    series = current.astype("string")
    missing_mask = series.isna()
    non_null = series[~missing_mask].astype(str)
    counts = non_null.value_counts(normalize=True)
    categories = list(ref_dict.keys())
    unseen = sorted(set(counts.index) - set(categories))
    for category in unseen:
        categories.append(category)
    ref_props = [ref_dict.get(category, 0.0) for category in categories]
    cur_props = [float(counts.get(category, 0.0)) for category in categories]
    psi = psi_from_proportions(ref_props, cur_props)
    ref_missing = float(reference.get("missing_rate", 0.0))
    cur_missing = float(missing_mask.mean())
    missing_delta = cur_missing - ref_missing
    missing_shift = abs(missing_delta) >= missing_delta_threshold
    drifted_by: list[str] = []
    if psi >= action_threshold:
        drifted_by.append("psi")
    if missing_shift:
        drifted_by.append("missingness")
    return {
        "feature": feature,
        "type": "categorical",
        "psi": round(float(psi), 6),
        "status": psi_status(psi, moderate_threshold, significant_threshold),
        "drifted": bool(drifted_by),
        "drifted_by": drifted_by,
        "missing_rate_reference": round(ref_missing, 6),
        "missing_rate_current": round(cur_missing, 6),
        "missing_rate_delta": round(missing_delta, 6),
        "unseen_categories": unseen,
        "reference_proportions": {
            category: round(float(p), 6) for category, p in zip(categories, ref_props)
        },
        "current_proportions": {
            category: round(float(p), 6) for category, p in zip(categories, cur_props)
        },
    }


def build_monitoring_report(
    config: Config,
    loaded: LoadedModel,
    frame: pd.DataFrame,
    probabilities: Any,
    actual: pd.Series | np.ndarray | list[Any] | None,
    *,
    source: dict[str, Any],
    report_id: str | None = None,
) -> dict[str, Any]:
    """Compare a current batch against the production model's reference profile."""
    settings = config.raw["monitoring"]
    moderate = float(settings.get("psi_moderate", 0.10))
    significant = float(settings.get("psi_significant", 0.25))
    action_threshold = float(settings.get("drift_action_threshold", 0.20))
    missing_delta_threshold = float(settings.get("missing_rate_delta_threshold", 0.10))
    drift_share_threshold = float(settings.get("retrain_drift_share", 0.30))
    prediction_psi_threshold = float(settings.get("retrain_prediction_psi", 0.25))
    max_performance_drop = float(settings.get("max_performance_drop", 0.05))

    features = validate_features_for_inference(frame).reset_index(drop=True)
    probs = np.clip(np.asarray(probabilities, dtype=float).ravel(), 0.0, 1.0)
    if len(features) == 0:
        raise MonitoringError("Cannot monitor an empty batch")
    if len(probs) != len(features):
        raise MonitoringError("Probabilities and feature rows have different lengths")

    if actual is None:
        actual_series = pd.Series([np.nan] * len(features), dtype=float)
    else:
        actual_series = pd.Series(actual, dtype=float).reset_index(drop=True)
        if len(actual_series) != len(features):
            raise MonitoringError("Actual labels and feature rows have different lengths")
        actual_series = actual_series.where(actual_series.isin([0, 1]), other=np.nan)

    reference_profile = loaded.profile or loaded.bundle.get("reference_profile") or {}
    reference_features = reference_profile.get("features")
    if not reference_features:
        raise MonitoringError(
            f"Model {loaded.version} has no reference profile; retrain to regenerate it"
        )

    feature_results: list[dict[str, Any]] = []
    for column in NUMERIC_FEATURES:
        if column not in reference_features:
            continue
        feature_results.append(
            _numeric_feature_result(
                column,
                reference_features[column],
                features[column],
                action_threshold=action_threshold,
                moderate_threshold=moderate,
                significant_threshold=significant,
                missing_delta_threshold=missing_delta_threshold,
            )
        )
    for column in CATEGORICAL_FEATURES:
        if column not in reference_features:
            continue
        feature_results.append(
            _categorical_feature_result(
                column,
                reference_features[column],
                features[column],
                action_threshold=action_threshold,
                moderate_threshold=moderate,
                significant_threshold=significant,
                missing_delta_threshold=missing_delta_threshold,
            )
        )
    feature_results.sort(key=lambda row: row["psi"], reverse=True)
    drifted_features = [row["feature"] for row in feature_results if row["drifted"]]
    drift_share = len(drifted_features) / max(len(feature_results), 1)

    threshold = float(loaded.bundle["threshold"])
    reference_prediction = reference_profile.get("prediction")
    if reference_prediction:
        pred_edges = [float(edge) for edge in reference_prediction["bin_edges"]]
        ref_pred_props = [float(p) for p in reference_prediction["proportions"]]
        cur_pred_props = bin_proportions(probs, pred_edges)
        prediction_psi = psi_from_proportions(ref_pred_props, cur_pred_props)
        prediction_status = psi_status(prediction_psi, moderate, significant)
        prediction_drift = {
            "psi": round(float(prediction_psi), 6),
            "status": prediction_status,
            "drifted": bool(prediction_psi >= action_threshold),
            "reference_mean_probability": reference_prediction.get("mean"),
            "current_mean_probability": round(float(probs.mean()), 6),
            "reference_predicted_churn_rate": reference_prediction.get("rate_at_threshold"),
            "current_predicted_churn_rate": round(float((probs >= threshold).mean()), 6),
            "bin_edges": pred_edges,
            "reference_proportions": [round(p, 6) for p in ref_pred_props],
            "current_proportions": [round(float(p), 6) for p in cur_pred_props],
        }
    else:
        prediction_psi = 0.0
        prediction_status = "unknown"
        prediction_drift = {
            "psi": 0.0,
            "status": "unknown",
            "drifted": False,
            "current_mean_probability": round(float(probs.mean()), 6),
            "current_predicted_churn_rate": round(float((probs >= threshold).mean()), 6),
        }

    reference_auc_raw = (
        ((loaded.record.get("metrics") or {}).get("test") or {}).get("roc_auc")
    )
    reference_auc = float(reference_auc_raw) if reference_auc_raw is not None else None

    labeled_mask = actual_series.notna().to_numpy()
    labeled_count = int(labeled_mask.sum())
    performance: dict[str, Any] | None = None
    performance_trigger = False
    if labeled_count > 0:
        metrics = compute_metrics(
            actual_series.to_numpy()[labeled_mask].astype(int),
            probs[labeled_mask],
            threshold,
        )
        current_auc = metrics.get("roc_auc")
        auc_drop: float | None = None
        drop_exceeded = False
        if reference_auc is not None and current_auc is not None:
            auc_drop = round(reference_auc - float(current_auc), 6)
            drop_exceeded = bool(auc_drop > max_performance_drop)
            performance_trigger = drop_exceeded
        performance = {
            "rows": labeled_count,
            "labeled_share": round(labeled_count / len(features), 6),
            "roc_auc": current_auc,
            "pr_auc": metrics.get("pr_auc"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1": metrics.get("f1"),
            "accuracy": metrics.get("accuracy"),
            "threshold": threshold,
            "reference_test_roc_auc": reference_auc,
            "roc_auc_drop": auc_drop,
            "max_allowed_drop": max_performance_drop,
            "drop_exceeded": drop_exceeded,
        }

    feature_trigger = bool(drift_share >= drift_share_threshold)
    prediction_trigger = bool(prediction_psi >= prediction_psi_threshold)
    reasons: list[str] = []
    if feature_trigger:
        shown = ", ".join(drifted_features[:6])
        more = "" if len(drifted_features) <= 6 else f" (+{len(drifted_features) - 6} more)"
        reasons.append(
            f"{len(drifted_features)}/{len(feature_results)} features drifted "
            f"(share {drift_share:.0%} >= {drift_share_threshold:.0%}): {shown}{more}"
        )
    if prediction_trigger:
        reasons.append(
            f"Prediction-score PSI {prediction_psi:.3f} >= {prediction_psi_threshold:.2f}"
        )
    if performance_trigger:
        reasons.append(
            f"Labeled ROC AUC dropped {performance['roc_auc_drop']:.3f} from reference "
            f"{reference_auc:.3f} (max allowed drop {max_performance_drop:.3f})"
        )
    retrain_recommended = bool(feature_trigger or prediction_trigger or performance_trigger)

    valid_actual = actual_series.dropna()
    report: dict[str, Any] = {
        "schema_version": 1,
        "report_type": "monitoring",
        "report_id": report_id or new_run_id("monitor"),
        "generated_at": utc_now_iso(),
        "source": source,
        "model": {
            "version": loaded.version,
            "model_name": loaded.bundle.get("model_name"),
            "threshold": threshold,
            "reference_test_roc_auc": reference_auc,
        },
        "current": {
            "rows": int(len(features)),
            "labeled_rows": labeled_count,
            "mean_churn_probability": round(float(probs.mean()), 6),
            "predicted_churn_rate": round(float((probs >= threshold).mean()), 6),
            "actual_churn_rate": round(float(valid_actual.mean()), 6)
            if len(valid_actual)
            else None,
        },
        "thresholds": {
            "psi_moderate": moderate,
            "psi_significant": significant,
            "drift_action_threshold": action_threshold,
            "missing_rate_delta_threshold": missing_delta_threshold,
            "retrain_drift_share": drift_share_threshold,
            "retrain_prediction_psi": prediction_psi_threshold,
            "max_performance_drop": max_performance_drop,
        },
        "features": feature_results,
        "summary": {
            "features_evaluated": len(feature_results),
            "drifted_feature_count": len(drifted_features),
            "drifted_features": drifted_features,
            "feature_drift_share": round(drift_share, 6),
            "max_feature_psi": feature_results[0]["psi"] if feature_results else 0.0,
            "max_feature": feature_results[0]["feature"] if feature_results else None,
            "prediction_drift": prediction_drift,
            "performance": performance,
            "triggers": {
                "feature_drift": feature_trigger,
                "prediction_drift": prediction_trigger,
                "performance_drop": performance_trigger,
            },
            "retrain_recommended": retrain_recommended,
            "reasons": reasons,
        },
        "retrain_recommended": retrain_recommended,
        "reasons": reasons,
    }
    return report


def run_monitoring(
    config: Config,
    input_path: str | Path | None = None,
    *,
    data_frame: pd.DataFrame | None = None,
    limit: int | None = 5000,
    source_name: str = "batch",
) -> dict[str, Any]:
    """Monitor a CSV batch or, when no input is given, the recent prediction log."""
    if input_path is not None and data_frame is not None:
        raise MonitoringError("Provide either input_path or data_frame, not both")
    service = ModelService(config)
    loaded = service.load_model()

    if input_path is not None:
        path = Path(input_path).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if not path.is_file():
            raise MonitoringError(f"Monitoring input file not found: {path}")
        frame = pd.read_csv(path)
        if frame.empty:
            raise MonitoringError(f"Monitoring input file is empty: {path}")
        scored = service.predict_frame(frame, version=loaded.version)
        probabilities = scored["churn_probability"].to_numpy(dtype=float)
        actual = _extract_actual(frame)
        return build_monitoring_report(
            config,
            loaded,
            frame,
            probabilities,
            actual,
            source={"type": "batch", "path": str(path), "rows": int(len(frame))},
        )

    if data_frame is not None:
        if data_frame.empty:
            raise MonitoringError("Monitoring data_frame is empty")
        scored = service.predict_frame(data_frame, version=loaded.version)
        probabilities = scored["churn_probability"].to_numpy(dtype=float)
        actual = _extract_actual(data_frame)
        return build_monitoring_report(
            config,
            loaded,
            data_frame,
            probabilities,
            actual,
            source={"type": source_name, "rows": int(len(data_frame))},
        )

    logs = read_prediction_log(config, limit=limit)
    if logs.empty:
        raise MonitoringError(
            "Prediction log is empty. Pass --input <batch.csv>, or score data first "
            "so predictions are logged."
        )
    if "model_version" in logs.columns:
        logs = logs.loc[logs["model_version"] == loaded.version].reset_index(drop=True)
    if logs.empty:
        raise MonitoringError(
            f"No prediction log rows exist for the production model {loaded.version}. "
            "Pass --input <batch.csv> or score new data first."
        )
    features = prediction_log_to_features(logs)
    probabilities = logs["churn_probability"].astype(float).to_numpy()
    actual = _extract_actual(logs)
    request_count = (
        int(logs["request_id"].nunique()) if "request_id" in logs.columns else None
    )
    return build_monitoring_report(
        config,
        loaded,
        features,
        probabilities,
        actual,
        source={
            "type": "prediction_log",
            "path": str(predictions_log_path(config)),
            "rows": int(len(logs)),
            "requests": request_count,
        },
    )


def save_monitoring_report(config: Config, report: dict[str, Any]) -> Path:
    reports_dir = config.output_dir("reports")
    archive = atomic_write_json(reports_dir / f"monitoring_{report['report_id']}.json", report)
    atomic_write_json(reports_dir / "monitoring_report.json", report)
    return archive
