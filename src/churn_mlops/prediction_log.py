"""Append-only JSONL prediction log and lightweight summaries for monitoring."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .schema import FEATURE_COLUMNS, TARGET_COLUMN
from .utils import to_builtin, utc_now_iso

_LOG_LOCK = threading.Lock()


def predictions_log_path(config: Config) -> Path:
    # Reading helpers call this too, so the directory is only created on append.
    return config.path_of("paths.monitoring") / "predictions.jsonl"


def append_prediction_log(
    config: Config,
    features: pd.DataFrame,
    feature_columns: list[str] | None = None,
    predictions: pd.DataFrame | None = None,
    *,
    request_id: str,
    source: str,
    model_version: str,
    actual: Any = None,
) -> Path:
    """Append prediction records (features + prediction + optional actual label)."""
    from .validation import validate_features_for_inference

    clean = validate_features_for_inference(features)
    if feature_columns is not None:
        clean = clean.loc[:, feature_columns]
    if predictions is None:
        raise ValueError("predictions frame is required")
    if len(clean) != len(predictions):
        raise ValueError("features and predictions must have the same number of rows")
    if actual is not None:
        actual_values = list(np.asarray(actual).ravel())
        if len(actual_values) != len(clean):
            raise ValueError("actual labels must match the number of rows")
    else:
        actual_values = [None] * len(clean)

    logged_at = utc_now_iso()
    records: list[dict[str, Any]] = []
    for position, (_, feature_row) in enumerate(clean.iterrows()):
        pred_row = predictions.iloc[position]
        record = {
            "logged_at": logged_at,
            "request_id": request_id,
            "source": source,
            "model_version": model_version,
            "row_index": position,
            **feature_row.to_dict(),
            "actual_churn": actual_values[position],
            "churn_probability": float(pred_row["churn_probability"]),
            "churn_prediction": int(pred_row["churn_prediction"]),
            "risk_band": str(pred_row["risk_band"]),
            "threshold": float(pred_row["threshold"]),
            "predicted_at": str(pred_row["predicted_at"]),
        }
        records.append(record)

    path = predictions_log_path(config)
    lines = "".join(
        json.dumps(to_builtin(record), ensure_ascii=False, allow_nan=False) + "\n"
        for record in records
    )
    with _LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(lines)
    return path


def read_prediction_log(config: Config, limit: int | None = None) -> pd.DataFrame:
    path = predictions_log_path(config)
    if not path.is_file():
        return pd.DataFrame()
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    if limit is not None and limit > 0:
        records = records[-int(limit) :]
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def prediction_log_to_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract the model feature columns from logged records."""
    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Prediction log is missing feature columns: {missing}")
    return frame.loc[:, FEATURE_COLUMNS].copy()


def summarize_prediction_log(config: Config, limit: int | None = None) -> dict[str, Any]:
    frame = read_prediction_log(config, limit=limit)
    path = predictions_log_path(config)
    if frame.empty:
        return {
            "total_predictions": 0,
            "requests": 0,
            "labeled_predictions": 0,
            "models": {},
            "sources": {},
            "mean_churn_probability": None,
            "predicted_churn_rate": None,
            "actual_churn_rate": None,
            "labeled_accuracy": None,
            "first_logged_at": None,
            "last_logged_at": None,
            "log_path": str(path),
        }
    actual = pd.to_numeric(frame.get("actual_churn"), errors="coerce")
    labeled_mask = actual.notna() & actual.isin([0, 1])
    labeled_frame = frame.loc[labeled_mask]
    actual_labeled = actual.loc[labeled_mask].astype(int)
    predicted_labeled = pd.to_numeric(
        labeled_frame["churn_prediction"], errors="coerce"
    ).astype(float)
    accuracy = (
        float((predicted_labeled.to_numpy() == actual_labeled.to_numpy()).mean())
        if len(labeled_frame)
        else None
    )
    return {
        "total_predictions": int(len(frame)),
        "requests": int(frame["request_id"].nunique()) if "request_id" in frame else 0,
        "labeled_predictions": int(len(labeled_frame)),
        "models": {
            str(k): int(v) for k, v in frame["model_version"].value_counts().items()
        }
        if "model_version" in frame
        else {},
        "sources": {str(k): int(v) for k, v in frame["source"].value_counts().items()}
        if "source" in frame
        else {},
        "mean_churn_probability": round(float(frame["churn_probability"].mean()), 6),
        "predicted_churn_rate": round(float(frame["churn_prediction"].mean()), 6),
        "actual_churn_rate": round(float(actual_labeled.mean()), 6)
        if len(actual_labeled)
        else None,
        "labeled_accuracy": round(accuracy, 6) if accuracy is not None else None,
        "first_logged_at": str(frame["logged_at"].iloc[0]) if "logged_at" in frame else None,
        "last_logged_at": str(frame["logged_at"].iloc[-1]) if "logged_at" in frame else None,
        "log_path": str(path),
    }
