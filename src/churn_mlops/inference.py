"""Model loading and scoring for batch and online inference."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import Config
from .prediction_log import append_prediction_log
from .registry import ModelRegistry, RegistryError
from .schema import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN
from .utils import new_run_id, read_json, to_builtin, utc_now_iso
from .validation import validate_features_for_inference


class ModelNotAvailableError(RuntimeError):
    """Raised when no production (or requested) model artifact can be loaded."""


@dataclass
class LoadedModel:
    version: str
    record: dict[str, Any]
    bundle: dict[str, Any]
    profile: dict[str, Any]


def risk_band(probability: float, threshold: float) -> str:
    """Translate a probability into low / medium / high risk."""
    if probability >= threshold:
        return "high"
    if probability >= 0.5 * threshold:
        return "medium"
    return "low"


class ModelService:
    """Load registered models, score feature frames and optionally log predictions."""

    def __init__(self, config: Config, registry: ModelRegistry | None = None):
        self.config = config
        self.registry = registry or ModelRegistry(config)
        self._cache: dict[str, LoadedModel] = {}
        self._cache_lock = threading.Lock()

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    def _load_version(self, version: str) -> LoadedModel:
        with self._cache_lock:
            if version in self._cache:
                return self._cache[version]
        try:
            record = self.registry.get(version)
        except RegistryError as exc:
            raise ModelNotAvailableError(str(exc)) from exc
        artifact = self.registry.artifact_path(record)
        if not artifact.is_file():
            raise ModelNotAvailableError(f"Model artifact not found: {artifact}")
        bundle = joblib.load(artifact)
        profile_path = self.registry.artifact_path(record, "reference_profile")
        if profile_path.is_file():
            profile = read_json(profile_path)
        else:
            profile = bundle.get("reference_profile", {})
        loaded = LoadedModel(version=version, record=record, bundle=bundle, profile=profile)
        with self._cache_lock:
            self._cache[version] = loaded
        return loaded

    def load_model(self, version: str | None = None) -> LoadedModel:
        if version is None:
            record = self.registry.get_production()
            if record is None:
                raise ModelNotAvailableError(
                    "No production model is registered. Run `churn-mlops run` first."
                )
            version = record["version"]
        return self._load_version(version)

    def _predict_loaded(
        self,
        frame: pd.DataFrame,
        loaded: LoadedModel,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        if len(frame) == 0:
            raise ValueError("No rows to score")
        clean = validate_features_for_inference(frame)
        feature_columns = list(loaded.bundle.get("feature_columns") or FEATURE_COLUMNS)
        clean = clean.loc[:, feature_columns]
        pipeline = loaded.bundle["pipeline"]
        probabilities = np.asarray(pipeline.predict_proba(clean)[:, 1], dtype=float)
        decision_threshold = (
            float(threshold) if threshold is not None else float(loaded.bundle["threshold"])
        )
        predictions = (probabilities >= decision_threshold).astype(int)
        predicted_at = utc_now_iso()

        output = pd.DataFrame(index=np.arange(len(frame)))
        if ID_COLUMN in frame.columns:
            output[ID_COLUMN] = frame[ID_COLUMN].astype(str).to_numpy()
        output["churn_probability"] = np.round(probabilities, 6)
        output["churn_prediction"] = predictions
        output["risk_band"] = [
            risk_band(float(probability), decision_threshold) for probability in probabilities
        ]
        output["model_version"] = loaded.version
        output["threshold"] = decision_threshold
        output["predicted_at"] = predicted_at
        return output

    def predict_frame(
        self,
        frame: pd.DataFrame,
        version: str | None = None,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        loaded = self.load_model(version)
        return self._predict_loaded(frame, loaded, threshold=threshold)

    def predict_with_logging(
        self,
        frame: pd.DataFrame,
        version: str | None = None,
        *,
        source: str = "batch",
        threshold: float | None = None,
        request_id: str | None = None,
        log: bool = True,
    ) -> dict[str, Any]:
        loaded = self.load_model(version)
        predictions = self._predict_loaded(frame, loaded, threshold=threshold)
        request_id = request_id or new_run_id("req")
        if log:
            actual = None
            if TARGET_COLUMN in frame.columns:
                actual = (
                    pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
                    .fillna(-1)
                    .astype(float)
                    .to_numpy()
                )
                actual = [int(v) if v in (0, 1) else None for v in actual]
            append_prediction_log(
                self.config,
                frame,
                feature_columns=list(loaded.bundle.get("feature_columns") or FEATURE_COLUMNS),
                predictions=predictions,
                request_id=request_id,
                source=source,
                model_version=loaded.version,
                actual=actual,
            )
        return {
            "predictions": predictions,
            "model_version": loaded.version,
            "request_id": request_id,
            "logged": bool(log),
        }

    def predict_single(
        self,
        features: dict[str, Any],
        version: str | None = None,
        *,
        source: str = "api",
        request_id: str | None = None,
        log: bool = True,
    ) -> dict[str, Any]:
        frame = pd.DataFrame([features])
        result = self.predict_with_logging(
            frame, version=version, source=source, request_id=request_id, log=log
        )
        record = result["predictions"].iloc[0].to_dict()
        payload = to_builtin(record)
        payload["request_id"] = result["request_id"]
        payload["model_version"] = result["model_version"]
        return payload
