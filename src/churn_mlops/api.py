"""FastAPI inference service for the production churn model."""

from __future__ import annotations

import os
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .config import Config, load_config
from .inference import ModelNotAvailableError, ModelService
from .prediction_log import summarize_prediction_log
from .registry import ModelRegistry, RegistryError
from .utils import new_run_id, to_builtin

ContractType = Literal["month_to_month", "one_year", "two_year"]
PaymentMethod = Literal["electronic_check", "credit_card", "bank_transfer", "mailed_check"]
InternetService = Literal["dsl", "fiber_optic", "none"]
YesNo = Literal["Yes", "No"]


class CustomerFeatures(BaseModel):
    """One customer's raw features. Nullable fields are imputed by the model pipeline."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "age": 34,
                    "tenure_months": 8,
                    "monthly_spend": 89.5,
                    "avg_monthly_usage_hours": 27.4,
                    "support_tickets": 2,
                    "late_payments": 1,
                    "contract_type": "month_to_month",
                    "payment_method": "electronic_check",
                    "internet_service": "fiber_optic",
                    "has_tech_support": "No",
                    "is_autopay": "No",
                    "num_products": 1,
                    "satisfaction_score": 2,
                    "last_login_days": 21,
                }
            ]
        },
    )

    age: float | None = Field(default=None, ge=18, le=85)
    tenure_months: int = Field(ge=0, le=72)
    monthly_spend: float | None = Field(default=None, ge=0, le=1000)
    avg_monthly_usage_hours: float = Field(ge=0, le=200)
    support_tickets: int = Field(ge=0, le=20)
    late_payments: int = Field(ge=0, le=20)
    contract_type: ContractType
    payment_method: PaymentMethod
    internet_service: InternetService
    has_tech_support: YesNo
    is_autopay: YesNo
    num_products: int = Field(ge=1, le=10)
    satisfaction_score: float | None = Field(default=None, ge=1, le=5)
    last_login_days: int = Field(ge=0, le=365)


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    churn_probability: float
    churn_prediction: int
    risk_band: Literal["low", "medium", "high"]
    threshold: float
    predicted_at: str


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    request_id: str
    model_version: str
    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    production_version: str | None
    model_name: str | None


def _as_prediction_response(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "request_id": str(record["request_id"]),
        "model_version": str(record["model_version"]),
        "churn_probability": float(record["churn_probability"]),
        "churn_prediction": int(record["churn_prediction"]),
        "risk_band": str(record["risk_band"]),
        "threshold": float(record["threshold"]),
        "predicted_at": str(record["predicted_at"]),
    }


def create_app(
    config_path: str | os.PathLike[str] | None = None,
    *,
    config: Config | None = None,
    service: ModelService | None = None,
) -> FastAPI:
    cfg = config or load_config(config_path)
    registry = ModelRegistry(cfg)
    model_service = service or ModelService(cfg, registry)

    app = FastAPI(
        title="Churn MLOps Prediction API",
        version=__version__,
        description=(
            "Online scoring for the production customer-churn model. "
            "Predictions are logged for drift and performance monitoring."
        ),
    )
    app.state.config = cfg
    app.state.registry = registry
    app.state.service = model_service

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    def health() -> dict[str, Any]:
        try:
            record = registry.get_production()
        except RegistryError:
            record = None
        if record is None:
            return {
                "status": "degraded",
                "model_loaded": False,
                "production_version": None,
                "model_name": None,
            }
        try:
            loaded = model_service.load_model(record["version"])
        except Exception:  # noqa: BLE001 - health must report, not crash
            return {
                "status": "degraded",
                "model_loaded": False,
                "production_version": record["version"],
                "model_name": record.get("model_name"),
            }
        return {
            "status": "ok",
            "model_loaded": True,
            "production_version": loaded.version,
            "model_name": loaded.bundle.get("model_name"),
        }

    @app.get("/model/info", tags=["model"])
    def model_info() -> dict[str, Any]:
        record = registry.get_production()
        if record is None:
            raise HTTPException(
                status_code=503,
                detail="No production model is registered. Run `churn-mlops run` first.",
            )
        return to_builtin(record)

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(payload: CustomerFeatures) -> dict[str, Any]:
        try:
            result = model_service.predict_single(payload.model_dump(), source="api")
        except ModelNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _as_prediction_response(result)

    @app.post(
        "/predict/batch", response_model=BatchPredictionResponse, tags=["inference"]
    )
    def predict_batch(payload: BatchPredictionRequest) -> dict[str, Any]:
        frame = pd.DataFrame([customer.model_dump() for customer in payload.customers])
        request_id = new_run_id("req")
        try:
            result = model_service.predict_with_logging(
                frame, source="api_batch", request_id=request_id
            )
        except ModelNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        predictions_frame = result["predictions"]
        predictions: list[dict[str, Any]] = []
        for _, row in predictions_frame.iterrows():
            row_dict = to_builtin(row.to_dict())
            row_dict["request_id"] = result["request_id"]
            row_dict["model_version"] = result["model_version"]
            predictions.append(_as_prediction_response(row_dict))
        return {
            "request_id": result["request_id"],
            "model_version": result["model_version"],
            "count": len(predictions),
            "predictions": predictions,
        }

    @app.get("/monitor/summary", tags=["monitoring"])
    def monitor_summary() -> dict[str, Any]:
        return to_builtin(summarize_prediction_log(cfg))

    return app


app = create_app()
