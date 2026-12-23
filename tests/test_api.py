import copy

from fastapi.testclient import TestClient

from churn_mlops.api import create_app

VALID_CUSTOMER = {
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


def test_api_inference_flow_and_prediction_logging(trained_copy):
    config = trained_copy["config"]
    app = create_app(config=config)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        health_body = health.json()
        production = app.state.registry.get_production()
        assert health_body == {
            "status": "ok",
            "model_loaded": True,
            "production_version": production["version"],
            "model_name": production["model_name"],
        }

        info = client.get("/model/info")
        assert info.status_code == 200
        info_body = info.json()
        assert info_body["version"] == production["version"]
        assert info_body["metrics"]["test"]["roc_auc"] == production["metrics"]["test"]["roc_auc"]
        assert info_body["quality_gates"]["passed"] is True

        response = client.post("/predict", json=VALID_CUSTOMER)
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {
            "request_id",
            "model_version",
            "churn_probability",
            "churn_prediction",
            "risk_band",
            "threshold",
            "predicted_at",
        }
        assert body["model_version"] == production["version"]
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["churn_prediction"] in (0, 1)
        assert body["risk_band"] in ("low", "medium", "high")
        assert body["threshold"] == production["threshold"]
        assert body["request_id"].startswith("req-")

        # All three optional nullable fields may be omitted or null.
        optional_null = {**VALID_CUSTOMER, "age": None, "monthly_spend": None}
        optional_null.pop("satisfaction_score")
        second = client.post("/predict", json=optional_null)
        assert second.status_code == 200
        assert second.json()["model_version"] == production["version"]

        batch_payload = {
            "customers": [
                VALID_CUSTOMER,
                {
                    **VALID_CUSTOMER,
                    "contract_type": "two_year",
                    "has_tech_support": "Yes",
                    "is_autopay": "Yes",
                    "satisfaction_score": 5,
                },
            ]
        }
        batch = client.post("/predict/batch", json=batch_payload)
        assert batch.status_code == 200
        batch_body = batch.json()
        assert batch_body["count"] == 2
        assert len(batch_body["predictions"]) == 2
        assert batch_body["model_version"] == production["version"]
        assert batch_body["request_id"].startswith("req-")
        assert all(p["request_id"] == batch_body["request_id"] for p in batch_body["predictions"])
        assert all(p["model_version"] == production["version"] for p in batch_body["predictions"])
        lr_prediction = batch_body["predictions"][1]["churn_probability"]
        assert batch_body["predictions"][0]["churn_probability"] >= lr_prediction

        summary = client.get("/monitor/summary")
        assert summary.status_code == 200
        summary_body = summary.json()
        assert summary_body["total_predictions"] == 4
        assert summary_body["requests"] == 3
        assert summary_body["models"] == {production["version"]: 4}


def test_api_validation_errors_do_not_score_or_log(trained_copy):
    config = trained_copy["config"]
    app = create_app(config=config)
    with TestClient(app) as client:
        invalid_cases = [
            {**VALID_CUSTOMER, "contract_type": "weekly"},
            {**VALID_CUSTOMER, "tenure_months": -1},
            {**VALID_CUSTOMER, "age": 12},
            {**VALID_CUSTOMER, "support_tickets": 1.5},
            {**VALID_CUSTOMER, "unexpected_field": "nope"},
            {key: value for key, value in VALID_CUSTOMER.items() if key != "tenure_months"},
        ]
        for invalid in invalid_cases:
            response = client.post("/predict", json=invalid)
            assert response.status_code == 422, invalid
        assert client.post("/predict/batch", json={"customers": []}).status_code == 422
        assert (
            client.post("/predict/batch", json={"customers": [{"age": 30}]}).status_code == 422
        )
        summary = client.get("/monitor/summary").json()
        assert summary["total_predictions"] == 0


def test_api_returns_503_when_no_production_model_exists(tmp_path, config_factory):
    config = config_factory(tmp_path / "empty")
    app = create_app(config=config)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "degraded",
            "model_loaded": False,
            "production_version": None,
            "model_name": None,
        }
        assert client.get("/model/info").status_code == 503
        response = client.post("/predict", json=copy.deepcopy(VALID_CUSTOMER))
        assert response.status_code == 503
        assert "No production model" in response.json()["detail"]
