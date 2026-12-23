import numpy as np
import pandas as pd
import pytest

from churn_mlops.data import generate_churn_data
from churn_mlops.inference import ModelNotAvailableError, ModelService, risk_band
from churn_mlops.prediction_log import (
    prediction_log_to_features,
    read_prediction_log,
    summarize_prediction_log,
)
from churn_mlops.schema import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN
from churn_mlops.utils import to_builtin


def _frame(rows=8, seed=101, *, include_id=True, include_target=False):
    full = generate_churn_data(n_rows=rows, seed=seed)
    columns = list(FEATURE_COLUMNS)
    if include_id:
        columns = [ID_COLUMN, *columns]
    if include_target:
        columns.append(TARGET_COLUMN)
    return full.loc[:, columns].copy()


def test_risk_band_thresholds():
    assert risk_band(0.10, 0.40) == "low"
    assert risk_band(0.25, 0.40) == "medium"
    assert risk_band(0.40, 0.40) == "high"
    assert risk_band(0.95, 0.40) == "high"


def test_predict_with_logging_scores_frame_and_writes_log(trained_copy):
    config = trained_copy["config"]
    service = ModelService(config)
    production = service.registry.get_production()
    frame = _frame(rows=10, seed=202)
    frame.loc[0, "age"] = np.nan

    result = service.predict_with_logging(frame, source="pytest", request_id="req-batch-1")
    predictions = result["predictions"]

    assert result["model_version"] == production["version"]
    assert result["request_id"] == "req-batch-1"
    assert result["logged"] is True
    assert len(predictions) == 10
    assert list(predictions.columns) == [
        ID_COLUMN,
        "churn_probability",
        "churn_prediction",
        "risk_band",
        "model_version",
        "threshold",
        "predicted_at",
    ]
    assert predictions["churn_probability"].between(0, 1).all()
    assert predictions["churn_prediction"].isin([0, 1]).all()
    assert predictions["model_version"].eq(production["version"]).all()
    assert predictions["threshold"].eq(production["threshold"]).all()
    assert predictions["risk_band"].isin(["low", "medium", "high"]).all()
    assert (
        (predictions["risk_band"] == "high").astype(int) == predictions["churn_prediction"]
    ).all()
    assert predictions[ID_COLUMN].tolist() == frame[ID_COLUMN].tolist()

    log = read_prediction_log(config)
    assert len(log) == 10
    assert log["request_id"].eq("req-batch-1").all()
    assert log["source"].eq("pytest").all()
    assert log["model_version"].eq(production["version"]).all()
    assert log["actual_churn"].isna().all()
    assert list(prediction_log_to_features(log).columns) == FEATURE_COLUMNS
    # Nullable missing values survive the round-trip as null in JSONL.
    assert pd.isna(log.loc[0, "age"])

    summary = summarize_prediction_log(config)
    assert summary["total_predictions"] == 10
    assert summary["requests"] == 1
    assert summary["labeled_predictions"] == 0
    assert summary["labeled_accuracy"] is None


def test_predict_with_logging_records_actual_labels(trained_copy):
    config = trained_copy["config"]
    service = ModelService(config)
    frame = _frame(rows=12, seed=303, include_target=True)

    result = service.predict_with_logging(frame, source="pytest", request_id="req-labels")
    assert result["logged"] is True
    log = read_prediction_log(config)
    assert len(log) == 12
    assert log["actual_churn"].tolist() == frame[TARGET_COLUMN].tolist()

    summary = summarize_prediction_log(config)
    expected_accuracy = (
        log["churn_prediction"].astype(int).to_numpy()
        == log["actual_churn"].astype(int).to_numpy()
    ).mean()
    assert summary["labeled_predictions"] == 12
    assert summary["actual_churn_rate"] == pytest.approx(frame[TARGET_COLUMN].mean(), abs=1e-6)
    assert summary["labeled_accuracy"] == pytest.approx(expected_accuracy, abs=1e-6)


def test_predict_without_logging_or_id_column(trained_copy):
    config = trained_copy["config"]
    service = ModelService(config)
    frame = _frame(rows=4, seed=404, include_id=False)

    result = service.predict_with_logging(frame, source="pytest", log=False)
    assert result["logged"] is False
    assert ID_COLUMN not in result["predictions"].columns
    assert read_prediction_log(config).empty

    override = service.predict_frame(frame, threshold=0.99)
    assert override["threshold"].eq(0.99).all()
    assert override["churn_prediction"].sum() == 0


def test_predict_single_accepts_nullable_missing_fields(trained_copy):
    config = trained_copy["config"]
    service = ModelService(config)
    row = to_builtin(generate_churn_data(n_rows=1, seed=505).iloc[0].to_dict())
    features = {column: row[column] for column in FEATURE_COLUMNS}
    features["age"] = None
    features["monthly_spend"] = None
    features["satisfaction_score"] = None

    prediction = service.predict_single(features, source="pytest", log=False)
    assert prediction["churn_probability"] == pytest.approx(
        prediction["churn_probability"], abs=1e-6
    )
    assert 0.0 <= prediction["churn_probability"] <= 1.0
    assert prediction["churn_prediction"] in (0, 1)
    assert prediction["risk_band"] in ("low", "medium", "high")
    assert prediction["model_version"] == service.registry.get_production()["version"]
    assert prediction["request_id"].startswith("req-")
    assert read_prediction_log(config).empty


def test_predict_rejects_invalid_input(trained_copy):
    config = trained_copy["config"]
    service = ModelService(config)
    row = to_builtin(generate_churn_data(n_rows=1, seed=606).iloc[0].to_dict())
    features = {column: row[column] for column in FEATURE_COLUMNS}

    with pytest.raises(ValueError, match="unknown value"):
        service.predict_single(dict(features, contract_type="weekly"), log=False)
    with pytest.raises(ValueError, match="outside"):
        service.predict_single(dict(features, tenure_months=-1), log=False)
    with pytest.raises(ValueError, match="missing values are not allowed"):
        service.predict_single(dict(features, support_tickets=None), log=False)
    with pytest.raises(ValueError, match="missing required feature columns"):
        service.predict_single(
            {key: value for key, value in features.items() if key != "tenure_months"},
            log=False,
        )
    with pytest.raises(ValueError, match="No rows"):
        service.predict_frame(pd.DataFrame(columns=FEATURE_COLUMNS))


def test_no_production_model_raises_clear_error(tmp_path, config_factory):
    config = config_factory(tmp_path / "empty")
    service = ModelService(config)
    assert service.registry.get_production() is None
    with pytest.raises(ModelNotAvailableError, match="No production model"):
        service.predict_frame(_frame(rows=2, seed=1))
    with pytest.raises(ModelNotAvailableError, match="not found"):
        service.load_model("v99")
