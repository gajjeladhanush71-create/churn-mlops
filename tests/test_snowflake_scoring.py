"""Snowflake exporter parity: exported NumPy scorer == sklearn pipeline.

These tests need no Snowflake account — they guarantee the UDF parameters
that deploy/snowflake/register_scoring.py uploads reproduce the champion's
probabilities exactly.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy" / "snowflake"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


exporter = _load_module("snowflake_exporter", DEPLOY_DIR / "export_model_params.py")


def test_exported_scorer_matches_pipeline_probabilities(trained_copy):
    root = trained_copy["root"]
    bundle = joblib.load(root / "models" / "v1" / "model.joblib")
    params = exporter.extract_params(bundle, "v1")

    namespace: dict = {}
    exec(exporter.render_scoring_module(params), namespace)  # noqa: S102 - our own template
    scorer = namespace["make_scorer"](params)

    frame = pd.read_csv(root / "data" / "validated" / "churn.csv")
    expected = bundle["pipeline"].predict_proba(frame)[:, 1]
    actual = scorer(frame)
    assert actual.shape == expected.shape
    assert float(np.max(np.abs(expected - actual))) < 1e-9


def test_generated_scoring_module_shape(trained_copy):
    root = trained_copy["root"]
    bundle = joblib.load(root / "models" / "v1" / "model.joblib")
    params = exporter.extract_params(bundle, "v1")
    namespace: dict = {}
    exec(exporter.render_scoring_module(params), namespace)  # noqa: S102

    frame = pd.read_csv(root / "data" / "validated" / "churn.csv").head(25)
    scored = namespace["score_dataframe"](frame)
    for column in ("churn_probability", "churn_prediction", "risk_band"):
        assert column in scored.columns
    assert scored["churn_probability"].between(0.0, 1.0).all()
    assert set(scored["risk_band"]) <= {"low", "medium", "high"}
    threshold = float(params["threshold"])
    assert (scored["churn_prediction"] == (scored["churn_probability"] >= threshold).astype(int)).all()
    assert 0.0 < threshold < 1.0
    expected_width = len(params["numeric_features"]) + sum(len(c) for c in params["categories"])
    assert len(params["coef"]) == expected_width
