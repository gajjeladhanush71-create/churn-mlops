"""Register the exported churn scorer as a permanent Snowflake UDF.

Creates ``CHURN_MLOPS.MODELS.CHURN_SCORE`` — a vectorized Python UDF that
takes the 14 contract features and returns
``(churn_probability FLOAT, churn_prediction INT, risk_band VARCHAR)``
using the parameters baked into ``scoring_udf.py`` (regenerate with
``export_model_params.py`` after every retrain).

Usage:
    python deploy/snowflake/register_scoring.py            # dry-run plan
    python deploy/snowflake/register_scoring.py --execute  # register + smoke test

Connection settings come from SNOWFLAKE_* environment variables.
Requires: pip install -r deploy/snowflake/requirements-snowflake.txt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from scoring_udf import PARAMS, churn_score_vec, score_dataframe  # noqa: E402

HIGH_RISK_ROW = {
    "age": 29,
    "tenure_months": 4,
    "monthly_spend": 96.0,
    "avg_monthly_usage_hours": 18.5,
    "support_tickets": 4,
    "late_payments": 3,
    "contract_type": "month_to_month",
    "payment_method": "electronic_check",
    "internet_service": "fiber_optic",
    "has_tech_support": "No",
    "is_autopay": "No",
    "num_products": 1,
    "satisfaction_score": 1.4,
    "last_login_days": 35,
}


def session_params() -> dict[str, str]:
    missing = [
        name
        for name in ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD")
        if not os.environ.get(name)
    ]
    if missing:
        raise SystemExit(
            "Missing environment variables: " + ", ".join(missing) + ". "
            "Set them first (see deploy/snowflake/README.md)."
        )
    params = {
        "account": os.environ["SNOWFLAKE_ACCOUNT"],
        "user": os.environ["SNOWFLAKE_USER"],
        "password": os.environ["SNOWFLAKE_PASSWORD"],
        "database": os.environ.get("SNOWFLAKE_DATABASE", "CHURN_MLOPS"),
        "warehouse": os.environ.get("SNOWFLAKE_WAREHOUSE", "CHURN_WH"),
        "schema": "MODELS",
    }
    if os.environ.get("SNOWFLAKE_ROLE"):
        params["role"] = os.environ["SNOWFLAKE_ROLE"]
    return params


def execute_register() -> None:
    from snowflake.snowpark import Session
    from snowflake.snowpark.types import (
        FloatType,
        LongType,
        StringType,
        StructField,
        StructType,
    )

    session = Session.builder.configs(session_params()).create()
    try:
        input_types = [
            FloatType(), LongType(), FloatType(), FloatType(), LongType(), LongType(),
            StringType(), StringType(), StringType(), StringType(), StringType(),
            LongType(), FloatType(), LongType(),
        ]
        return_type = StructType(
            [
                StructField("churn_probability", FloatType()),
                StructField("churn_prediction", LongType()),
                StructField("risk_band", StringType()),
            ]
        )
        common: dict = {
            "name": "CHURN_SCORE",
            "database_name": os.environ.get("SNOWFLAKE_DATABASE", "CHURN_MLOPS"),
            "schema_name": "MODELS",
            "input_types": input_types,
            "return_type": return_type,
            "is_permanent": True,
            "replace": True,
            "stage_location": "CHURN_MLOPS.MODELS.MODEL_STAGE",
            "imports": [str(HERE / "scoring_udf.py")],
        }
        try:
            session.udf.register(churn_score_vec, packages=["pandas", "numpy"], **common)
        except TypeError:
            # Older snowpark versions: pandas/numpy ship with the default runtime.
            session.udf.register(churn_score_vec, **common)
        print("Registered CHURN_MLOPS.MODELS.CHURN_SCORE")

        expected = score_dataframe(_frame()).iloc[0]
        result = session.sql(
            "SELECT CHURN_MLOPS.MODELS.CHURN_SCORE("
            "29, 4, 96.0, 18.5, 4, 3, "
            "'month_to_month', 'electronic_check', 'fiber_optic', 'No', 'No', "
            "1, 1.4, 35) AS result"
        ).collect()[0]["result"]
        print(f"Snowflake UDF high-risk smoke test: {result}")
        print(
            f"Local scorer expectation: probability={expected['churn_probability']:.6f} "
            f"prediction={int(expected['churn_prediction'])} risk_band={expected['risk_band']}"
        )
    finally:
        session.close()


def _frame():
    import pandas as pd

    return pd.DataFrame([HIGH_RISK_ROW])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Actually register (default: dry-run plan)")
    args = parser.parse_args()

    expected = score_dataframe(_frame()).iloc[0]
    print("Snowflake scoring registration plan (dry-run)" if not args.execute else "Registering in Snowflake...")
    print(f"  UDF:        CHURN_MLOPS.MODELS.CHURN_SCORE (permanent, MODELS schema)")
    print(f"  Model:      {PARAMS['model_name']} {PARAMS['version']} (threshold {PARAMS['threshold']})")
    print(f"  Inputs:     14 contract features (contract order)")
    print(f"  Returns:    churn_probability FLOAT, churn_prediction INT, risk_band VARCHAR")
    print(
        f"  Smoke row:  high-risk profile -> p={expected['churn_probability']:.6f}, "
        f"prediction={int(expected['churn_prediction'])}, band={expected['risk_band']}"
    )
    if not args.execute:
        print("\nDry-run only. Re-run with --execute (and SNOWFLAKE_* env vars set) to register.")
        return
    try:
        execute_register()
    except ImportError as exc:
        raise SystemExit(
            "snowflake-snowpark-python is not installed. Run: "
            "pip install -r deploy/snowflake/requirements-snowflake.txt"
        ) from exc


if __name__ == "__main__":
    main()
