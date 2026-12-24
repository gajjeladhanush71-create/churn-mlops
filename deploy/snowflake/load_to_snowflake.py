"""Load churn-mlops artifacts into Snowflake (CHURN_MLOPS database).

Connection settings come from environment variables (never edit secrets
into this file):

    SNOWFLAKE_ACCOUNT   e.g. abc12345.us-east-1 (or your org-account URL host)
    SNOWFLAKE_USER      e.g. DHANUSH
    SNOWFLAKE_PASSWORD  your password (MFA/key-pair users: see README)
    SNOWFLAKE_WAREHOUSE optional, default CHURN_WH
    SNOWFLAKE_DATABASE  optional, default CHURN_MLOPS
    SNOWFLAKE_ROLE      optional

Usage:
    python deploy/snowflake/load_to_snowflake.py            # dry-run plan
    python deploy/snowflake/load_to_snowflake.py --execute   # actually load

Requires: pip install -r deploy/snowflake/requirements-snowflake.txt
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

PREDICTION_COLUMNS = [
    "logged_at", "request_id", "source", "model_version", "row_index",
    "age", "tenure_months", "monthly_spend", "avg_monthly_usage_hours",
    "support_tickets", "late_payments", "contract_type", "payment_method",
    "internet_service", "has_tech_support", "is_autopay", "num_products",
    "satisfaction_score", "last_login_days", "actual_churn",
    "churn_probability", "churn_prediction", "risk_band", "threshold",
    "predicted_at",
]


def split_sql(text: str) -> list[str]:
    """Split a .sql file into executable statements (no semicolons inside literals)."""
    statements = []
    for chunk in text.split(";"):
        lines = [ln for ln in chunk.splitlines() if not ln.strip().startswith("--")]
        statement = "\n".join(lines).strip()
        if statement:
            statements.append(statement)
    return statements


def _parse_ts(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    return parsed.dt.tz_convert(None)


def build_frames(root: Path) -> dict[tuple[str, str, str], pd.DataFrame]:
    """Map (database, schema, table) -> dataframe for every Snowflake target table."""
    frames: dict[tuple[str, str, str], pd.DataFrame] = {}

    for source, schema, table in [
        ("data/raw/churn.csv", "DATA", "CUSTOMERS_RAW"),
        ("data/validated/churn.csv", "DATA", "CUSTOMERS_VALIDATED"),
        ("data/incoming/churn_drift_batch.csv", "DATA", "DRIFT_BATCH"),
    ]:
        path = root / source
        if path.is_file():
            frames[("CHURN_MLOPS", schema, table)] = pd.read_csv(path)

    log_path = root / "monitoring" / "predictions.jsonl"
    if log_path.is_file():
        log = pd.read_json(log_path, lines=True)
        for column in PREDICTION_COLUMNS:
            if column not in log.columns:
                log[column] = pd.NA
        log = log.loc[:, PREDICTION_COLUMNS].copy()
        log["logged_at"] = _parse_ts(log["logged_at"])
        log["predicted_at"] = _parse_ts(log["predicted_at"])
        frames[("CHURN_MLOPS", "MONITORING", "PREDICTION_LOG")] = log
    else:
        frames[("CHURN_MLOPS", "MONITORING", "PREDICTION_LOG")] = pd.DataFrame(
            columns=PREDICTION_COLUMNS
        )

    registry_path = root / "models" / "registry.json"
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        rows = []
        for record in registry.get("models", []):
            test = ((record.get("metrics") or {}).get("test") or {})
            rows.append(
                {
                    "version": record.get("version"),
                    "stage": record.get("stage"),
                    "model_name": record.get("model_name"),
                    "threshold": record.get("threshold"),
                    "test_roc_auc": test.get("roc_auc"),
                    "test_r2": test.get("r2"),
                    "test_f1": test.get("f1"),
                    "test_precision": test.get("precision"),
                    "test_recall": test.get("recall"),
                    "created_at": pd.to_datetime(record.get("created_at"), utc=True),
                    "pipeline_run_id": record.get("pipeline_run_id"),
                }
            )
        registry_df = pd.DataFrame(rows)
        if "created_at" in registry_df.columns:
            registry_df["created_at"] = registry_df["created_at"].dt.tz_convert(None)
        frames[("CHURN_MLOPS", "MODELS", "MODEL_REGISTRY")] = registry_df

    evaluation_path = root / "artifacts" / "reports" / "evaluation.json"
    if evaluation_path.is_file():
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        metric_rows = []
        for split, metrics in (evaluation.get("metrics") or {}).items():
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    metric_rows.append({"split": split, "metric": metric, "value": float(value)})
        frames[("CHURN_MLOPS", "MODELS", "EVALUATION_METRICS")] = pd.DataFrame(metric_rows)

    return frames


def connect() -> Any:
    """Open a Snowflake connection from SNOWFLAKE_* environment variables."""
    import snowflake.connector  # lazy: package is optional for --dry-run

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
    params: dict[str, Any] = {
        "account": os.environ["SNOWFLAKE_ACCOUNT"],
        "user": os.environ["SNOWFLAKE_USER"],
        "password": os.environ["SNOWFLAKE_PASSWORD"],
        "database": os.environ.get("SNOWFLAKE_DATABASE", "CHURN_MLOPS"),
        "warehouse": os.environ.get("SNOWFLAKE_WAREHOUSE", "CHURN_WH"),
    }
    if os.environ.get("SNOWFLAKE_ROLE"):
        params["role"] = os.environ["SNOWFLAKE_ROLE"]
    return snowflake.connector.connect(**params)


def execute_load(frames: dict[tuple[str, str, str], pd.DataFrame]) -> None:
    from snowflake.connector.pandas_tools import write_pandas

    conn = connect()
    try:
        cursor = conn.cursor()
        for statement in split_sql((HERE / "01_setup.sql").read_text(encoding="utf-8")):
            cursor.execute(statement)
        for (database, schema, table), frame in frames.items():
            cursor.execute(f"DELETE FROM {database}.{schema}.{table}")
            if len(frame):
                success, n_chunks, n_rows, _ = write_pandas(
                    conn,
                    frame,
                    table,
                    database=database,
                    schema=schema,
                    auto_create_table=False,
                    overwrite=False,
                )
                print(f"{database}.{schema}.{table}: success={success} rows={n_rows} chunks={n_chunks}")
            else:
                print(f"{database}.{schema}.{table}: 0 rows (skipped insert)")
        for statement in split_sql((HERE / "02_views.sql").read_text(encoding="utf-8")):
            cursor.execute(statement)
        print("views applied from 02_views.sql")
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Actually load (default: dry-run plan)")
    parser.add_argument("--root", default=str(REPO_ROOT), help="Project root (default: repo root)")
    args = parser.parse_args()

    frames = build_frames(Path(args.root))
    print("Snowflake load plan (dry-run)" if not args.execute else "Loading into Snowflake...")
    for (database, schema, table), frame in sorted(frames.items()):
        print(f"  {database}.{schema}.{table:<22} {len(frame):>7,} rows  cols={len(frame.columns)}")
    if not args.execute:
        print("\nDry-run only. Re-run with --execute (and SNOWFLAKE_* env vars set) to load.")
        return
    execute_load(frames)
    print("Done. Verify with deploy/snowflake/verify.sql")


if __name__ == "__main__":
    main()
