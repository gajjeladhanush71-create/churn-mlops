# Snowflake deployment

Deploy the churn-mlops artifacts into Snowflake as a `CHURN_MLOPS` database:

| Schema | Objects |
|---|---|
| `DATA` | `CUSTOMERS_RAW`, `CUSTOMERS_VALIDATED`, `DRIFT_BATCH` tables + `VW_CHURN_BY_CONTRACT`, `VW_DRIFT_BATCH_SUMMARY` views |
| `MONITORING` | `PREDICTION_LOG` table (flattened `monitoring/predictions.jsonl`) + `VW_PREDICTION_SUMMARY` |
| `MODELS` | `MODEL_REGISTRY`, `EVALUATION_METRICS` (long form), `VW_LATEST_MODEL`, `VW_EVALUATION_PIVOT`, `MODEL_STAGE`, and the permanent **`CHURN_SCORE` UDF** |

The UDF scores customers inside Snowflake using parameters exported from the
production sklearn pipeline (`scoring_udf.py`, pure numpy/pandas — no pickle
in the warehouse). It returns the same `churn_probability`,
`churn_prediction` and `risk_band` as the FastAPI service.

## Prerequisites

```powershell
python -m pip install -r deploy/snowflake/requirements-snowflake.txt
```

Your Snowflake user needs privileges to create a database/schema/tables
(`01_setup.sql` also creates an `XSMALL` warehouse `CHURN_WH`; point
`SNOWFLAKE_WAREHOUSE` at an existing warehouse to skip that). If your account
uses MFA / key-pair auth, adapt the `connect()` helpers to your method —
nothing else changes.

## Connection settings (environment variables — never commit secrets)

| Variable | Required | Example |
|---|---|---|
| `SNOWFLAKE_ACCOUNT` | yes | `abc12345.us-east-1` (from your account URL) |
| `SNOWFLAKE_USER` | yes | `DHANUSH` |
| `SNOWFLAKE_PASSWORD` | yes | your password |
| `SNOWFLAKE_WAREHOUSE` | no | `CHURN_WH` (default) |
| `SNOWFLAKE_DATABASE` | no | `CHURN_MLOPS` (default) |
| `SNOWFLAKE_ROLE` | no | e.g. `SYSADMIN` |

Set them in the shell that runs the commands, e.g. PowerShell:

```powershell
$env:SNOWFLAKE_ACCOUNT = "abc12345.us-east-1"
$env:SNOWFLAKE_USER = "DHANUSH"
$env:SNOWFLAKE_PASSWORD = "..."
```

## Steps

```powershell
# 1. Preview the load (no connection needed)
python deploy/snowflake/load_to_snowflake.py

# 2. Create objects, load tables, apply views
python deploy/snowflake/load_to_snowflake.py --execute

# 3. Preview + register the scoring UDF
python deploy/snowflake/register_scoring.py
python deploy/snowflake/register_scoring.py --execute

# 4. Verify in a Snowflake worksheet: run verify.sql
```

## After every retrain / promotion

The registry, evaluation metrics and prediction log refresh by re-running
step 2. The UDF parameters must be regenerated whenever the champion changes:

```powershell
python deploy/snowflake/export_model_params.py --version v2
python deploy/snowflake/register_scoring.py --execute
```

`export_model_params.py` refuses to write output unless the exported scorer
matches `pipeline.predict_proba` on the validated dataset (max diff ≤ 1e-6;
currently 0.0 on 12,000 rows). The parity logic is covered by
`tests/test_snowflake_scoring.py` in CI — no Snowflake account needed.

## Scoring example

```sql
SELECT s.CHURN_PROBABILITY, s.CHURN_PREDICTION, s.RISK_BAND
FROM CHURN_MLOPS.DATA.CUSTOMERS_VALIDATED c,
LATERAL TABLE(CHURN_MLOPS.MODELS.CHURN_SCORE(
    c.AGE, c.TENURE_MONTHS, c.MONTHLY_SPEND, c.AVG_MONTHLY_USAGE_HOURS,
    c.SUPPORT_TICKETS, c.LATE_PAYMENTS,
    c.CONTRACT_TYPE, c.PAYMENT_METHOD, c.INTERNET_SERVICE,
    c.HAS_TECH_SUPPORT, c.IS_AUTOPAY,
    c.NUM_PRODUCTS, c.SATISFACTION_SCORE, c.LAST_LOGIN_DAYS
)) s
LIMIT 10;
```
