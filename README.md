# churn-mlops

An end-to-end, runnable MLOps pipeline for **subscription customer churn**: reproducible data,
data-contract validation, experiment tracking, model selection, quality gates, a versioned model
registry with safe promotion and rollback, an online prediction API, a control-room dashboard,
drift monitoring and drift-triggered retraining.

Everything runs locally with Python — no Docker, cloud account or external tracking server is
required. The dataset is generated deterministically, so the whole demo is reproducible from a
clean checkout.

---

## What is in the box

| Capability | Implementation |
|---|---|
| Reproducible data | Deterministic synthetic churn generator (`data.py`), versioned snapshots + SHA-256 manifests |
| Data contract | 14 schema checks with pass/warn/fail statuses, nullable-field handling, hard failure on bad rows (`validation.py`) |
| Experiment tracking | Local JSON tracker (`mlruns/`) logging params, CV scores, metrics and plots per candidate |
| Training & selection | 3 candidates (`logistic_regression`, `random_forest`, `hist_gradient_boosting`), CV + hyperparameter search, validation threshold tuning for F1 |
| Quality gates | ROC AUC, precision, recall, F1 and train/test overfit-gap thresholds (`config/config.yaml`) |
| Model registry | File-backed registry (`models/registry.json`) with `production` / `candidate` / `rejected` / `archived` stages, semver-like `v1, v2, …` |
| Safe promotion | A candidate is promoted only if **all** gates pass **and** it strictly beats the current champion on the primary metric |
| Serving | FastAPI `/predict`, `/predict/batch`, `/model/info`, `/health`, `/monitor/summary` with Pydantic validation |
| Dashboard | Dark-themed Streamlit control room (`dashboard.py`): Overview with KPI cards, quality gates and candidate comparison; single-customer scoring with a risk gauge; drift monitoring with PSI bars and triggers; registry cards, promote/rollback and evaluation plots; workspace inventory and reset |
| Monitoring | PSI feature drift, prediction-score PSI, missing-rate delta, labeled performance drop, retrain triggers (`monitoring.py`) |
| Retraining | One-command drift simulation → monitoring → retrain on historical + labeled batch → automatic promotion evaluation (also available as buttons in the dashboard) |
| Reset / clean slate | `churn-mlops reset` and the dashboard's **Data & reset** page: preview (dry run), data-only or full scope, confirmation prompt, path-safety checks; source code, config, tests and docs are never touched (`maintenance.py`) |
| Model documentation | Auto-generated model card and 5 evaluation plots per run (dark-themed to match the dashboard) |
| Snowflake deployment | `deploy/snowflake/`: `CHURN_MLOPS` database (customers, drift batch, prediction log, registry, evaluation metrics), reporting views, a permanent `CHURN_SCORE` UDF exported from the champion pipeline (parity-verified, no pickle in the warehouse), and a Streamlit control room for Snowflake (local or Streamlit-in-Snowflake) |
| Tests & CI | 58 pytest tests (unit, integration, API, dashboard AppTest, reset safety, Snowflake exporter parity) and a GitHub Actions workflow with an end-to-end smoke test |

---

## Architecture at a glance

```
                  ┌──────────────────────────── churn-mlops run ───────────────────────────┐
                  │                                                                          │
  synthetic  ──►  ingest ──► validate ──► train_evaluate ──► register ──► production model
  (or CSV)        │          │            │                  │              │
                  ▼          ▼            ▼                  ▼              ▼
             raw snapshot  validated   mlruns/ + reports   models/vN/    FastAPI /predict
             + manifest    snapshot    staging artifacts   registry.json  Streamlit dashboard
                                                             │              │
                                                             ▼              ▼
                                                       champion/candidate  prediction log (JSONL)
                                                                             │
        labeled batch ──► monitor (PSI, performance) ──► retrain recommended? ──► auto-retrain
                                                                                    │
                                                              historical + batch ───┘
```

More detail — including the registry state machine and monitoring maths — is in
[`docs/architecture.md`](docs/architecture.md). Day-2 operations are in
[`docs/runbook.md`](docs/runbook.md).

---

## Quickstart

**Requirements:** Python 3.11+ (verified on Python 3.14 on Windows), ~1 GB disk for the demo.

### Windows PowerShell

```powershell
cd "C:\Users\DHANUSH TEJA\mlops-pipeline"

# Optional but recommended: isolated environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -e ".[dev]"

# Run the whole pipeline (generates data, validates, trains, registers v1)
python -m churn_mlops run

# Show the champion and latest run
python -m churn_mlops status
```

> If the `churn-mlops` command is not on your `PATH` after installation (common on Windows when
> the Python `Scripts` folder is not on `PATH`), use `python -m churn_mlops <command>` instead —
> both entry points are identical. Add the `Scripts` directory to `PATH` to use the short form.

### macOS / Linux

```bash
cd mlops-pipeline
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"
churn-mlops run
churn-mlops status
```

The first run takes roughly 25–40 seconds on a laptop: it generates 12,000 customers, trains and
tunes three model families with 5-fold cross-validation, scores the holdout set and registers the
first passing model as `v1`.

---

## Walkthrough: from data to drift-triggered retraining

All commands below run from the project root. `python -m churn_mlops` and `churn-mlops` are
interchangeable.

### 1. Run the pipeline

```powershell
python -m churn_mlops run
```

Typical output:

```
Pipeline run: pipe-20261223T143100Z-19276e
Status:       SUCCEEDED
Manifest:     artifacts/pipeline_runs/pipe-20261223T143100Z-19276e.json

Stage           Status  Duration  Details
--------------  ------  --------  ------------------------------------------------------------
ingest          passed  0.088s    12000 rows from synthetic
validate        passed  0.092s    passed, 12000 clean rows
train_evaluate  passed  22.749s   logistic_regression ROC AUC=0.9113 F1=0.8034 R2=0.5136
register        passed  0.035s    v1 -> production (First candidate to pass all quality gates)

Production model: v1
Promoted:         yes
Reason:           First candidate to pass all quality gates
```

Flags: `run --refresh-data` regenerates the synthetic raw dataset; `run --input path/to.csv`
trains from your own CSV that follows the data contract.

### 2. Inspect the registry and reports

```powershell
python -m churn_mlops models
python -m churn_mlops status
Get-Content artifacts\reports\model_card.md
```

Key outputs after `run`:

| Path | Contents |
|---|---|
| `data/raw/churn.csv`, `data/raw/snapshots/`, `data/raw/manifest.json` | Raw dataset, content-addressed snapshots and lineage manifest |
| `data/validated/churn.csv`, `data/validated/manifest.json` | Cleaned, contract-validated dataset and manifest |
| `artifacts/reports/validation_report.json` | Per-check data contract report |
| `artifacts/reports/evaluation.json` | Candidate comparison, splits, metrics, gates, feature importance |
| `artifacts/reports/model_card.md`, `artifacts/reports/evaluation_*.json`, `validation_*.json` | Latest reports plus per-run archive |
| `artifacts/staging/<run_id>/` | Staged model, reference profile, evaluation, model card and `plots/` (ROC, PR, calibration, confusion matrix, feature importance) |
| `mlruns/<run_id>-<candidate>.json` | One tracking record per candidate plus the final champion |
| `models/vN/` | Immutable versioned artifacts: `model.joblib`, `reference_profile.json`, `model_card.md`, `evaluation.json`, `feature_importance.csv`, `plots/` |
| `models/registry.json` | Registry index with stages, metrics, quality gates, promotion history |
| `artifacts/pipeline_runs/<run_id>.json`, `latest.json` | Full run manifest with per-stage status, durations and errors |

> **Probability R²:** metrics include `r2 = r2_score(labels, predicted_probability)` (Brier skill vs the
> average churn rate). A benchmark of every candidate and variant ([`docs/r2_comparison.md`](docs/r2_comparison.md),
> dashboard **Test cases** Case 06) found `class_weight="balanced"` cost 0.012 test R² at identical ROC AUC by
> distorting probabilities — so the logistic-regression search now fixes `class_weight=None`, and the champion
> scores **test R² 0.5136** (ROC AUC 0.9113, F1 0.8034).

### 3. Simulate drift and monitor

```powershell
python -m churn_mlops simulate-drift --severity severe
python -m churn_mlops monitor --input data/incoming/churn_drift_batch.csv
```

The simulated batch shifts tenure, satisfaction, contract mix and other drivers — the churn rate
in the batch rises from ~41% to ~92.5%. Monitoring detects covariate shift via population stability
index (PSI) for each feature and for the model's prediction scores, and evaluates labeled
performance when a target column is present:

```
Drifted features: 7/14 (50%)
Prediction-score PSI: 4.5573 (significant); predicted rate 97.75% vs reference 0.50
Retrain recommended: YES
  - 7/14 features drifted (share 50% >= 30%): satisfaction_score, support_tickets, ...
  - Prediction-score PSI 4.557 >= 0.25
```

If no `--input` is given, monitoring analyses the recent rows in `monitoring/predictions.jsonl`
written by the API, CLI batch predictions and dashboard.

### 4. Close the loop: auto-retrain

```powershell
python -m churn_mlops monitor --input data/incoming/churn_drift_batch.csv --auto-retrain
```

When `retrain_recommended` is true and the batch contains `churned` labels, the command:

1. Combines the historical raw dataset with the labeled batch (deduplicating on `customer_id`,
   newest batch row wins) → `data/incoming/retrain_combined.csv`.
2. Re-runs the full pipeline, including validation, training, gates and promotion logic.
3. Promotes the new model to production **only** if it passes all gates and beats the champion.

In the reference run this produced `v2`, which improved test ROC AUC and was promoted
automatically; the previous champion `v1` is archived and can be restored with `rollback`.

> Auto-retraining refuses to run on unlabeled batches. Pass `--input` with a CSV that includes
> the `churned` column.

### 5. Batch scoring from the CLI

```powershell
python -m churn_mlops predict `
  --input data/incoming/churn_drift_batch.csv `
  --output data/incoming/predictions.csv
```

Use `--version v1` to score with a specific registered model, `--threshold 0.5` to override the
decision threshold for this batch, and `--no-log` to skip writing to the prediction log.

### 6. Serve the API and open the dashboard

```powershell
# Terminal 1 — FastAPI on http://127.0.0.1:8000  (interactive docs at /docs)
python -m churn_mlops serve

# Terminal 2 — Streamlit control room on http://127.0.0.1:8501
python -m churn_mlops dashboard
```

Try the API:

```powershell
$body = @{
  age = 34; tenure_months = 8; monthly_spend = 89.5; avg_monthly_usage_hours = 27.4
  support_tickets = 2; late_payments = 1; contract_type = "month_to_month"
  payment_method = "electronic_check"; internet_service = "fiber_optic"
  has_tech_support = "No"; is_autopay = "No"; num_products = 1
  satisfaction_score = 2; last_login_days = 21
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType "application/json" -Body $body
```

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":34,"tenure_months":8,"monthly_spend":89.5,"avg_monthly_usage_hours":27.4,
       "support_tickets":2,"late_payments":1,"contract_type":"month_to_month",
       "payment_method":"electronic_check","internet_service":"fiber_optic",
       "has_tech_support":"No","is_autopay":"No","num_products":1,
       "satisfaction_score":2,"last_login_days":21}'
```

Response:

```json
{
  "request_id": "req-20261223T142442Z-b6ac4d",
  "model_version": "v2",
  "churn_probability": 0.983799,
  "churn_prediction": 1,
  "risk_band": "high",
  "threshold": 0.37,
  "predicted_at": "2026-12-23T14:24:42+00:00"
}
```

The Streamlit dashboard is a dark control room with a themed sidebar and five pages:

| Page | What you can do |
|---|---|
| **Overview** | Champion KPI cards (ROC AUC, PR AUC, R², F1, recall, precision), quality-gate table, candidate comparison with validation-AUC bars and validation R², pipeline stage flow and live prediction-log summary. On a clean workspace it shows the empty state with a **Run the pipeline now** button. |
| **Score a customer** | Quick-fill profiles (high-risk, average, loyal), a 14-field form, and a low/medium/high risk gauge with the decision threshold. Scores go through the same `ModelService` and are written to the prediction log. |
| **Monitoring** | Upload a batch CSV or generate the severe-drift demo in one click, then inspect colored PSI bars per feature with the action-threshold marker, retrain triggers, labeled performance and **Retrain on this batch** when labels are present. |
| **Registry** | Model version cards with stage badges, manual promote / roll back actions, model card, dark evaluation plots, experiment-tracking table and pipeline run history. |
| **Test cases** | Ten explained checks over the live workspace: ingest reproducibility, data contract, validation selection, holdout test incl. probability R², quality gates, the R² benchmark that chose the deployed model, drift monitoring, prediction log, the pytest suite inventory, and reset safety. |
| **Data & reset** | Inventory of generated folders (file counts and sizes), scope selector, confirmation checkbox and a safe **Reset workspace** action. |

### 7. Reset to a clean slate

Remove everything the pipeline writes — data, models, runs, prediction log, reports — without
touching source code, config, tests or docs:

```powershell
python -m churn_mlops reset --dry-run          # preview what would be removed
python -m churn_mlops reset --scope data       # only data/raw, data/validated, data/incoming
python -m churn_mlops reset                    # full reset, asks you to type "reset" to confirm
python -m churn_mlops reset --yes              # full reset without the prompt (scripts / CI)
```

The same flow is available in the dashboard on the **Data & reset** page (pick a scope, tick the
confirmation box, click **Reset workspace**). Every reset target must resolve inside the project
root, otherwise nothing is deleted and the command fails. After a full reset, rerun
`python -m churn_mlops run` or click **Run the pipeline now** on the Overview page to train a fresh
`v1`. `make reset` (or `make clean`) wraps `churn-mlops reset --yes` on Unix-like shells.

---

## CLI reference

Global option: `--config PATH` (must come before the subcommand) or the `CHURN_MLOPS_CONFIG`
environment variable. Default config lookup: `./config/config.yaml`, then the package's project
config.

| Command | What it does |
|---|---|
| `run [--input CSV] [--refresh-data]` | Run `ingest → validate → train_evaluate → register`; prints stage table and promotion summary. Exit code 1 if a stage fails. |
| `generate-data [--rows N] [--seed N] [--drift 0..1] [--id-prefix P] [--output CSV]` | Write a synthetic dataset (defaults: 12,000 rows, seed 42). |
| `validate [--input CSV]` | Validate a CSV against the data contract and write `validation_report.json`. |
| `predict --input CSV --output CSV [--version vN] [--threshold T] [--no-log]` | Batch score with the production or specified model. |
| `models` | List registered versions with stage, threshold and test metrics. |
| `status` | Show champion, latest pipeline run, prediction-log summary and last monitoring verdict. |
| `promote --version vN [--force] [--reason TEXT]` | Manually promote an existing version. `--force` bypasses failed quality gates (recorded in history). |
| `rollback [--version vN]` | Restore the previous production model (or a specific archived version). |
| `monitor [--input CSV] [--limit N] [--json] [--auto-retrain]` | Drift + performance report from a labeled batch or the prediction log; optionally retrain. |
| `simulate-drift [--rows N] [--seed N] [--severity moderate\|severe] [--output CSV]` | Write a drifted, labeled demo batch to `data/incoming/churn_drift_batch.csv`. |
| `reset [--scope full\|data] [--yes] [--dry-run]` | Preview or remove generated state: `full` deletes `data/`, `models/`, `mlruns/`, `monitoring/` and `artifacts/`; `data` deletes only `data/raw`, `data/validated` and `data/incoming`. Asks for confirmation unless `--yes`. |
| `serve [--host H] [--port P] [--reload]` | Start the FastAPI service with Uvicorn. |
| `dashboard [--host H] [--port P]` | Start the Streamlit control room. |

### API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | `ok` when a production model loads, otherwise `degraded` (HTTP 200 so orchestrators can probe readiness state). |
| `GET` | `/model/info` | Full registry record for the production model (metrics, gates, promotion info). Returns 503 when no production model exists. |
| `POST` | `/predict` | Score one customer. Returns probability, 0/1 decision, risk band, threshold, model version and request ID. Invalid input → 422; no model → 503. |
| `POST` | `/predict/batch` | Score 1–1000 customers in one request (`{"customers": [...]}`); all rows share one request ID and are logged. |
| `GET` | `/monitor/summary` | Prediction-log summary: totals, model/source breakdown, mean probability, labeled accuracy. |
| `GET` | `/docs` | Interactive OpenAPI documentation. |

**Input contract** (`CustomerFeatures`): `age` (18–85, nullable), `tenure_months` (0–72),
`monthly_spend` (0–1000, nullable), `avg_monthly_usage_hours` (0–200), `support_tickets` (0–20),
`late_payments` (0–20), `contract_type` (`month_to_month|one_year|two_year`), `payment_method`
(`electronic_check|credit_card|bank_transfer|mailed_check`), `internet_service`
(`dsl|fiber_optic|none`), `has_tech_support` (`Yes|No`), `is_autopay` (`Yes|No`), `num_products`
(1–10), `satisfaction_score` (1–5, nullable), `last_login_days` (0–365). Extra fields are rejected.
Nullable fields are imputed inside the fitted pipeline. The same rules are enforced by the batch
CLI/dashboard validator (`validate_features_for_inference`).

**Risk bands:** `high` = probability ≥ decision threshold (equals `churn_prediction == 1`);
`medium` = probability ≥ 50% of the threshold; `low` otherwise.

---

## Repository layout

```
config/config.yaml             Central configuration (data, training, gates, registry, monitoring)
src/churn_mlops/
  data.py                      Synthetic generator + retrain dataset assembly
  validation.py                Data contract and inference feature validation
  schema.py                    Column lists, ranges, allowed categories
  modeling.py                  Candidate training, threshold tuning, metrics, quality gates
  tracking.py                  Local JSON experiment tracker
  registry.py                  File-backed model registry with promotion/rollback
  profiles.py                  Reference profile + PSI primitives
  reporting.py                 Dark-themed plots and model card generation
  pipeline.py                  Stage orchestration, retraining, run manifests
  inference.py                 ModelService (load, predict single/batch, logging)
  prediction_log.py            Append-only JSONL log + summaries
  monitoring.py                Drift/performance monitoring + retrain triggers
  maintenance.py               Safe workspace inventory + reset (full / data scopes)
  api.py                       FastAPI app factory
  dashboard.py                 Streamlit control room (5 pages, custom CSS/theme)
  cli.py                       argparse CLI
  config.py, utils.py          Config loading and shared helpers
tests/                         58 pytest tests
.streamlit/config.toml         Dark Streamlit theme + headless server settings
docs/architecture.md           Deeper design notes
docs/runbook.md                Operational procedures
Dockerfile, docker-compose.yml Container images for API + dashboard
.github/workflows/ci.yml       Tests + end-to-end smoke on Ubuntu
```

---

## Configuration

Everything is driven by [`config/config.yaml`](config/config.yaml). Relative paths resolve against
the project root (the parent of the `config/` directory). Frequently tuned settings:

| Key | Default | Meaning |
|---|---|---|
| `data.synthetic.n_rows` / `seed` | `12000` / `42` | Size and reproducibility of the generated dataset |
| `data.split.test_size`, `val_size` | `0.15`, `0.15` | Stratified holdout fractions (remaining 70% is train) |
| `data.validation.*` | `min_rows 1000`, `max_duplicate_rate 0.005`, `max_missing_fraction 0.05`, churn rate 5–60% | Data contract limits |
| `training.candidates` | all three | Model families to compare |
| `training.search_iterations` | 8 / 6 / 6 | Random-search iterations per candidate |
| `training.threshold` | metric `f1`, 0.20–0.80 step 0.01 | Decision threshold tuned on the validation split |
| `quality_gates.*` | AUC ≥ 0.78, precision ≥ 0.45, recall ≥ 0.60, F1 ≥ 0.55, overfit gap ≤ 0.10 | Promotion gates |
| `registry.primary_metric` | `roc_auc` | Metric used to compare candidate vs champion |
| `registry.min_improvement` | `0.0` | Required margin over champion; ties never promote |
| `monitoring.psi_moderate` / `psi_significant` | `0.10` / `0.25` | PSI severity labels (`stable` / `moderate` / `significant`) |
| `monitoring.drift_action_threshold` | `0.20` | PSI at or above which a feature or prediction score is counted as drifted |
| `monitoring.retrain_drift_share` | `0.30` | Share of features drifted (PSI ≥ `drift_action_threshold` or missing-rate shift) that triggers retraining |
| `monitoring.retrain_prediction_psi` | `0.25` | Prediction-score PSI that triggers retraining |
| `monitoring.max_performance_drop` | `0.05` | Labeled ROC AUC drop vs reference test AUC that triggers retraining |
| `monitoring.missing_rate_delta_threshold` | `0.10` | Missing-rate change that marks a feature drifted |
| `simulation.drift_rows` / `drift_seed` | `800` / `2025` | Demo drift batch |

Use an alternative config without touching the default: `churn-mlops --config path.yaml run` or
set `CHURN_MLOPS_CONFIG` (honoured by CLI, API and dashboard; see `.env.example`).

---

## Testing

```powershell
python -m pytest -q
```

The suite uses isolated temporary projects with small datasets and reduced CV/search budgets, and
covers:

- **Data generation** — determinism, schema ranges, drift shift, retrain de-duplication.
- **Validation** — contract pass/fail cases, duplicate tolerance, optional missingness, inference
  validation edge cases.
- **Modeling** — threshold selection, metrics, confusion matrix, quality gate math.
- **Registry** — first promotion, tie/lower rejection, improvement margin, gate rejection, manual
  promote/force, rollback, error cases.
- **Pipeline** — full run artifacts/lineage/reports/tracking, identical rerun tie not promoting,
  gate failure rejection, validation failure persistence, monitor + auto-retrain.
- **Inference** — batch logging, labeled accuracy, threshold override, nullable fields, error cases.
- **Monitoring** — PSI maths, stable vs drifted batches, prediction-log source, unlabeled batches.
- **API** — health/info/predict/batch/summary, validation errors, 503 without a model.
- **Reset & maintenance** — inventory without side effects, full vs data scopes, dry run, rejection of
  unknown scopes and out-of-root targets before any deletion, no directory re-creation from read
  helpers, CLI dry-run / prompt / `--yes` flows.
- **Dashboard** — headless `AppTest` rendering of every page, preset + form scoring (prediction logged),
  full reset through the Data & reset page with the empty Overview afterwards, data-only reset keeping
  the registry.

Expected result: `58 passed` (one harmless Starlette `httpx2` deprecation warning).

---

## Snowflake deployment

`deploy/snowflake/` mirrors the project into a Snowflake `CHURN_MLOPS`
database (schemas `DATA`, `MONITORING`, `MODELS`) and registers the champion
as a permanent vectorized UDF, `MODELS.CHURN_SCORE`, returning
`churn_probability / churn_prediction / risk_band` — the same outputs as the
FastAPI service. The sklearn pipeline is exported to pure NumPy parameters
(imputer/scaler/one-hot/coefficients, parity-checked) because pickles are not
loaded inside Snowflake UDFs. Connection settings come from `SNOWFLAKE_*`
environment variables; run
`python deploy/snowflake/load_to_snowflake.py --execute` then
`python deploy/snowflake/register_scoring.py --execute`. A Streamlit control
room (`deploy/snowflake/streamlit_app.py`) serves the same objects locally or
as a Streamlit-in-Snowflake app. Full guide:
[`deploy/snowflake/README.md`](deploy/snowflake/README.md).

## Docker and CI

The Dockerfile installs the package and runs the API as a non-root user with a health check:

```bash
docker build -t churn-mlops .
# Run the pipeline once so ./models contains a production model, then:
docker compose up --build
```

`docker-compose.yml` runs the API (`:8000`) and dashboard (`:8501`) with `./models`,
`./monitoring`, `./artifacts`, `./mlruns` and `./config` mounted; the image also copies
`.streamlit/` so the dashboard keeps its dark theme inside the container. The GitHub Actions workflow
(`.github/workflows/ci.yml`) installs the project, runs `pytest`, then executes the full pipeline,
generates a severe drift batch, runs `monitor --auto-retrain`, verifies `reset --dry-run` and a
`reset --scope data --yes` that keeps `models/registry.json`, and uploads artifacts.

A `Makefile` with the same common commands (`run`, `test`, `drift`, `monitor`, `serve`, `dashboard`,
`reset`/`clean`) is included for Unix-like shells.

---

## Design notes and limitations

- **Synthetic data:** the generator models realistic churn drivers (contract type, tenure,
  satisfaction, support tickets, spend, usage, late payments) with tuned noise. It exists so the
  project runs standalone; it is not evidence of real-world churn performance. Replace it with real
  data via `run --input` after matching the schema.
- **Local tracker and registry:** deliberately file-based so there are no external services to
  run. The interfaces (`LocalTracker`, `ModelRegistry`, `ModelService`) are small and can be
  swapped for MLflow/Feast/a database-backed registry in production.
- **Threshold tuning:** the threshold maximises F1 on the validation split, which favours recall
  and raises the predicted positive rate above the base churn rate. Change
  `training.threshold.metric` or the search range to trade precision for recall.
- **Prediction log is a local JSONL file:** suitable for a single host/demo. In production, ship
  logs to a warehouse or stream processor and compute metrics there.
- **Docker was not executed in the authoring environment** (Docker is unavailable there); the
  images and compose file are provided as standard packaging and should be smoke-tested where
  Docker exists.
- **No authentication on the API/dashboard:** put them behind a gateway with authN/authZ, TLS and
  rate limiting before exposing them.
- **Simulated drift is covariate + label shift generated by the same synthetic process.** The
  monitoring pipeline is agnostic to the data source and can be pointed at real batches.
- **Retraining uses a naive combined dataset** (history + labeled batch, newest wins) and does not
  weight recent data more heavily. Production systems should add time-decay weighting, a frozen
  evaluation set, and human approval for high-impact promotions.

---

## Troubleshooting

| Symptom | Resolution |
|---|---|
| `Config file not found` | Run commands from the project root, pass `--config`, or set `CHURN_MLOPS_CONFIG`. |
| `churn-mlops` is not recognized | Use `python -m churn_mlops ...` or add your Python `Scripts` directory to `PATH`. |
| `No production model is registered` | Run `python -m churn_mlops run` first; the API returns 503 until a champion exists. |
| `Data validation failed` | Inspect `artifacts/reports/validation_report.json`; the CLI error lists the failed checks. |
| Monitoring says retrain recommended but nothing retrains | Auto-retrain needs a labeled CSV via `--input` (with the `churned` column). |
| `Prediction log is empty` when monitoring without `--input` | Score some rows through the API, dashboard, or `predict` (without `--no-log`) first. |
| Want a clean slate | `python -m churn_mlops reset --dry-run` to preview, then `python -m churn_mlops reset` (or use the dashboard's **Data & reset** page / `make reset`) and rerun with `python -m churn_mlops run`. |
| Dashboard shows "No production model yet" after a run | The dashboard reads fresh state on every page load. Make sure it runs from the project root (or the same `CHURN_MLOPS_CONFIG`); after a full reset, click **Run the pipeline now** on Overview. |
