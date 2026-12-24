# Runbook

Operational procedures for the churn MLOps pipeline. Commands assume the project root as the
working directory; `python -m churn_mlops` and the installed `churn-mlops` entry point are
equivalent. `$cfg` in examples stands for an optional `--config path\to\config.yaml`.

## 1. First-time setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m churn_mlops run
python -m churn_mlops status
```

Acceptance checks for a healthy first deployment:

- `run` exits 0 with all four stages `passed`.
- `status` shows a production version and its test metrics.
- `models/v1/model.joblib`, `models/v1/reference_profile.json`, `models/v1/model_card.md` and
  `models/registry.json` exist.
- `artifacts/reports/` contains `validation_report.json`, `evaluation.json`, `model_card.md` and
  `plots/` under the staging directory.
- `python -m pytest -q` reports `57 passed`.
- `python -m churn_mlops reset --dry-run` lists the generated folders it would clean.

## 2. Routine pipeline run

Run when new labeled data arrives, on a schedule, or after a code/config change.

```powershell
# Train from the canonical raw dataset (regenerate it first with --refresh-data if desired)
python -m churn_mlops run

# Or train from a new CSV that follows the data contract
python -m churn_mlops run --input data\incoming\snapshot_2026_12.csv
```

What to check afterwards:

| Check | Command / file |
|---|---|
| Run status and stage timings | `artifacts/pipeline_runs/latest.json` or `churn-mlops status` |
| Candidate vs champion outcome | manifest `summary.promoted`, `summary.promotion_reason` |
| Data contract | `artifacts/reports/validation_report.json` |
| Candidate comparison | `artifacts/reports/evaluation.json` (`candidates`, `quality_gates`) |
| Model card | `artifacts/reports/model_card.md` |
| Registry state | `churn-mlops models` or `models/registry.json` |

Exit code 1 means a stage failed; the failed stage and error are in the manifest and printed by the
CLI. A succeeded run does **not** imply promotion: check `promoted` in the summary.

## 3. Promotion and rollback

### Automatic promotion

Handled by `register` inside every pipeline run. A model is promoted only when all quality gates
pass and it strictly beats the champion on `registry.primary_metric` by at least
`registry.min_improvement`. No action needed; confirm with `churn-mlops models`.

### Manual promotion of a candidate or rejected model

Use when a model passed gates but lost on the primary metric (e.g. better recall/calibration at a
business-relevant operating point), or after explicit risk sign-off.

```powershell
python -m churn_mlops models
python -m churn_mlops promote --version v2 --reason "Approved by retention team: recall gain outweighs AUC delta"

# Only with documented risk sign-off; bypasses failed quality gates and is flagged in history
python -m churn_mlops promote --version v3 --force --reason "Incident 123: risk sign-off attached"
```

The previous champion is archived automatically. The API, CLI and dashboard pick up the new
production version on the next request (model bundles are cached per version, the registry is read
on every lookup).

### Rollback

```powershell
# Restore the model that was production before the current champion
python -m churn_mlops rollback

# Restore a specific archived version
python -m churn_mlops rollback --version v1
```

Rollback refuses to restore a model that failed quality gates (the archive is normally a former
champion, so this is rare); promote it with `--force` if that is truly intended. Verify with
`churn-mlops status`, `GET /health` and `GET /model/info`.

### Post-promotion verification checklist

1. `churn-mlops status` shows the expected production version.
2. `GET /health` returns `status: "ok"` with the same `production_version`.
3. Score one known customer through `/predict` and confirm the `model_version`.
4. Run `churn-mlops monitor --input <recent labeled batch>` and confirm no unexpected performance
   drop against the new reference.
5. If anything is wrong, roll back immediately (previous section) and investigate offline.

## 4. Monitoring and drift response

### Regular monitoring

```powershell
# Analyze a labeled batch CSV (recommended: the batch includes the churned column)
python -m churn_mlops monitor --input data\incoming\batch_2026_12.csv

# Analyze recent production predictions from the API/CLI/dashboard log (unlabeled)
python -m churn_mlops monitor --limit 5000

# Full JSON report for automation
python -m churn_mlops monitor --input data\incoming\batch.csv --json
```

Reports are written to `artifacts/reports/monitoring_report.json` and archived as
`monitoring_<report_id>.json`. The dashboard **Monitoring** page displays the latest report as
colored PSI bars with the action-threshold marker, retrain-trigger checklist and labeled performance;
it accepts CSV uploads, can generate the severe-drift demo in one click, and offers **Retrain on this
batch** when the analysed batch carries `churned` labels.

### Interpreting the report

| Signal | Threshold (default) | Meaning |
|---|---|---|
| Feature `status` | `moderate` ≥ 0.10, `significant` ≥ 0.25 PSI | Severity labels for a single feature |
| Feature `drifted` | PSI ≥ 0.20 (`drift_action_threshold`) or missing-rate delta ≥ 0.10 | Counts toward the drift share |
| Drift share trigger | drifted features / evaluated ≥ 0.30 | Broad covariate shift |
| Prediction-score PSI trigger | ≥ 0.25 | Model output distribution moved |
| Performance drop trigger | labeled ROC AUC drop > 0.05 vs reference test AUC | Possible concept drift or quality regression |

`retrain_recommended` is true when any trigger fires, and `reasons` explains which ones.

### Drift response playbook

1. **Confirm the data.** Check batch size, row counts, label share (`current.labeled_rows`) and
   whether the batch comes from the expected population. Uploads with only a few rows produce noisy
   PSI; prefer ≥ 500 rows.
2. **Look at what drifted.** `features` is sorted by PSI. Common benign causes: a pricing change
   (`monthly_spend`), a campaign shifting `contract_type`, a tracking outage changing missingness.
   A single feature with a business explanation may not require retraining.
3. **Check labeled performance** if labels exist. A large ROC AUC drop is the strongest signal.
4. **Retrain when justified** (labels available and batch truly represents the new population):

   ```powershell
   python -m churn_mlops monitor --input data\incoming\batch.csv --auto-retrain
   ```

   This builds `data/incoming/retrain_combined.csv` (history + batch, newest row per `customer_id`),
   reruns the pipeline and promotes the new model only if it passes gates and beats the champion.

5. **Verify the outcome.**
   - `churn-mlops status` → new production version (or unchanged if it did not beat the champion).
   - `artifacts/pipeline_runs/latest.json` → `summary.promotion_reason`.
   - `artifacts/reports/monitoring_report.json` was produced **before** retraining and refers to
     the previous production model; rerun monitoring against the new model on a fresh batch to
     confirm improvement.
6. **If the retrained model is worse in reality**, `churn-mlops rollback`.
7. **If the batch has no labels**, auto-retrain refuses. Score it through the pipeline to log
   predictions (with `churned` if labels arrive later: `churn-mlops predict --input labeled.csv
   --output preds.csv` records `actual_churn` in the log), or wait for labels and monitor with
   `--input`.

### Demo: simulate drift end to end

```powershell
python -m churn_mlops simulate-drift --severity severe
python -m churn_mlops monitor --input data\incoming\churn_drift_batch.csv
python -m churn_mlops monitor --input data\incoming\churn_drift_batch.csv --auto-retrain
```

Use `--severity moderate` for a milder shift, `--rows` and `--seed` to vary the batch.

## 5. Serving operations

### Start / stop

```powershell
python -m churn_mlops serve --host 127.0.0.1 --port 8000      # API + /docs
python -m churn_mlops dashboard --host 127.0.0.1 --port 8501  # Streamlit
```

The API loads models lazily and re-reads the registry per request, so no restart is required after
promotion, rollback or retraining. Restart only after dependency or config file changes. Use
`CHURN_MLOPS_CONFIG` (or `--config` on the CLI) to point at a non-default config; `serve --reload`
sets the environment for the reloaded process.

### Dashboard control room

`python -m churn_mlops dashboard` serves a dark-themed Streamlit app on http://127.0.0.1:8501.
The sidebar shows the live champion, last pipeline run, prediction count and registered versions;
the main area has five pages:

| Page | Actions |
|---|---|
| **Overview** | Champion KPI cards, quality gates, candidate comparison, latest run stages and prediction-log summary. Offers **Run the pipeline now** / **Re-run pipeline** (same pipeline as `churn-mlops run`). |
| **Score a customer** | Quick-fill presets (high-risk, average, loyal), 14-field contract form, churn-probability gauge with threshold and risk band. Each submission appends to `monitoring/predictions.jsonl`. |
| **Monitoring** | Upload a batch CSV or generate the drift demo, inspect PSI bars and triggers, download the JSON report, and **Retrain on this batch** when labels exist (same as `monitor --auto-retrain`). |
| **Registry** | Version cards, **Promote to production** / **Roll back to previous**, model card, dark evaluation plots, experiment tracking and pipeline run history. |
| **Data & reset** | Workspace inventory, reset scope (`full` or `data`), confirmation checkbox and **Reset workspace**. |

The dashboard keeps model bundles cached per production version + artifact checksum and clears its
caches after a pipeline run, promotion, rollback or reset, so no restart is needed after those
actions. Restart only after dependency, code or theme changes. It never creates generated folders
just by viewing a page, so it is safe to browse after a reset.

### Health checks

- `GET /health` → HTTP 200. `status: "ok"` and `model_loaded: true` when a production model can be
  loaded; `status: "degraded"` with `model_loaded: false` otherwise (no production model or a
  corrupt/missing artifact). Alert on `status != "ok"`.
- `GET /model/info` → 503 if no production model exists; otherwise the full registry record,
  useful to confirm which model version, threshold and gates are live.
- `GET /monitor/summary` → prediction log totals; 503 never returned, but an empty log yields zeros.

### Common serving failure modes

| Symptom | Likely cause | Action |
|---|---|---|
| `/health` degraded, `production_version: null` | No champion registered | `churn-mlops run`; check the manifest for gate failures |
| `/health` degraded with a version present | `model.joblib` missing or incompatible (e.g. different scikit-learn major version) | Check `models/vN/`, reinstall the pinned environment, or roll back to a working version |
| `/predict` returns 503 | No production model, or artifact load failure | Same as above |
| `/predict` returns 422 | Request violates the feature contract (range, category, missing required field, extra field) | Read `detail`; fix the client payload |
| Predictions still show the old `model_version` | Registry not updated, or request hit a different project/config root | `churn-mlops models`; check `CHURN_MLOPS_CONFIG` and working directory |
| Dashboard shows "No production model yet" | Dashboard started from a different config/root, workspace was reset, or no run yet | Start from the project root or set `CHURN_MLOPS_CONFIG`; click **Run the pipeline now** on the Overview page (the dashboard rereads state on every page load) |

### Prediction log growth

`monitoring/predictions.jsonl` grows without bound. For the local demo this is fine; in a
long-running deployment, rotate or ship it periodically:

```powershell
# Archive the current log and start fresh (keeps the last monitoring report intact)
Move-Item monitoring\predictions.jsonl monitoring\predictions_$(Get-Date -Format yyyyMMdd_HHmmss).jsonl
```

Note that monitoring without `--input` only sees rows for the current production model version.

## 6. Failure playbooks

### Pipeline failed at `ingest`

- Check `error` in `artifacts/pipeline_runs/latest.json`.
- `FileNotFoundError` for `--input`: path is resolved relative to the current directory; use an
  absolute path or fix the typo.
- `data.source` is not `synthetic` and the raw file is missing: restore the raw file or run with
  `--input`.

### Pipeline failed at `validate`

1. Open `artifacts/reports/validation_report.json`; every failed check lists the offending count
   and examples (e.g. unknown categories).
2. `churn-mlops validate --input <file>` runs validation standalone without training.
3. Fix the upstream data, or adjust thresholds in `data.validation` only with data-owner approval.
   Never bypass validation for production data.

Typical causes: schema drift (renamed/missing columns), unexpected category values, integer columns
with decimals, too many duplicate `customer_id`s above 0.5%, missing values above 5% in nullable
fields, target rate outside 5–60%, fewer rows than `min_rows`.

### Pipeline failed at `train_evaluate`

- Usually configuration: unknown candidate name, duplicate candidates, bad threshold range, or
  `data.validation.min_rows` too low for the split. The error is in the manifest stage entry.
- `memory`/time issues: reduce `training.candidates`, `search_iterations`, `cv_folds`, or set
  `training.n_jobs: 1`.

### Candidate rejected or not promoted (run succeeded)

- `quality_gates_passed: false` → `candidate_stage: rejected`. Inspect
  `artifacts/reports/evaluation.json` → `quality_gates.gates` for the failing metric. Improve data
  or features; do not lower gates casually.
- `candidate_stage: candidate` with reason "did not beat champion" → expected when a new run does
  not improve the primary metric. Production is unchanged. Promote manually only with justification.

### Registry problems

- `Registry file is malformed` → restore `models/registry.json` from backup; model directories
  `models/vN/` are immutable and can be re-registered only by new runs. Keep the `models/`
  directory backed up with its registry.
- `Model directory already exists` → a previous registration partially completed; inspect
  `models/` and the registry before removing anything manually.
- Never hand-edit stages in `registry.json` while the API is serving; use `promote`/`rollback`.

### Monitoring errors

| Error | Resolution |
|---|---|
| `Prediction log is empty` | Pass `--input`, or score data through the API/dashboard/`predict` first |
| `No prediction log rows exist for the production model vN` | Log only has rows from an older model; score a fresh batch or pass `--input` |
| `... missing required feature columns` | Uploaded CSV lacks model features; only `customer_id`, `churned` and extra columns are optional |
| `unknown value ...` / `outside` | Batch violates inference contract; clean the batch before monitoring |
| `Model vN has no reference profile` | Retrain with the current version to regenerate the profile |

### Auto-retrain problems

- "Auto-retrain: not recommended, skipping." → no trigger fired; nothing to do.
- "recommended, but automatic retraining needs a labeled CSV" → rerun with `--input labeled.csv`.
- `ValueError: ... missing columns: ['churned']` → the batch is unlabeled; supply labels.
- Retrain pipeline failed → the combined dataset is written to `data/incoming/retrain_combined.csv`
  for inspection; see the pipeline failure playbooks above. Production is unchanged.

## 7. Housekeeping and backups

| Item | Notes |
|---|---|
| `data/raw/snapshots/` | Content-addressed; identical data is stored once. Safe to archive old snapshots. |
| `data/raw/manifests/`, `artifacts/pipeline_runs/` | One JSON per run; keep for audit, prune by retention policy. |
| `artifacts/staging/` | Per-run working copies including a duplicate of `model.joblib`. Safe to delete old run directories after registration. |
| `models/` | **Critical.** Back up `registry.json` and all `vN/` directories together. |
| `monitoring/` | Prediction log; rotate/ship as described above. |
| `mlruns/` | Local experiment tracker; safe to prune, keep for comparison history. |
| `artifacts/reports/` | Latest reports plus per-run archives; keep latest at minimum. |

### Clean slate / workspace reset

`churn-mlops reset` removes generated state through one validated code path (`maintenance.py`)
instead of manual folder deletion. It never touches `src/`, `config/`, `tests/`, `docs/`,
`.streamlit/`, `Makefile`, `pyproject.toml` or other project files.

```powershell
# Preview what would be removed (no changes)
python -m churn_mlops reset --dry-run

# Data only: data/raw, data/validated, data/incoming (keeps models, registry, runs, logs, reports)
python -m churn_mlops reset --scope data

# Everything generated: data/, models/, mlruns/, monitoring/, artifacts/
python -m churn_mlops reset                # asks you to type "reset" (or "yes"/"y") to confirm
python -m churn_mlops reset --yes          # unattended (scripts / CI)

# Start over
python -m churn_mlops run
```

The same operation is on the dashboard's **Data & reset** page: review the inventory, choose the
scope, tick the confirmation checkbox and click **Reset workspace**. The page then shows what was
removed and freed; visit **Overview** and click **Run the pipeline now** to retrain `v1`.

Safety behaviour:

- Every target is resolved and checked to be inside the project root before anything is deleted; a
  config path pointing outside the root (or at the root itself) aborts the whole reset with an error.
- Empty parents created by the pipeline (for example `data/`) are removed after their subfolders.
- Unknown scopes are rejected by the CLI (argparse choices) and by `reset_project` (`ResetError`).
- Read helpers (`ModelRegistry`, `LocalTracker`, prediction-log summaries, dashboard pages) do not
  create generated directories, so a reset workspace stays clean until the next write or run.
- After a reset, stop or refresh API clients: `/health` reports `degraded` and `/predict` returns 503
  until `run` registers a new production model. A running API/dashboard picks up the new model
  without restarting.

## 8. Configuration changes

1. Edit `config/config.yaml` (or a copy referenced via `--config` / `CHURN_MLOPS_CONFIG`).
2. Run `python -m pytest -q` if you changed code or test-relevant settings.
3. Run the pipeline and review the diff in `evaluation.json` / `monitoring_report.json`.
4. Threshold and gate changes are governance decisions: record who approved them and why
   (`promote --reason`, incident ticket).

Settings that affect compatibility: `data.split` and `training` change metrics and thresholds;
`quality_gates` and `registry.min_improvement` change promotion outcomes; `monitoring.*` changes
trigger sensitivity only; changing `paths.*` relocates outputs and may orphan existing state (the
registry `dir` in particular should not be moved without moving `models/`).

## 9. Security notes

- The API and dashboard have no built-in authentication or TLS. Bind to `127.0.0.1` by default and
  put them behind an authenticated reverse proxy/gateway before any non-local exposure.
- The prediction log stores raw feature values (no `customer_id` is included, but quasi-identifiers
  such as age/tenure/spend are). Treat `monitoring/`, `data/` and `models/` as sensitive data and
  apply retention/access controls accordingly.
- Do not commit `.env`, data, models or logs; `.gitignore` already excludes them.
- Model artifacts are joblib/pickle files: only load artifacts produced by this pipeline.

## 10. Incident quick checklist

1. **Detect:** `/health` alerts, monitoring report, or user report.
2. **Stabilise:** if the current model is misbehaving, `churn-mlops rollback`; verify `/health` and
   score a known customer.
3. **Diagnose:** `artifacts/pipeline_runs/latest.json`, `models/registry.json`,
   `artifacts/reports/monitoring_report.json`, API logs.
4. **Fix forward:** retrain with corrected data (`run --input ...`), or `monitor --auto-retrain`,
   or restore config.
5. **Verify:** gates passed, promotion reason logged, test metrics and monitoring healthy, API
   serving the intended version.
6. **Record:** attach the run ID, model card and decision reason to the incident ticket.
