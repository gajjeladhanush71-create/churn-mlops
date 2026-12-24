# Architecture

This document explains how `churn-mlops` is put together, the contracts between components, and
the reasoning behind the important design decisions. For step-by-step operations see
[`runbook.md`](runbook.md).

## 1. Design goals

1. **Runnable anywhere.** No Docker, database, cloud account or external tracking server is
   required. All state lives in files under the project directory.
2. **Reproducible by construction.** Data generation, splitting, cross-validation, search and
   model fitting are seeded from `project.seed` / `data.synthetic.seed`.
3. **Safe promotion.** A model reaches production only by passing explicit quality gates *and*
   beating the current champion. Every decision is recorded with a reason.
4. **Observable after deployment.** Predictions are logged, drift is measured against a reference
   profile captured at training time, and retraining can be triggered and executed from the CLI.
5. **Boring, testable core.** Business logic lives in plain Python functions and classes under
   `src/churn_mlops/`; the CLI, API and dashboard are thin adapters over the same services.

## 2. Components

```
                        ┌────────────────────────────────────────────────┐
   CLI (cli.py) ───────►│ pipeline.py  run_pipeline / retrain_from_batch │
   Dashboard ──────────►│   ingest → validate → train_evaluate → register│
                        └───────┬───────────┬──────────────┬─────────────┘
                                │           │              │
                    data.py ────┘  validation.py    modeling.py ──► tracking.py (mlruns/)
                    (generator,    (contract,      (search, threshold,   reporting.py (plots,
                     retrain set)   clean frame)    gates, staging)       model card)
                                                       │
                                                       ▼
                                                registry.py (models/registry.json + models/vN/)
                                                       │
                          inference.py (ModelService) ─┴─► model bundle + reference profile
                              │                │
                    api.py (FastAPI)     monitoring.py ──► profiles.py (PSI)
                              │                │
                    prediction_log.py ◄────────┘
                    (monitoring/predictions.jsonl)

   dashboard.py (Streamlit) reuses ModelService, registry, monitoring, prediction_log,
   pipeline and maintenance (inventory / safe reset).
```

| Module | Responsibility |
|---|---|
| `schema.py` | Canonical column lists (`ID_COLUMN`, `FEATURE_COLUMNS`, `TARGET_COLUMN`), numeric ranges, allowed categories. |
| `config.py` | Loads `config/config.yaml`, validates required sections, resolves relative paths against the project root. Honours `CHURN_MLOPS_CONFIG`. |
| `data.py` | Deterministic synthetic churn generator (latent risk model with drift weight), CSV writer, retrain dataset assembly with de-duplication. |
| `validation.py` | Data contract for training data (`validate_dataset`) and inference features (`validate_features_for_inference`). |
| `modeling.py` | Preprocessing + candidate pipelines, randomized search, threshold tuning, metrics, quality gates, feature importance, reference profile and staging. |
| `tracking.py` | `LocalTracker` writing one JSON file per run to `mlruns/` (directory created lazily on first write). |
| `profiles.py` | Reference profile construction from training data and PSI primitives. |
| `reporting.py` | Dark-themed evaluation plots (ROC, PR, calibration, confusion matrix, importance) and model-card markdown. |
| `registry.py` | `ModelRegistry`: immutable model directories, `registry.json`, stage transitions, promotion and rollback. |
| `pipeline.py` | Stage orchestration with persisted run manifests; `retrain_from_batch`. |
| `inference.py` | `ModelService`: loads production or specific version, validates features, predicts, computes risk bands, optionally logs. |
| `prediction_log.py` | Append-only JSONL prediction log (thread-safe append) and summary statistics. |
| `monitoring.py` | Builds drift/performance reports from a CSV, DataFrame or the prediction log; evaluates retrain triggers. |
| `maintenance.py` | Workspace inventory (`collect_project_inventory`) and safe reset (`reset_project`) for the `full` and `data` scopes. |
| `api.py` | FastAPI application factory + Pydantic request/response models + module-level `app`. |
| `dashboard.py` | Dark-themed Streamlit control room: Overview, Score a customer, Monitoring, Registry, Data & reset. |
| `cli.py` | `argparse` CLI exposing every workflow as a subcommand, including `reset`. |

## 3. Data contract

The canonical schema (`schema.py`) is:

| Column | Type | Rules |
|---|---|---|
| `customer_id` | string | Required, unique (duplicates above `max_duplicate_rate` fail; below the limit they are removed with a warning, keeping the first row) |
| `age` | float, nullable | 18–85, missing rate ≤ `max_missing_fraction` |
| `tenure_months` | integer | 0–72 |
| `monthly_spend` | float, nullable | 0–1000, missing rate ≤ `max_missing_fraction` |
| `avg_monthly_usage_hours` | float | 0–200 |
| `support_tickets` | integer | 0–20 |
| `late_payments` | integer | 0–20 |
| `contract_type` | category | `month_to_month`, `one_year`, `two_year` |
| `payment_method` | category | `electronic_check`, `credit_card`, `bank_transfer`, `mailed_check` |
| `internet_service` | category | `dsl`, `fiber_optic`, `none` |
| `has_tech_support` | category | `Yes`, `No` |
| `is_autopay` | category | `Yes`, `No` |
| `num_products` | integer | 1–10 |
| `satisfaction_score` | float, nullable | 1–5, missing rate ≤ `max_missing_fraction` |
| `last_login_days` | integer | 0–365 |
| `churned` | integer target | `0` or `1`; overall rate within `min_churn_rate`–`max_churn_rate` (default 5–60%) |

`customer_id` is never a model feature. Extra columns produce a warning and are dropped from the
cleaned frame. Each check is recorded as `passed`, `warning` or `failed` in
`validation_report.json`; any failed check makes the whole validation fail, and the pipeline stops
before training. Integer columns must contain integral values (e.g. `2.5` in `late_payments` fails).

**Inference validation** (`validate_features_for_inference`) applies the same ranges and
categories to feature-only frames. Missing values are allowed only for the three nullable numeric
fields; optional `customer_id`, `churned` and any other extra columns are ignored.

## 4. Pipeline stages

`pipeline.run_pipeline()` executes four stages and records each one in a run manifest.

| Stage | What happens | Key outputs |
|---|---|---|
| **ingest** | Reads `--input`, regenerates synthetic data if `--refresh-data` or the raw file is missing, otherwise uses `data.raw_path`. Computes SHA-256 and writes a content-addressed snapshot. | `data/raw/churn.csv`, `data/raw/snapshots/churn_<sha12>.csv`, `data/raw/manifest.json`, `data/raw/manifests/<run_id>.json` |
| **validate** | Runs the data contract on the raw file, writes reports, removes duplicate IDs and extra columns, writes the validated dataset atomically with its own snapshot and manifest. Fails with `DataValidationError` if any check failed. | `artifacts/reports/validation_report.json`, `validation_<run_id>.json`, `data/validated/churn.csv`, `data/validated/manifest.json` |
| **train_evaluate** | Trains every configured candidate, selects by validation ROC AUC, tunes the threshold for F1 on validation, computes train/validation/test metrics, applies quality gates, generates plots, reference profile, model bundle and model card in a staging directory. | `artifacts/staging/<run_id>/`, `artifacts/reports/evaluation.json`, `evaluation_<run_id>.json`, `model_card.md`, `mlruns/<run_id>-*.json` |
| **register** | Copies staging to `models/vN/`, renders the model card with the assigned version, decides stage and promotion, updates `models/registry.json`. Re-copies the final model card to `artifacts/reports/model_card.md`. | `models/vN/`, `models/registry.json` |

**Failure semantics.** Stage exceptions are caught by the orchestrator, written into the manifest
(`status: "failed"`, failing stage with `error` and timing), and returned as
`PipelineResult(status="failed", error=...)`. The CLI prints the error and exits with code 1.
Configuration errors still raise. `artifacts/pipeline_runs/latest.json` always points at the most
recent run; per-run manifests are immutable archives.

**Lineage chain:** raw SHA-256 → validated SHA-256 (`raw_sha256`) → evaluation `dataset` block →
model card → registry record (`dataset`, `pipeline_run_id`) → model bundle (`dataset`,
`pipeline_run_id`, `reference_profile.dataset_sha256`).

## 5. Training and model selection

- **Splits:** stratified `train_test_split` with `test_size` (0.15) held out first, then
  `val_size / (1 - test_size)` of the remainder (0.1765 → 15% overall). Effective split: 70% train,
  15% validation, 15% test. All splits use `project.seed`.
- **Preprocessing** (inside every pipeline, fitted on training data only):
  numeric → median `SimpleImputer` → `StandardScaler`; categorical → most-frequent
  `SimpleImputer` → `OneHotEncoder(handle_unknown="ignore")`.
- **Candidates and search spaces:**
  - `logistic_regression`: `C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30}`, `class_weight ∈ {None, balanced}`.
  - `random_forest`: `n_estimators ∈ {250, 400}`, `max_depth ∈ {8, 12, 16, None}`,
    `min_samples_leaf ∈ {2, 5, 10, 20}`, `max_features ∈ {sqrt, 0.5}`,
    `class_weight ∈ {None, balanced_subsample}`.
  - `hist_gradient_boosting`: `max_iter ∈ {120, 200, 300}`, `learning_rate ∈ {0.03, 0.06, 0.10}`,
    `max_leaf_nodes ∈ {15, 31, 63}`, `min_samples_leaf ∈ {20, 50}`, `l2_regularization ∈ {0, 1}`.
- **Search:** `RandomizedSearchCV(scoring="roc_auc")` with stratified K-fold on the training split;
  iteration counts from `training.search_iterations` capped at the space size; deterministic
  `random_state=seed`.
- **Selection:** highest validation ROC AUC, ties broken by mean CV ROC AUC. The test split is not
  used for selection or threshold tuning.
- **Threshold:** grid search over `[min, max]` with `step` (0.20–0.80, step 0.01) on validation
  predictions, maximising F1; ties prefer the threshold closest to 0.5. The threshold is stored in
  the bundle, registry record and model card.
- **Holdout evaluation:** train, validation and test metrics at the tuned threshold (ROC AUC, PR
  AUC, accuracy, precision, recall, F1, specificity, log loss, Brier, probability R², predicted
  positive rate, confusion matrix), plus a prior-only `DummyClassifier` baseline on test. R² is
  reported as a regression-style goodness-of-fit view (`r2_score(y, predicted_probability)`, i.e.
  Brier skill against the average churn rate); candidate validation R² is logged too.
- **Quality gates** (`evaluate_quality_gates`): test ROC AUC ≥ 0.78, precision ≥ 0.45,
  recall ≥ 0.60, F1 ≥ 0.55, and `train_roc_auc - test_roc_auc` ≤ 0.10. All gates must pass.
- **Artifacts staged:** `model.joblib` (bundle: fitted sklearn pipeline, model name, threshold,
  feature lists, sklearn version, run id, reference profile, dataset manifest),
  `reference_profile.json`, `evaluation.json`, `feature_importance.csv`, `model_card.md`, and
  `plots/` (`roc_curve.png`, `precision_recall_curve.png`, `confusion_matrix.png`,
  `feature_importance.png`, `calibration_curve.png`).

## 6. Model registry and promotion

`models/registry.json` is the single source of truth: `production` holds a version string and
`models` is an append-only list of records with metrics, gates, artifact checksums, dataset
metadata, promotion info and timestamps. Model files are copied to `models/vN/` at registration
and are never mutated afterwards; rollback and promotion only change stages.

**Stages**

| Stage | Meaning |
|---|---|
| `production` | The champion served by default by the API, CLI, dashboard and monitoring. At most one. |
| `candidate` | Passed quality gates (or not yet compared) but did not beat the champion. Kept for manual review/promotion. |
| `rejected` | Failed one or more quality gates. Kept for audit; cannot be promoted without `--force`. |
| `archived` | A former production model, eligible for rollback. |

**Automatic decision on `register`:**

1. If any gate failed → `rejected` (reason lists failed gates).
2. Else if there is no champion → `production` ("First candidate to pass all quality gates").
3. Else compute `improvement = candidate_primary - champion_primary` on the test split for
   `registry.primary_metric` (default `roc_auc`).
   - Promote iff `improvement > 0` **and** `improvement >= registry.min_improvement`.
   - With the default `min_improvement: 0.0`, a tie keeps the incumbent champion.
   - On promotion the previous champion becomes `archived` and `promotion.previous_production`
     records it; otherwise the new model stays a `candidate`.
4. Every decision stores `promoted`, `reason`, `candidate_metric`, `champion_metric_before` and
   `min_improvement` in the record, and the reason is echoed in the pipeline manifest.

**Manual operations:** `promote --version vN [--force] [--reason ...]` switches production to any
registered version (archiving the current one) and marks `manually_promoted: true`; `--force` is
required if gates failed. `rollback [--version vN]` restores the current champion's
`previous_production` by default, otherwise the newest archived version, and fails if there is
nothing to roll back to.

## 7. Reference profile and drift monitoring

At training time `profiles.build_reference_profile` captures the distribution of the **training
split**:

- numeric features: mean, missing rate, `psi_bins` (10) quantile-based bin edges padded with
  `±1e12` sentinels, and bin proportions;
- categorical features: category proportions and missing rate;
- predictions: mean probability, predicted churn rate at the tuned threshold, bin edges and
  proportions over the training predictions.

`monitoring.build_monitoring_report` scores the current batch with the production model and
compares it with that profile:

- **PSI** for each feature: `Σ (cur_i − ref_i) · ln(cur_i / ref_i)` with zero proportions clipped to
  `1e-6` so unseen bins contribute strongly. Labels: `< psi_moderate` stable, `< psi_significant`
  moderate, otherwise significant (0.10 / 0.25 defaults).
- A feature is **drifted** when `PSI >= drift_action_threshold` (0.20) **or**
  `|current missing rate − reference missing rate| >= missing_rate_delta_threshold` (0.10).
- **Prediction-score PSI** uses the reference prediction bins; the current predicted churn rate
  uses the production threshold.
- **Labeled performance** (only when `churned`/`actual_churn` is present): full metric set at the
  production threshold plus `roc_auc_drop = reference test ROC AUC − current ROC AUC`.
- **Retrain triggers** (any one is sufficient):
  1. `drifted features / features evaluated >= retrain_drift_share` (0.30);
  2. prediction-score `PSI >= retrain_prediction_psi` (0.25);
  3. labeled ROC AUC drop `> max_performance_drop` (0.05; strictly greater).

Reports are returned as JSON-safe dicts, saved to `artifacts/reports/monitoring_<id>.json` and
`monitoring_report.json`, and rendered by the CLI and dashboard.

**Monitoring sources** (`run_monitoring`):

1. `--input file.csv` — batch scored in memory; `churned` or `actual_churn` is used as the label
   when present. Rows are *not* appended to the prediction log.
2. `data_frame=...` — used by the dashboard upload and demo.
3. No input — the most recent `--limit` (default 5000) rows of `monitoring/predictions.jsonl`
   whose `model_version` equals the current production version. Features come from the log,
   probabilities are the logged probabilities, and `actual_churn` supplies labels if present.

**Drift-triggered retraining** (`retrain_from_batch`):

1. Read the historical raw dataset (`data.raw_path`) and the labeled batch.
2. Require all canonical columns including `churned`; combine them, de-duplicating on
   `customer_id` with the batch row replacing the historical row.
3. Write `data/incoming/retrain_combined.csv` and call `run_pipeline(input_path=combined)`.
4. The new candidate goes through the same validation, gates and promotion logic; if it does not
   beat the champion, production is unchanged but the candidate is kept.

## 8. Inference and prediction logging

`ModelService` loads `models/vN/model.joblib` and caches the bundle per version, re-reading the
registry on each lookup so promotions and rollbacks take effect without restarting the API. It
predicts probabilities, applies the bundle threshold (or an override for batch scoring), and
assigns risk bands: `high` if `p >= threshold`, `medium` if `p >= 0.5 * threshold`, else `low`.

Logging (`append_prediction_log`) writes one JSON object per row:

```json
{
  "logged_at": "2026-12-23T14:24:42+00:00", "request_id": "req-...", "source": "api",
  "model_version": "v2", "row_index": 0,
  "age": 34.0, "tenure_months": 8, "...": "all 14 features ...",
  "actual_churn": null,
  "churn_probability": 0.983799, "churn_prediction": 1, "risk_band": "high",
  "threshold": 0.37, "predicted_at": "2026-12-23T14:24:42+00:00"
}
```

Sources are `api`, `api_batch`, `batch` (CLI), `dashboard`. Appends are guarded by a process-local
lock. Rows with a `churned` column get `actual_churn` recorded so `/monitor/summary` and log-based
monitoring can compute labeled accuracy.

## 9. API design

`create_app(config_path=None, *, config=None, service=None)` builds an isolated FastAPI app — used
by tests and by `serve --reload` — while the module-level `app = create_app()` supports
`uvicorn churn_mlops.api:app`. Handlers resolve the production model through
`app.state.registry` / `app.state.service` on every request, so a swap of the champion requires no
restart. Request models enforce ranges and categories (422 on violation, nothing logged). Missing
production model → 503; `/health` stays 200 with `status: "degraded"`.

## 10. Reproducibility and determinism

- Data generation, split, CV folds, randomized search and model random states all derive from the
  config seeds.
- Re-running `run` on identical inputs produces identical data SHA-256, metrics and thresholds.
  The only differences are run IDs, timestamps and `vN` increments; an identical rerun ties the
  champion and is not promoted.
- `evaluation.json` records Python and scikit-learn versions alongside the metrics.

## 11. Dashboard control room

`src/churn_mlops/dashboard.py` is a self-contained Streamlit script. `churn-mlops dashboard` launches
it through `streamlit run` with `CHURN_MLOPS_CONFIG` set from the resolved config, headless mode and
telemetry disabled. The dark visual theme comes from `.streamlit/config.toml` (dark base, teal
primary, navy panels/sidebar, border colour, rounded radii, system font stack) plus a scoped CSS
block in the script. The sidebar contains a radio navigation with five pages:

| Page | Data sources / actions |
|---|---|
| **Overview** | Registry records, `artifacts/reports/evaluation.json`, `artifacts/pipeline_runs/latest.json`, prediction-log summary and latest monitoring report. Buttons call `run_pipeline(config=...)`; when no champion exists the empty state offers **Run the pipeline now**. |
| **Score a customer** | Presets and the 14-field form call `ModelService.predict_single(..., source="dashboard")` through a cached service; results render as a risk gauge, threshold facts and the logged request ID. |
| **Monitoring** | File upload or synthetic drift demo → `run_monitoring(...)` → `save_monitoring_report(...)`; labeled batches can call `retrain_from_batch(config, batch_path)`. |
| **Registry** | Version cards, `ModelRegistry.promote/rollback`, model card, evaluation plots and `LocalTracker` / run-history tables. |
| **Test cases** | Ten explained cases over live artifacts: ingest reproducibility, data-contract report, validation selection, holdout metrics incl. probability R², quality gates, the R² benchmark (`docs/r2_comparison.json`), latest drift report, prediction-log summary, pytest inventory (`tests/test_*.py` scan) and reset-scope safety. |
| **Data & reset** | `collect_project_inventory`, dry-run `reset_project(..., dry_run=True)` preview and confirmed `reset_project(config, scope=...)`. |

Implementation notes:

- **Caching.** `st.cache_resource` caches the loaded config per path and the `ModelService` per
  `(config_file, production_version, artifact_sha256_prefix)`. Any mutating action (pipeline run,
  retrain, promote, rollback, reset) calls `st.cache_resource.clear()` / `st.cache_data.clear()`, so
  a reset that restarts versions at `v1` or a promotion that changes the artifact hash never serves a
  stale bundle. Flash messages are queued in `st.session_state` and shown after the rerun.
- **Widget state.** Score presets are `on_click` callbacks that write `f_<feature>` session keys
  before the form widgets are instantiated. Form values are read only on submit, and the last
  prediction carries its model version so a stale result is flagged after a promotion.
- **Read-only rendering.** Pages use `config.path_of(...)` rather than `config.output_dir(...)`;
  after a reset, merely visiting any page (or calling `collect_project_inventory`) does not recreate
  generated directories.
- **Plots.** `reporting.py` renders evaluation plots with the dashboard's dark surface palette, so the
  Registry plot gallery sits seamlessly inside the UI.

## 12. Workspace reset and clean state

`maintenance.py` is the single implementation behind `churn-mlops reset` and the **Data & reset**
page.

**Inventory.** `collect_project_inventory(config)` inspects the seven generated locations declared by
the config — `data/raw`, `data/validated`, `data/incoming`, `models/`, `mlruns/`, `monitoring/`,
`artifacts/` — and reports existence, file count, total size and whether each belongs to the `data`
scope (`data/raw`, `data/validated`, `data/incoming`) or only to `full`.

**Scopes.** `SCOPES = ("full", "data")`. `full` targets all seven locations; `data` targets only the
three data folders. Source, config, tests, docs, `.streamlit/` and packaging files are never in the
target list.

**Safety and side effects.** `reset_project(config, scope, dry_run)`:

1. Rejects unknown scopes with `ResetError`.
2. Resolves every target and requires it to be strictly inside the resolved project root; an
   escaping path (or the root itself) aborts before anything is deleted. Duplicate targets and
   targets covered by a parent in the list are collapsed.
3. Returns a plan when `dry_run=True` (sizes and file counts, `freed_bytes: 0`, empty `removed`).
4. Otherwise removes directories/files, sums freed bytes, prunes empty parent folders that became
   empty inside the root (for example `data/`), and returns the removed paths for display.

**Lazy directory creation.** Read paths never create generated folders: `ModelRegistry.__init__`,
`LocalTracker.__init__` and `prediction_log.predictions_log_path` only compute paths. Writes create
parents on demand (`atomic_write_json`, `append_prediction_log`, pipeline stages via
`config.output_dir`). This keeps a just-reset workspace clean while the dashboard or CLI read
inventory, registry or log summaries.

**Adapters.** The CLI previews with a dry run, prints the target list, and requires typing
`reset`/`yes`/`y` unless `--yes` (EOF aborts safely). The dashboard dry-runs on every render, keeps
**Reset workspace** disabled until the confirmation checkbox is ticked and at least one target
exists, then clears caches and session state and reports freed bytes.

## 13. Extension points and production hardening

| Local component | Production replacement |
|---|---|
| `LocalTracker` (`mlruns/*.json`) | MLflow / W&B tracking server with artifact store |
| `ModelRegistry` (`models/registry.json`) | MLflow Model Registry, SageMaker Model Registry or a DB-backed registry with approvals |
| `data/raw` snapshots | DVC / lakehouse tables with partitioning and schema registry |
| `monitoring/predictions.jsonl` | Kafka/Kinesis → warehouse; metrics computed in SQL/Spark; Evidently or custom jobs on a schedule |
| `run_monitoring` triggers | Orchestrator (Airflow/Prefect) scheduled job + alerting (Slack/PagerDuty) + human approval step |
| Uvicorn single process | Container on Kubernetes/ECS behind a load balancer, autoscaling, authN/authZ at the gateway, canary/shadow deploys |
| Local combined retrain dataset | Time-decayed training set, frozen evaluation set, fairness and stability checks |

These are intentionally out of scope for the local demo, but the module boundaries above keep the
swap straightforward.
