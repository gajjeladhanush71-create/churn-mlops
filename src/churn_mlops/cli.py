"""Command-line interface for the churn MLOps pipeline."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from . import __version__
from .config import ENV_CONFIG, Config, ConfigError, load_config
from .data import generate_churn_data, write_synthetic_dataset
from .inference import ModelNotAvailableError, ModelService
from .maintenance import ResetError, reset_project
from .monitoring import (
    MonitoringError,
    run_monitoring,
    save_monitoring_report,
)
from .pipeline import (
    load_latest_pipeline_run,
    retrain_from_batch,
    run_pipeline,
)
from .prediction_log import summarize_prediction_log
from .registry import ModelRegistry, RegistryError
from .utils import display_path, to_builtin
from .validation import (
    DataValidationError,
    save_validation_report,
    validate_dataset,
)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _format_bytes(size: float) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    text_rows = [[_fmt(cell) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in text_rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    line = "  ".join(header.ljust(widths[i]) for i, header in enumerate(headers))
    print(line)
    print("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in text_rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def _resolve_cli_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def _print_error(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)


# --------------------------------------------------------------------- commands
def command_run(args: argparse.Namespace, config: Config) -> int:
    result = run_pipeline(
        config=config,
        input_path=args.input,
        regenerate_data=bool(args.refresh_data),
    )
    manifest = result.manifest
    print(f"Pipeline run: {result.run_id}")
    print(f"Status:       {result.status.upper()}")
    print(f"Manifest:     {display_path(result.manifest_path, config.root)}")
    print()
    rows = []
    for stage in manifest.get("stages", []):
        details = stage.get("details") or {}
        note = ""
        if stage["name"] == "ingest":
            note = f"{details.get('rows')} rows from {details.get('source')}"
        elif stage["name"] == "validate":
            note = f"passed, {details.get('validated_rows')} clean rows"
        elif stage["name"] == "train_evaluate":
            metrics = details.get("test_metrics") or {}
            note = (
                f"{details.get('selected_model')} ROC AUC={_fmt(metrics.get('roc_auc'))} "
                f"F1={_fmt(metrics.get('f1'))} R2={_fmt(metrics.get('r2'))}"
            )
        elif stage["name"] == "register":
            note = (
                f"{details.get('version')} -> {details.get('stage')} "
                f"({details.get('reason')})"
            )
        rows.append([stage["name"], stage["status"], f"{stage.get('duration_seconds')}s", note])
    if rows:
        _print_table(["Stage", "Status", "Duration", "Details"], rows)
    summary = manifest.get("summary") or {}
    if result.status == "succeeded":
        print()
        print(f"Production model: {summary.get('production_version_after')}")
        print(f"Promoted:         {_fmt(summary.get('promoted'))}")
        print(f"Reason:           {summary.get('promotion_reason')}")
        print("Next step:        churn-mlops simulate-drift --severity severe")
        print("Then monitor:     churn-mlops monitor --input data/incoming/churn_drift_batch.csv")
        return 0
    _print_error(result.error or "Pipeline failed")
    if "DataValidationError" in (result.error or ""):
        print(
            f"See validation report: "
            f"{display_path(config.output_dir('reports') / 'validation_report.json', config.root)}"
        )
    return 1


def command_generate_data(args: argparse.Namespace, config: Config) -> int:
    output = _resolve_cli_path(args.output) if args.output else config.path_of("data.raw_path")
    frame = write_synthetic_dataset(
        output,
        n_rows=args.rows,
        seed=args.seed,
        drift_weight=args.drift,
        id_prefix=args.id_prefix,
    )
    print(f"Wrote {len(frame):,} rows to {output}")
    print(f"Churn rate: {frame['churned'].mean():.2%}")
    print("Columns: " + ", ".join(frame.columns))
    return 0


def command_validate(args: argparse.Namespace, config: Config) -> int:
    input_path = _resolve_cli_path(args.input) if args.input else config.path_of("data.raw_path")
    if not input_path.is_file():
        _print_error(f"Validation input not found: {input_path}")
        return 1
    run_id = "validate-manual"
    frame = pd.read_csv(input_path)
    result = validate_dataset(frame, config, run_id=run_id)
    report = result.report
    reports_dir = config.output_dir("reports")
    save_validation_report(report, reports_dir / "validation_report.json")
    save_validation_report(report, reports_dir / f"validation_{run_id}.json")
    print(f"Validation: {'PASSED' if report['passed'] else 'FAILED'}")
    print(f"Input:      {input_path}")
    print(f"Checks:     {len(report['checks'])}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    for error in report["errors"]:
        print(f"FAILED:  {error}")
    print(f"Report:     {display_path(reports_dir / 'validation_report.json', config.root)}")
    return 0 if report["passed"] else 1


def command_predict(args: argparse.Namespace, config: Config) -> int:
    input_path = _resolve_cli_path(args.input)
    if not input_path.is_file():
        _print_error(f"Prediction input not found: {input_path}")
        return 1
    frame = pd.read_csv(input_path)
    service = ModelService(config)
    try:
        result = service.predict_with_logging(
            frame,
            version=args.version,
            source="batch",
            threshold=args.threshold,
            log=not args.no_log,
        )
    except (ModelNotAvailableError, ValueError, FileNotFoundError) as exc:
        _print_error(str(exc))
        return 1
    predictions = result["predictions"]
    output_path = _resolve_cli_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    print(f"Scored {len(predictions):,} rows with model {result['model_version']}")
    print(f"Output: {output_path}")
    print(f"Logged: {'no' if args.no_log else 'yes'} (request {result['request_id']})")
    if len(predictions):
        print(
            f"Predicted churn rate: {predictions['churn_prediction'].mean():.2%}; "
            f"mean probability: {predictions['churn_probability'].mean():.3f}"
        )
    return 0


def command_models(args: argparse.Namespace, config: Config) -> int:
    registry = ModelRegistry(config)
    models = registry.list_models()
    production = registry.get_production()
    print(f"Registry: {registry.path}")
    print(f"Production: {production['version'] if production else '(none)'}")
    if not models:
        print("No models registered yet. Run `churn-mlops run`.")
        return 0
    rows = []
    for model in models:
        metrics = (model.get("metrics") or {}).get("test") or {}
        rows.append(
            [
                model["version"],
                model["stage"],
                model.get("model_name"),
                model.get("threshold"),
                metrics.get("roc_auc"),
                metrics.get("f1"),
                model.get("created_at"),
                model.get("pipeline_run_id"),
            ]
        )
    _print_table(
        ["Version", "Stage", "Model", "Threshold", "Test AUC", "Test F1", "Created", "Pipeline run"],
        rows,
    )
    return 0


def command_status(args: argparse.Namespace, config: Config) -> int:
    registry = ModelRegistry(config)
    production = registry.get_production()
    print(f"Project:    {config.raw['project'].get('name')} ({config.root})")
    if production:
        metrics = production["metrics"]["test"]
        print(f"Production: {production['version']} ({production['model_name']})")
        print(f"Threshold:  {production['threshold']}")
        print(
            "Test:       "
            f"ROC AUC={_fmt(metrics.get('roc_auc'))}, F1={_fmt(metrics.get('f1'))}, "
            f"Recall={_fmt(metrics.get('recall'))}, Precision={_fmt(metrics.get('precision'))}, "
            f"R2={_fmt(metrics.get('r2'))}"
        )
        print(f"Created:    {production['created_at']} (run {production['pipeline_run_id']})")
    else:
        print("Production: (none)")
    latest = load_latest_pipeline_run(config)
    if latest:
        print(
            f"Last run:   {latest['run_id']} -> {latest['status']} "
            f"({latest.get('finished_at')})"
        )
    log_summary = summarize_prediction_log(config)
    print(
        f"Predictions logged: {log_summary['total_predictions']:,} "
        f"across {log_summary['requests']:,} request(s)"
    )
    report_path = config.output_dir("reports") / "monitoring_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        print(
            f"Last monitoring:    retrain_recommended={report.get('retrain_recommended')} "
            f"({report.get('generated_at')})"
        )
    return 0


def command_promote(args: argparse.Namespace, config: Config) -> int:
    registry = ModelRegistry(config)
    try:
        record = registry.promote(
            args.version, force=bool(args.force), reason=args.reason
        )
    except RegistryError as exc:
        _print_error(str(exc))
        return 1
    print(f"Model {record['version']} is now in production.")
    print(f"Reason: {record['promotion']['reason']}")
    return 0


def command_rollback(args: argparse.Namespace, config: Config) -> int:
    registry = ModelRegistry(config)
    try:
        record = registry.rollback(args.version)
    except RegistryError as exc:
        _print_error(str(exc))
        return 1
    print(f"Rolled back: {record['version']} is now in production.")
    print(f"Reason: {record['promotion']['reason']}")
    return 0


def _print_monitoring_report(report: dict[str, Any], config: Config) -> None:
    model = report["model"]
    current = report["current"]
    summary = report["summary"]
    print(
        f"Monitoring {report['source']['type']} ({current['rows']} rows) "
        f"against model {model['version']} [{model['model_name']}]"
    )
    print(
        f"Predicted churn rate: {current['predicted_churn_rate']:.2%}; "
        f"mean probability: {current['mean_churn_probability']:.3f}"
    )
    rows = []
    for feature in report["features"]:
        rows.append(
            [
                feature["feature"],
                feature["type"],
                feature["psi"],
                feature["status"],
                "yes" if feature["drifted"] else "no",
                feature["missing_rate_delta"],
            ]
        )
    _print_table(["Feature", "Type", "PSI", "Status", "Drifted", "Missing delta"], rows)
    prediction = summary["prediction_drift"]
    print()
    print(
        f"Prediction-score PSI: {prediction['psi']:.4f} ({prediction['status']}); "
        f"predicted rate {current['predicted_churn_rate']:.2%} vs reference "
        f"{_fmt(prediction.get('reference_predicted_churn_rate'), 2)}"
    )
    performance = summary.get("performance")
    if performance:
        print(
            f"Labeled performance ({performance['rows']} rows): "
            f"ROC AUC={_fmt(performance['roc_auc'])}, F1={_fmt(performance['f1'])}, "
            f"Recall={_fmt(performance['recall'])}; drop vs reference="
            f"{_fmt(performance['roc_auc_drop'])}"
        )
    else:
        print("Labeled performance: not evaluated (no actual churn labels in input)")
    print(
        f"Drifted features: {summary['drifted_feature_count']}/{summary['features_evaluated']} "
        f"({summary['feature_drift_share']:.0%})"
    )
    print(f"Retrain recommended: {'YES' if summary['retrain_recommended'] else 'no'}")
    for reason in summary["reasons"]:
        print(f"  - {reason}")
    print(
        f"Report: {display_path(config.output_dir('reports') / 'monitoring_report.json', config.root)}"
    )


def command_monitor(args: argparse.Namespace, config: Config) -> int:
    try:
        report = run_monitoring(config, input_path=args.input, limit=args.limit)
    except (MonitoringError, ModelNotAvailableError, ValueError, FileNotFoundError) as exc:
        _print_error(str(exc))
        return 1
    save_monitoring_report(config, report)
    if args.json:
        print(json.dumps(to_builtin(report), indent=2, ensure_ascii=False))
    else:
        _print_monitoring_report(report, config)

    if not args.auto_retrain:
        return 0
    if not report["retrain_recommended"]:
        print("Auto-retrain: not recommended, skipping.")
        return 0
    if args.input is None:
        print(
            "Auto-retrain: recommended, but automatic retraining needs a labeled CSV "
            "passed with --input. Skipping.",
            file=sys.stderr,
        )
        return 1
    print()
    print("Auto-retrain triggered; combining historical data with the labeled batch...")
    try:
        result, info = retrain_from_batch(config, args.input)
    except Exception as exc:  # noqa: BLE001 - surfaced cleanly to the operator
        _print_error(f"Auto-retrain failed: {exc}")
        return 1
    print(
        f"Retrain dataset: {info['rows_after_deduplication']:,} rows "
        f"({info['historical_rows']:,} historical + {info['batch_rows']:,} batch; "
        f"{info['replaced_existing_customers']} customer IDs replaced)"
    )
    print(f"Retrain pipeline: {result.run_id} -> {result.status.upper()}")
    if result.status == "succeeded":
        summary = result.manifest["summary"]
        print(
            f"Candidate {summary['candidate_version']} stage={summary['candidate_stage']}; "
            f"production={summary['production_version_after']}; "
            f"promoted={summary['promoted']}"
        )
        print(f"Reason: {summary['promotion_reason']}")
        return 0
    _print_error(result.error or "Retrain pipeline failed")
    return 1


def command_simulate_drift(args: argparse.Namespace, config: Config) -> int:
    simulation = config.raw.get("simulation", {}) or {}
    rows = args.rows or int(simulation.get("drift_rows", 800))
    seed = args.seed if args.seed is not None else int(simulation.get("drift_seed", 2025))
    weight = {"moderate": 0.5, "severe": 1.0}[args.severity]
    output = (
        _resolve_cli_path(args.output)
        if args.output
        else config.output_dir("incoming") / "churn_drift_batch.csv"
    )
    frame = generate_churn_data(
        n_rows=rows, seed=seed, drift_weight=weight, id_prefix="DRF"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Wrote {len(frame):,} drifted rows ({args.severity}) to {output}")
    print(f"Churn rate in shifted batch: {frame['churned'].mean():.2%}")
    print(
        "Shift preview: "
        f"tenure {frame['tenure_months'].mean():.1f} months, "
        f"satisfaction {frame['satisfaction_score'].mean():.2f}, "
        f"month-to-month {(frame['contract_type'] == 'month_to_month').mean():.0%}"
    )
    print("Next: churn-mlops monitor --input " + str(output) + " --auto-retrain")
    return 0


def command_reset(args: argparse.Namespace, config: Config) -> int:
    try:
        plan = reset_project(config, scope=args.scope, dry_run=True)
    except ResetError as exc:
        _print_error(str(exc))
        return 1
    existing = [target for target in plan["targets"] if target["exists"]]
    total_bytes = sum(target["size_bytes"] for target in existing)
    if not existing:
        print("Nothing to reset: no generated data, models, logs or artifacts were found.")
        return 0
    scope_label = "all generated state" if args.scope == "full" else "data files only"
    if args.dry_run:
        print(f"Dry run ({scope_label}) - would remove:")
        for target in existing:
            print(
                f"  - {target['path']} ({target['files']} files, "
                f"{_format_bytes(target['size_bytes'])})"
            )
        print(f"Total: {_format_bytes(total_bytes)}")
        return 0
    if not args.yes:
        print(f"This permanently deletes {scope_label} in {config.root}:")
        for target in existing:
            print(
                f"  - {target['path']} ({target['files']} files, "
                f"{_format_bytes(target['size_bytes'])})"
            )
        try:
            answer = input("Type 'reset' to confirm: ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in {"reset", "yes", "y"}:
            print("Aborted - nothing was deleted.")
            return 1
    try:
        result = reset_project(config, scope=args.scope)
    except ResetError as exc:
        _print_error(str(exc))
        return 1
    print(
        f"Reset complete ({scope_label}); freed {_format_bytes(result['freed_bytes'])}."
    )
    for path in result["removed"]:
        print(f"  removed {path}")
    if result.get("cleaned_directories"):
        print("  removed empty folders: " + ", ".join(result["cleaned_directories"]))
    print("Next step: churn-mlops run")
    return 0


def command_serve(args: argparse.Namespace, config: Config) -> int:
    import uvicorn

    from .api import create_app

    os.environ[ENV_CONFIG] = str(config.source_path)
    if args.reload:
        uvicorn.run(
            "churn_mlops.api:app",
            host=args.host,
            port=args.port,
            reload=True,
            log_level="info",
        )
    else:
        uvicorn.run(create_app(config=config), host=args.host, port=args.port, log_level="info")
    return 0


def command_dashboard(args: argparse.Namespace, config: Config) -> int:
    script = Path(__file__).with_name("dashboard.py")
    env = os.environ.copy()
    env[ENV_CONFIG] = str(config.source_path)
    package_parent = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = package_parent + os.pathsep + env.get("PYTHONPATH", "")
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.port",
        str(args.port),
        "--server.address",
        args.host,
        # Headless mode skips Streamlit's first-run email prompt and browser auto-open.
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    return subprocess.run(command, env=env, check=False).returncode


# ----------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="churn-mlops",
        description="Customer-churn MLOps pipeline: data -> validation -> training -> registry -> serving -> monitoring.",
    )
    parser.add_argument("--config", help="Path to config.yaml (default: config/config.yaml)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run the end-to-end pipeline")
    run.add_argument("--input", help="CSV file to use instead of the configured raw dataset")
    run.add_argument(
        "--refresh-data",
        action="store_true",
        help="Regenerate the synthetic raw dataset before running",
    )
    run.set_defaults(func=command_run)

    gen = subparsers.add_parser("generate-data", help="Generate a synthetic churn dataset")
    gen.add_argument("--rows", type=int, default=12_000)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--drift", type=float, default=0.0, help="Drift weight between 0 and 1")
    gen.add_argument("--id-prefix", default="CUS")
    gen.add_argument("--output", help="Output CSV (default: data.raw_path from config)")
    gen.set_defaults(func=command_generate_data)

    validate = subparsers.add_parser("validate", help="Validate a CSV against the data contract")
    validate.add_argument("--input", help="CSV to validate (default: data.raw_path from config)")
    validate.set_defaults(func=command_validate)

    predict = subparsers.add_parser("predict", help="Score a CSV with a registered model")
    predict.add_argument("--input", required=True, help="Feature CSV to score")
    predict.add_argument("--output", required=True, help="Where to write predictions CSV")
    predict.add_argument("--version", help="Model version (default: production)")
    predict.add_argument("--threshold", type=float, help="Override the decision threshold")
    predict.add_argument("--no-log", action="store_true", help="Do not write to the prediction log")
    predict.set_defaults(func=command_predict)

    models = subparsers.add_parser("models", help="List registered models")
    models.set_defaults(func=command_models)

    status = subparsers.add_parser("status", help="Show champion, last run and prediction-log summary")
    status.set_defaults(func=command_status)

    promote = subparsers.add_parser("promote", help="Manually promote a model version")
    promote.add_argument("--version", required=True)
    promote.add_argument("--force", action="store_true", help="Override failed quality gates")
    promote.add_argument("--reason", default="Manual promotion via CLI")
    promote.set_defaults(func=command_promote)

    rollback = subparsers.add_parser("rollback", help="Roll back to an archived model")
    rollback.add_argument("--version", help="Version to restore (default: previous production)")
    rollback.set_defaults(func=command_rollback)

    monitor = subparsers.add_parser("monitor", help="Compute drift and performance monitoring")
    monitor.add_argument("--input", help="Batch CSV to monitor (default: recent prediction log)")
    monitor.add_argument("--limit", type=int, default=5000, help="Max recent log rows to use")
    monitor.add_argument("--json", action="store_true", help="Print the full report as JSON")
    monitor.add_argument(
        "--auto-retrain",
        action="store_true",
        help="Retrain with historical + labeled batch data when monitoring recommends it",
    )
    monitor.set_defaults(func=command_monitor)

    drift = subparsers.add_parser("simulate-drift", help="Generate a drifted, labeled demo batch")
    drift.add_argument("--rows", type=int, default=None)
    drift.add_argument("--seed", type=int, default=None)
    drift.add_argument("--severity", choices=["moderate", "severe"], default="severe")
    drift.add_argument("--output", help="Output CSV (default: data/incoming/churn_drift_batch.csv)")
    drift.set_defaults(func=command_simulate_drift)

    reset = subparsers.add_parser(
        "reset", help="Delete generated data, models, logs and artifacts (clean slate)"
    )
    reset.add_argument(
        "--scope",
        choices=["full", "data"],
        default="full",
        help="'full' removes all generated state; 'data' removes only data files (default: full)",
    )
    reset.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")
    reset.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be removed without deleting anything",
    )
    reset.set_defaults(func=command_reset)

    serve = subparsers.add_parser("serve", help="Start the FastAPI prediction service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=command_serve)

    dashboard = subparsers.add_parser("dashboard", help="Start the Streamlit control room")
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8501)
    dashboard.set_defaults(func=command_dashboard)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        _print_error(str(exc))
        return 2
    try:
        return int(args.func(args, config))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except DataValidationError as exc:
        _print_error(str(exc))
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
