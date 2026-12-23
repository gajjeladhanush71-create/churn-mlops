"""A lightweight, file-based experiment tracker.

Every training run is written as a self-contained JSON record under
``<paths.tracking>/<run_id>.json``. It is intentionally small and transparent;
swapping this class for MLflow or another backend only requires keeping the
``log_run`` signature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .utils import atomic_write_json, read_json, to_builtin, utc_now_iso


class LocalTracker:
    def __init__(self, tracking_dir: str | Path):
        # Created lazily on the first write so read-only callers (the dashboard,
        # reset dry-runs) do not recreate directories after a workspace reset.
        self.dir = Path(tracking_dir)

    def log_run(
        self,
        run_id: str,
        run_name: str,
        run_type: str,
        params: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        tags: dict[str, Any] | None = None,
        artifacts: list[str] | None = None,
        duration_seconds: float | None = None,
        status: str = "finished",
    ) -> Path:
        record = to_builtin(
            {
                "run_id": run_id,
                "run_name": run_name,
                "run_type": run_type,
                "status": status,
                "logged_at": utc_now_iso(),
                "duration_seconds": duration_seconds,
                "params": params or {},
                "metrics": metrics or {},
                "tags": tags or {},
                "artifacts": artifacts or [],
            }
        )
        safe_id = run_id.replace("/", "_").replace("\\", "_")
        return atomic_write_json(self.dir / f"{safe_id}.json", record)

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        for path in sorted(self.dir.glob("*.json")):
            try:
                record = read_json(path)
            except (OSError, ValueError):
                continue
            if isinstance(record, dict) and "run_id" in record:
                runs.append(record)
        runs.sort(key=lambda r: str(r.get("logged_at", "")), reverse=True)
        return runs

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        safe_id = run_id.replace("/", "_").replace("\\", "_")
        path = self.dir / f"{safe_id}.json"
        if not path.is_file():
            return None
        return read_json(path)

    def summary_rows(self) -> list[dict[str, Any]]:
        """Flatten runs into rows suitable for a table or CSV export."""
        rows: list[dict[str, Any]] = []
        for run in self.list_runs():
            metrics = run.get("metrics", {})
            rows.append(
                {
                    "run_id": run.get("run_id"),
                    "run_name": run.get("run_name"),
                    "run_type": run.get("run_type"),
                    "status": run.get("status"),
                    "logged_at": run.get("logged_at"),
                    "model_name": (run.get("params") or {}).get("model_name")
                    or run.get("tags", {}).get("model_name"),
                    "cv_roc_auc": metrics.get("cv_roc_auc"),
                    "validation_roc_auc": metrics.get("validation_roc_auc"),
                    "test_roc_auc": metrics.get("test_roc_auc"),
                    "test_f1": metrics.get("test_f1"),
                    "test_recall": metrics.get("test_recall"),
                    "duration_seconds": run.get("duration_seconds"),
                }
            )
        return rows
