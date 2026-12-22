"""MLflow tracking wrapper with graceful fallback to local jsonl metrics.

MLflow is imported lazily and is only required in the training/ops venv; the
simulator venv must not import this module's optional dependency.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Mapping

log = logging.getLogger(__name__)


class Tracker:
    """Thin wrapper around an MLflow run, persisted per RoboEval run directory."""

    def __init__(
        self,
        run_dir: Path,
        *,
        enabled: bool = True,
        backend_uri: str = "",
        artifact_root: str = "",
        experiment: str = "roboeval",
        run_name: str | None = None,
    ):
        self.run_dir = Path(run_dir)
        self.enabled = bool(enabled)
        self.backend_uri = backend_uri
        self.artifact_root = artifact_root
        self.experiment = experiment or "roboeval"
        self.run_name = run_name or self.run_dir.name
        self._mlflow = None
        self._active = False
        self.run_id_file = self.run_dir / "mlflow_run_id"
        self.run_id: str | None = None

    # -- lifecycle --------------------------------------------------------- #
    def _ensure_mlflow(self):
        if self._mlflow is not None:
            return self._mlflow
        try:
            import mlflow  # noqa: PLC0415
        except Exception as e:  # noqa: BLE001
            log.warning("MLflow unavailable (%s); tracking disabled", e)
            self.enabled = False
            return None
        self._mlflow = mlflow
        return mlflow

    def start(self, tags: Mapping[str, Any] | None = None) -> bool:
        if not self.enabled:
            return False
        mlflow = self._ensure_mlflow()
        if mlflow is None:
            return False
        try:
            uri = self.backend_uri or os.environ.get("MLFLOW_TRACKING_URI", "")
            if uri:
                # ensure sqlite parent dirs exist
                if uri.startswith("sqlite:///"):
                    db_path = Path(uri[len("sqlite:///") :])
                    db_path.parent.mkdir(parents=True, exist_ok=True)
                mlflow.set_tracking_uri(uri)
            if self.artifact_root:
                Path(self.artifact_root).mkdir(parents=True, exist_ok=True)
                try:
                    mlflow.create_experiment(
                        self.experiment, artifact_location=Path(self.artifact_root).as_uri()
                    )
                except Exception:  # noqa: BLE001 - already exists or unsupported backend
                    pass
            mlflow.set_experiment(self.experiment)
            run_id = None
            if self.run_id_file.exists():
                run_id = self.run_id_file.read_text().strip() or None
            if run_id is not None:
                try:
                    mlflow.start_run(run_id=run_id)
                except Exception:  # noqa: BLE001 - run missing, start a new one
                    run_id = None
                    mlflow.start_run(run_name=self.run_name)
            else:
                mlflow.start_run(run_name=self.run_name)
            self._active = True
            got = mlflow.active_run()
            self.run_id = got.info.run_id if got is not None else None
            if self.run_id:
                tmp = self.run_id_file.with_suffix(".tmp")
                self.run_dir.mkdir(parents=True, exist_ok=True)
                tmp.write_text(self.run_id + "\n")
                os.replace(tmp, self.run_id_file)
            if tags:
                self.set_tags(tags)
            log.info("MLflow tracking run=%s experiment=%s uri=%s", self.run_id, self.experiment, uri)
            return True
        except Exception as e:  # noqa: BLE001
            log.warning("failed to start MLflow tracking (%s); continuing without tracking", e)
            self.enabled = False
            self._active = False
            return False

    def end(self) -> None:
        if not self._active or self._mlflow is None:
            return
        try:
            self._mlflow.end_run()
        except Exception:  # noqa: BLE001
            pass
        self._active = False

    # -- logging ----------------------------------------------------------- #
    def set_tags(self, tags: Mapping[str, Any]) -> None:
        if not self._active or self._mlflow is None:
            return
        try:
            self._mlflow.set_tags({str(k): str(v) for k, v in tags.items() if v is not None})
        except Exception as e:  # noqa: BLE001
            log.debug("set_tags failed: %s", e)

    def log_params(self, params: Mapping[str, Any]) -> None:
        if not self._active or self._mlflow is None:
            return
        clean = {}
        for k, v in params.items():
            if v is None:
                continue
            s = str(v)
            if len(s) > 500:
                s = s[:497] + "..."
            clean[str(k)[:250]] = s
        try:
            self._mlflow.log_params(clean)
        except Exception as e:  # noqa: BLE001
            log.debug("log_params failed: %s", e)

    def log_metrics(self, metrics: Mapping[str, Any], step: int | None = None) -> None:
        if not self._active or self._mlflow is None:
            return
        clean: dict[str, float] = {}
        for k, v in metrics.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv != fv:  # NaN
                continue
            clean[str(k)] = fv
        if not clean:
            return
        try:
            self._mlflow.log_metrics(clean, step=step)
        except Exception as e:  # noqa: BLE001
            log.debug("log_metrics failed: %s", e)

    def log_artifact(self, path: str | Path) -> None:
        if not self._active or self._mlflow is None:
            return
        p = Path(path)
        if not p.exists():
            return
        try:
            self._mlflow.log_artifact(str(p))
        except Exception as e:  # noqa: BLE001
            log.debug("log_artifact failed: %s", e)

    def __enter__(self) -> "Tracker":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.end()


def tracker_from_config(cfg, *, run_name: str | None = None) -> Tracker:
    """Create a Tracker from an ops ``Config``."""
    t = cfg.tracking
    return Tracker(
        cfg.run_dir,
        enabled=t.enabled,
        backend_uri=t.backend_uri,
        artifact_root=t.artifact_root,
        experiment=t.experiment,
        run_name=run_name or cfg.name,
    )


def flatten_eval_summary(summary: Mapping[str, Any]) -> dict[str, float]:
    """Aggregate a collect/eval summary.json into per-family metrics."""
    from collections import defaultdict

    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in summary.get("episodes", []):
        by[str(ep.get("family", "unknown"))].append(ep)
    out: dict[str, float] = {}
    for fam, eps in by.items():
        n = len(eps)
        if not n:
            continue
        out[f"eval/{fam}/success"] = sum(bool(e.get("success")) for e in eps) / n
        out[f"eval/{fam}/tp"] = sum(float(e.get("tp", 0.0) or 0.0) for e in eps) / n
        out[f"eval/{fam}/score"] = sum(float(e.get("score", 0.0) or 0.0) for e in eps) / n
        out[f"eval/{fam}/episodes"] = float(n)
    if by:
        total = sum(len(v) for v in by.values())
        out["eval/all/success"] = sum(
            bool(e.get("success")) for eps in by.values() for e in eps
        ) / total
        out["eval/all/score"] = sum(
            float(e.get("score", 0.0) or 0.0) for eps in by.values() for e in eps
        ) / total
    return out
