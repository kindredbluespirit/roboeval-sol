"""MLflow tracking wrapper with graceful fallback.

The training and simulator venvs only need ``mlflow-skinny``; the tracking
server itself runs from ``.venv-ops``. All processes of one training run log to
the same MLflow run id (``<run>/mlflow_run_id``) over the tracking server HTTP
API, so trainer, collectors and evals show up together in the MLflow UI.

If MLflow is missing or the tracking server is unreachable, ``Tracker.start``
logs a warning and disables itself; callers never fail because of tracking.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Mapping

log = logging.getLogger(__name__)

DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
DEFAULT_EXPERIMENT = "roboeval"


def tracking_enabled_from_env() -> bool:
    v = os.environ.get("RBE_TRACKING", "1").strip().lower()
    return v not in ("0", "false", "no", "off", "")


def tracking_uri_from_env() -> str:
    return (
        os.environ.get("MLFLOW_TRACKING_URI")
        or os.environ.get("RBE_MLFLOW_URI")
        or DEFAULT_TRACKING_URI
    )


def experiment_from_env() -> str:
    return os.environ.get("RBE_MLFLOW_EXPERIMENT") or DEFAULT_EXPERIMENT


class Tracker:
    """Thin wrapper around an MLflow run, persisted per RoboEval run directory."""

    def __init__(
        self,
        run_dir: Path,
        *,
        enabled: bool = True,
        backend_uri: str = "",
        experiment: str = "",
        run_name: str | None = None,
    ):
        self.run_dir = Path(run_dir)
        self.enabled = bool(enabled)
        self.backend_uri = backend_uri or tracking_uri_from_env()
        self.experiment = experiment or experiment_from_env()
        self.run_name = run_name or self.run_dir.name
        self._mlflow = None
        self._active = False
        self.run_id_file = self.run_dir / "mlflow_run_id"
        self.experiment_file = self.run_dir / "mlflow_experiment"
        self.run_id: str | None = None
        # The trainer records its experiment name next to the run id so that
        # collector/eval processes attach to the same experiment even if the
        # environment override was not passed to them.
        if self.experiment_file.exists():
            try:
                saved = self.experiment_file.read_text().strip()
                if saved:
                    self.experiment = saved
            except OSError:
                pass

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
            uri = self.backend_uri or tracking_uri_from_env()
            if uri.startswith("sqlite:///"):
                db_path = Path(uri[len("sqlite:///") :])
                db_path.parent.mkdir(parents=True, exist_ok=True)
                mlflow.set_tracking_uri(uri)
            elif uri.startswith("file://"):
                mlflow.set_tracking_uri(uri)
            else:
                # HTTP tracking server: keep client HTTP timeouts short so an
                # unreachable server disables tracking quickly instead of hanging
                # the trainer at start.
                os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
                os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
                mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(self.experiment)
            run_id = None
            if self.run_id_file.exists():
                run_id = self.run_id_file.read_text().strip() or None
            if run_id is not None:
                try:
                    mlflow.start_run(run_id=run_id)
                except Exception as run_exc:  # noqa: BLE001 - run missing, start a new one
                    log.warning("could not attach to MLflow run %s (%s); starting a new run", run_id, run_exc)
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
                exp_tmp = self.experiment_file.with_suffix(".tmp")
                exp_tmp.write_text(self.experiment + "\n")
                os.replace(exp_tmp, self.experiment_file)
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

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        if not self._active or self._mlflow is None:
            return
        p = Path(path)
        if not p.exists():
            return
        try:
            if artifact_path:
                self._mlflow.log_artifact(str(p), artifact_path=artifact_path)
            else:
                self._mlflow.log_artifact(str(p))
        except Exception as e:  # noqa: BLE001
            log.debug("log_artifact failed: %s", e)

    def __enter__(self) -> "Tracker":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.end()


def tracker_for_run_dir(
    run_dir: str | Path | None,
    *,
    run_name: str | None = None,
    require_run_id: bool = True,
    tags: Mapping[str, Any] | None = None,
) -> Tracker | None:
    """Return a started ``Tracker`` for an existing tracked run, else ``None``.

    With ``require_run_id=True`` (default) only runs that already have an
    ``mlflow_run_id`` file (created by the trainer) are tracked, so standalone
    collector/eval invocations do not create orphan MLflow runs. Pass
    ``require_run_id=False`` to start tracking for a pre-existing run dir.
    """
    if not run_dir or not tracking_enabled_from_env():
        return None
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return None
    if require_run_id and not (run_dir / "mlflow_run_id").exists():
        return None
    t = Tracker(run_dir, enabled=True, run_name=run_name)
    if not t.start(tags=tags):
        return None
    return t


def parse_step_from_checkpoint(checkpoint: Any) -> int | None:
    """Extract the optimizer step from a checkpoint name/path like step_160000."""
    if checkpoint is None:
        return None
    s = str(checkpoint).rstrip("/")
    m = re.search(r"step[_-]?(\d+)", Path(s).name) or re.search(r"step[_-]?(\d+)", s)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def flatten_eval_summary(summary: Mapping[str, Any], *, prefix: str = "eval") -> dict[str, float]:
    """Aggregate an eval / collect summary.json into flat per-family metrics."""
    from collections import defaultdict

    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in summary.get("episodes", []) or []:
        by[str(ep.get("family", "unknown"))].append(ep)
    out: dict[str, float] = {}
    for fam, eps in by.items():
        n = len(eps)
        if not n:
            continue
        out[f"{prefix}/{fam}/success"] = sum(bool(e.get("success")) for e in eps) / n
        out[f"{prefix}/{fam}/tp"] = sum(float(e.get("tp", 0.0) or 0.0) for e in eps) / n
        out[f"{prefix}/{fam}/score"] = sum(float(e.get("score", 0.0) or 0.0) for e in eps) / n
        out[f"{prefix}/{fam}/episodes"] = float(n)
    if by:
        total = sum(len(v) for v in by.values())
        out[f"{prefix}/all/success"] = sum(
            bool(e.get("success")) for eps in by.values() for e in eps
        ) / total
        out[f"{prefix}/all/tp"] = sum(
            float(e.get("tp", 0.0) or 0.0) for eps in by.values() for e in eps
        ) / total
        out[f"{prefix}/all/score"] = sum(
            float(e.get("score", 0.0) or 0.0) for eps in by.values() for e in eps
        ) / total
        out[f"{prefix}/all/episodes"] = float(total)
    # eval_gui summaries carry top-level aggregates and score components too
    for key in ("success", "tp", "score"):
        if key in summary and f"{prefix}/all/{key}" not in out:
            out[f"{prefix}/all/{key}"] = float(summary[key] or 0.0)
    comps = summary.get("score_components") or {}
    if isinstance(comps, Mapping):
        for k, v in comps.items():
            try:
                out[f"{prefix}/all/component_{k}"] = float(v)
            except (TypeError, ValueError):
                continue
    return out


def log_summary_to_tracker(
    tracker: Tracker | None,
    summary: Mapping[str, Any],
    summary_path: str | Path | None,
    *,
    prefix: str = "eval",
    step: int | None = None,
    artifact_subdir: str | None = None,
    extra_tags: Mapping[str, Any] | None = None,
) -> None:
    """Log flat eval/rollout metrics and the summary.json artifact."""
    if tracker is None:
        return
    metrics = flatten_eval_summary(summary, prefix=prefix)
    if "seconds" in summary:
        try:
            metrics[f"{prefix}/seconds"] = float(summary["seconds"])
        except (TypeError, ValueError):
            pass
    if step is None:
        step = parse_step_from_checkpoint(summary.get("checkpoint"))
    tracker.log_metrics(metrics, step=step)
    if extra_tags:
        tracker.set_tags(extra_tags)
    if summary_path is not None:
        tracker.log_artifact(summary_path, artifact_path=artifact_subdir)
