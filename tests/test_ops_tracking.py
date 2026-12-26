from __future__ import annotations

import json

from roboeval_sol.ops.provenance import build_manifest, load_manifest, write_manifest
from roboeval_sol.ops.tracking import (
    Tracker,
    flatten_eval_summary,
    parse_step_from_checkpoint,
)

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_parse_step_from_checkpoint():
    assert parse_step_from_checkpoint("runs/x/policies/step_160000") == 160000
    assert parse_step_from_checkpoint("/a/b/step_000500/") == 500
    assert parse_step_from_checkpoint("step-42") == 42
    assert parse_step_from_checkpoint(None) is None
    assert parse_step_from_checkpoint("/a/b/LATEST") is None


def test_flatten_eval_summary():
    summary = {
        "episodes": [
            {"family": "LiftPot", "success": True, "tp": 1.0, "score": 0.9},
            {"family": "LiftPot", "success": False, "tp": 0.5, "score": 0.4},
            {"family": "PackBox", "success": True, "tp": 1.0, "score": 0.8},
        ],
        "seconds": 12.0,
    }
    out = flatten_eval_summary(summary, prefix="eval")
    assert abs(out["eval/LiftPot/success"] - 0.5) < 1e-9
    assert abs(out["eval/LiftPot/tp"] - 0.75) < 1e-9
    assert abs(out["eval/LiftPot/episodes"] - 2.0) < 1e-9
    assert abs(out["eval/all/success"] - 2 / 3) < 1e-9
    assert abs(out["eval/all/score"] - (0.9 + 0.4 + 0.8) / 3) < 1e-9
    assert out["eval/all/episodes"] == 3.0


def test_flatten_eval_summary_gui_shape():
    summary = {
        "episodes": [{"family": "LiftPot", "success": True, "tp": 0.5, "score": 0.7}],
        "success": 1.0,
        "tp": 0.5,
        "score": 0.7,
        "score_components": {"outcome": 0.7, "safety": 1.0},
    }
    out = flatten_eval_summary(summary, prefix="eval")
    assert out["eval/all/success"] == 1.0
    assert out["eval/all/component_outcome"] == 0.7


def test_tracker_degrades_gracefully(tmp_path):
    # No MLflow server on this port: start() must return False and no-op logging.
    t = Tracker(tmp_path, enabled=True, backend_uri="http://127.0.0.1:9", experiment="t")
    import os

    old = os.environ.get("MLFLOW_HTTP_REQUEST_MAX_RETRIES")
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
    try:
        assert t.start() is False
    finally:
        if old is None:
            os.environ.pop("MLFLOW_HTTP_REQUEST_MAX_RETRIES", None)
        else:
            os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = old
    t.log_metrics({"x": 1.0}, step=1)
    t.log_params({"a": 1})
    t.log_artifact(tmp_path / "missing.json")
    t.end()


def test_tracker_disabled_noop(tmp_path):
    t = Tracker(tmp_path, enabled=False)
    assert t.start() is False
    assert t.run_id is None
    t.end()


def test_manifest_roundtrip(tmp_path):
    write_manifest(ROOT, tmp_path, extra={"task": "LiftPot"})
    m = load_manifest(tmp_path)
    assert m is not None
    assert m["task"] == "LiftPot"
    assert m["git"]["sha"]
    assert "python" in m
    # write_manifest keeps existing file unless force
    (tmp_path / "manifest.json").write_text('{"kept": true}')
    write_manifest(ROOT, tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text()) == {"kept": True}
    write_manifest(ROOT, tmp_path, force=True)
    assert "git" in load_manifest(tmp_path)
    assert build_manifest(ROOT, tmp_path)["run_name"] == tmp_path.name
