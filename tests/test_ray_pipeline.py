from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("ray_pipeline", ROOT / "scripts" / "ray_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_checkpoint_and_round_helpers(tmp_path):
    m = _load()
    run = tmp_path / "run"
    (run / "policies" / "step_000100").mkdir(parents=True)
    assert m._latest_checkpoint(run) == (None, None)
    (run / "policies" / "step_000100" / "STEP").write_text("100\n")
    (run / "policies" / "LATEST").write_text("step_000100\n")
    assert m._latest_checkpoint(run) == ("step_000100", 100)
    (run / "rollouts" / "round_0003").mkdir(parents=True)
    (run / "rollouts" / "round_0007").mkdir(parents=True)
    (run / "rollouts" / "round_notanumber").mkdir(parents=True)
    assert m._next_round_index(run) == 8
    assert m._pid_alive(run, "trainer") is False


def test_pid_alive(tmp_path):
    m = _load()
    import os

    (tmp_path / "trainer.pid").write_text(f"{os.getpid()}\n")
    assert m._pid_alive(tmp_path, "trainer") is True
    (tmp_path / "trainer.pid").write_text("99999999\n")
    assert m._pid_alive(tmp_path, "trainer") is False
