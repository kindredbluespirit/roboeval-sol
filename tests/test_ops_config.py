"""CPU tests for the production ops layer: config, provenance, tracking, systemd rendering."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from roboeval_sol.data.store import StoreReader, StoreWriter, encode_jpeg, merge_stores, validate_store
from roboeval_sol.ops import cli as ops_cli
from roboeval_sol.ops.config import (
    ConfigError,
    config_to_dict,
    default_config,
    dump_toml,
    flat_params,
    load_config_file,
    resolve_config,
    write_resolved_config,
)
from roboeval_sol.ops.provenance import write_manifest
from roboeval_sol.ops.systemd import (
    Controller,
    context_for,
    render_run_env,
    render_unit_files,
    unit_name,
    write_run_env,
)


def test_defaults_match_historical_run_sh():
    cfg = default_config("/tmp/rbe-root")
    assert cfg.run.name == "run1"
    assert cfg.train.steps == 30000
    assert cfg.train.batch_size == 4
    assert cfg.train.lr == pytest.approx(5e-5)
    assert cfg.train.save_every == 1000
    assert cfg.collect.episodes_per_family == 4
    assert cfg.collect.rollouts_per_seed == 2
    assert cfg.collect.noise == pytest.approx(0.01)
    assert cfg.collect.chunk_exec == 5
    assert cfg.collect.workers == 1
    assert cfg.eval.episodes == 10
    assert cfg.gpus.train == "0" and cfg.gpus.serve == "1"
    assert cfg.serve.port == 8765


def test_resolve_task_defaults_and_isolation():
    cfg = resolve_config(root="/tmp/rbe-root", task="LiftPot", environ={})
    assert cfg.name == "liftpot"
    assert cfg.run.families == ("LiftPot",)
    assert cfg.run.policies == ("liftpot",)
    assert cfg.run.stores == "data/stores/tasks/liftpot"
    assert cfg.run.task == "LiftPot"


def test_resolve_run_path_and_config_file(tmp_path):
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    (tmp_path / "configs" / "runs" / "myrun.toml").write_text(
        "[train]\nsteps = 123\nlr = 1e-4\n\n[collect]\nworkers = 3\n"
    )
    cfg = resolve_config(root=tmp_path, run="runs/myrun", environ={})
    assert cfg.name == "myrun"
    assert cfg.run_dir == (tmp_path / "runs" / "myrun").resolve()
    assert cfg.train.steps == 123
    assert cfg.train.lr == pytest.approx(1e-4)
    assert cfg.collect.workers == 3
    # env overrides config file
    cfg2 = resolve_config(root=tmp_path, run="myrun", environ={"TRAIN_STEPS": "7"})
    assert cfg2.train.steps == 7


def test_env_and_cli_override_and_runtime_overrides_file(tmp_path):
    ov = tmp_path / "overrides.json"
    ov.write_text(json.dumps({"collect": {"loop_rounds": 9}, "tracking": {"enabled": False}}))
    env = {
        "BATCH_SIZE": "8",
        "FAMILIES": "LiftPot PackBox",
        "TRAIN_GPU": "1",
        "RBE_OVERRIDES_FILE": str(ov),
    }
    cfg = resolve_config(root=tmp_path, run="x", environ=env,
                         cli_overrides={"train": {"steps": 50}})
    assert cfg.train.batch_size == 8
    assert cfg.train.steps == 50
    assert cfg.run.families == ("LiftPot", "PackBox")
    assert cfg.gpus.train == "1"
    assert cfg.collect.loop_rounds == 9
    assert cfg.tracking.enabled is False


def test_unknown_keys_and_bad_values_raise(tmp_path):
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    (tmp_path / "configs" / "runs" / "bad.toml").write_text("[train]\nnope = 1\n")
    with pytest.raises(ConfigError):
        resolve_config(root=tmp_path, run="bad", environ={})
    with pytest.raises(ConfigError):
        resolve_config(root=tmp_path, run="ok", task="NotATask", environ={})
    with pytest.raises(ConfigError):
        resolve_config(root=tmp_path, run="ok", environ={"COLLECT_WORKERS": "0"})
    with pytest.raises(ConfigError):
        resolve_config(root=tmp_path, run="bad name", environ={})


def test_dump_toml_roundtrip(tmp_path):
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    cfg = default_config(tmp_path, environ={})
    data = config_to_dict(cfg)
    path = tmp_path / "configs" / "runs" / "rt.toml"
    path.write_text(dump_toml(data))
    loaded = load_config_file(path)
    assert loaded["train"]["steps"] == cfg.train.steps
    assert loaded["run"]["families"] == list(cfg.run.families)
    flat = flat_params(data)
    assert flat["train.steps"] == str(cfg.train.steps)


def test_manifest_and_resolved_config(tmp_path):
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    cfg = resolve_config(root=tmp_path, run="mtest", environ={})
    p = write_resolved_config(cfg)
    assert p.exists() and "[train]" in p.read_text()
    m = write_manifest(cfg)
    data = json.loads(m.read_text())
    assert data["run_name"] == "mtest"
    assert data["config"]["train"]["steps"] == 30000
    assert "python" in data and "venvs" in data


def test_systemd_render_and_env(tmp_path):
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    cfg = resolve_config(root=tmp_path, run="svc", environ={})
    ctx = context_for(cfg)
    units = render_unit_files(ctx, template_dir=Path(__file__).resolve().parents[1] / "ops" / "systemd")
    trainer = units["roboeval-trainer@.service"]
    for placeholder in ("@REPO_ROOT@", "@TRAIN_PY@", "@SIM_PY@", "@RUNS_DIR@"):
        for content in units.values():
            assert placeholder not in content
    assert "roboeval_sol.ops role trainer --run %i" in trainer
    assert str(tmp_path) in trainer
    assert "EnvironmentFile=" in trainer and "/runs/svc" not in trainer  # %i used
    envs = render_run_env(cfg)
    assert "RBE_OVERRIDES_FILE" in envs["trainer"]
    assert "CUDA_VISIBLE_DEVICES=0" in envs["trainer"]
    assert "CUDA_VISIBLE_DEVICES=1" in envs["server"]
    assert "MUJOCO_GL=egl" in envs["collector"]
    files = write_run_env(cfg, overrides={"collect": {"workers": 2}})
    assert files["trainer"].exists()
    ov = json.loads((cfg.run_dir / "ops" / "overrides.json").read_text())
    assert ov["collect"]["workers"] == 2
    assert unit_name("trainer", "svc") == "roboeval-trainer@svc.service"


def test_controller_dry_run_records_commands():
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    ctl = Controller(runner=runner)
    ctl.start("roboeval-trainer@x.service")
    ctl.stop("roboeval-trainer@x.service")
    ctl.daemon_reload()
    assert calls[0][:3] == ["systemctl", "--user", "start"]
    assert calls[2][:3] == ["systemctl", "--user", "daemon-reload"]


def test_cli_up_dry_run_and_generate_plan(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ops_cli, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    rc = ops_cli.main(["up", "--run", "dryrun1", "--dry-run", "--generate"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "dry-run" in out
    assert "roboeval-trainer@dryrun1.service" in out
    assert not (tmp_path / "runs").exists()


def test_cli_init_writes_config(tmp_path, monkeypatch):
    monkeypatch.setattr(ops_cli, "ROOT", tmp_path)
    assert ops_cli.main(["init", "--run", "fresh"]) == 0
    path = tmp_path / "configs" / "runs" / "fresh.toml"
    assert path.exists()
    from roboeval_sol.ops.config import load_config_file

    data = load_config_file(path)
    assert data["train"]["steps"] == 30000
    # second init without --force refuses to overwrite
    assert ops_cli.main(["init", "--run", "fresh"]) == 1


# --------------------------------------------------------------------------- #
# Store merge + validation
# --------------------------------------------------------------------------- #


def _write_shard(root: Path, n_eps: int, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    w = StoreWriter(root, cameras=("head",), fps=20, info={"source": "rollout", "seed": seed})
    for k in range(n_eps):
        t = 4 + k
        arrays = {
            "state": rng.normal(size=(t, 6)).astype(np.float32),
            "actions": rng.normal(size=(t, 2)).astype(np.float32),
        }
        images = {"head": [encode_jpeg(np.full((4, 4, 3), (seed * 10 + k + i) % 255, np.uint8)) for i in range(t)]}
        w.add_episode(arrays, images, {"family": "LiftPot", "seed": seed * 10 + k, "success": True})
    w.close()
    return root


def test_merge_stores_roundtrip_and_validate(tmp_path):
    s1 = _write_shard(tmp_path / "w0", 2, seed=1)
    s2 = _write_shard(tmp_path / "w1", 1, seed=2)
    assert validate_store(s1) == [] and validate_store(s2) == []
    out = merge_stores([s1, s2], tmp_path / "merged", info={"workers": 2})
    assert validate_store(out) == []
    r = StoreReader(out)
    assert r.num_frames == 4 + 5 + 4  # t = 4, 5 for shard1; 4 for shard2
    assert len(r.episodes) == 3
    assert [e["episode_index"] for e in r.episodes] == [0, 1, 2]
    assert [e["start"] for e in r.episodes] == [0, 4, 9]
    assert r.meta["info"]["workers"] == 2
    assert r.meta["info"]["source"] == "rollout"
    np.testing.assert_array_equal(r.arrays["episode_index"], np.repeat([0, 1, 2], [4, 5, 4]))
    np.testing.assert_array_equal(r.arrays["frame_index"], np.concatenate([np.arange(4), np.arange(5), np.arange(4)]))
    # image bytes preserved in order
    img0 = bytes(r.image_bytes("head", 0))
    assert img0 == bytes(StoreReader(s1).image_bytes("head", 0))
    img3 = bytes(r.image_bytes("head", 4))
    assert img3 == bytes(StoreReader(s1).image_bytes("head", 4))
    img4 = bytes(r.image_bytes("head", 9))
    assert img4 == bytes(StoreReader(s2).image_bytes("head", 0))


def test_merge_stores_rejects_existing_and_schema_mismatch(tmp_path):
    s1 = _write_shard(tmp_path / "a", 1, seed=1)
    merge_stores([s1], tmp_path / "out")
    with pytest.raises(ValueError):
        merge_stores([s1], tmp_path / "out")
    # schema mismatch: different arrays
    bad = tmp_path / "bad"
    w = StoreWriter(bad, cameras=("head",), fps=20)
    w.add_episode(
        {"state": np.zeros((2, 6), np.float32), "extra": np.zeros((2,), np.float32)},
        {"head": [encode_jpeg(np.zeros((4, 4, 3), np.uint8))] * 2},
        {"family": "LiftPot"},
    )
    w.close()
    with pytest.raises(ValueError):
        merge_stores([s1, bad], tmp_path / "out2")


def test_validate_store_detects_corruption(tmp_path):
    s = _write_shard(tmp_path / "s", 1, seed=3)
    arrays = np.load(s / "arrays" / "state.npy")
    np.save(s / "arrays" / "state.npy", arrays[:-1])
    errs = validate_store(s)
    assert any("rows" in e for e in errs)


# --------------------------------------------------------------------------- #
# Collector task partitioning (no simulator needed)
# --------------------------------------------------------------------------- #


def test_collector_task_partition_deterministic():
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "collect_rollouts_mod",
        Path(__file__).resolve().parents[1] / "scripts" / "collect_rollouts.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    args = SimpleNamespace(
        families=["LiftPot", "PackBox"], episodes_per_family=3, rollouts_per_seed=2, seed_base=100
    )
    tasks = mod._build_tasks(args)
    assert len(tasks) == 12
    chunks = mod._partition_tasks(tasks, 3)
    assert len(chunks) == 3
    flat = [t for c in chunks for t in c]
    assert flat == tasks
    assert sorted(len(c) for c in chunks) == [4, 4, 4]
    assert mod._partition_tasks(tasks, 99) == [[t] for t in tasks]


# --------------------------------------------------------------------------- #
# MLflow tracking (skipped if mlflow is unavailable)
# --------------------------------------------------------------------------- #


def test_tracker_logs_to_sqlite(tmp_path):
    pytest.importorskip("mlflow")
    from roboeval_sol.ops.tracking import Tracker, flatten_eval_summary

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    db = tmp_path / "mlflow" / "mlflow.db"
    t = Tracker(
        run_dir,
        enabled=True,
        backend_uri=f"sqlite:///{db}",
        artifact_root=str(tmp_path / "artifacts"),
        experiment="test-exp",
    )
    assert t.start(tags={"role": "trainer"})
    assert (run_dir / "mlflow_run_id").exists()
    t.log_params({"train.steps": "10"})
    t.log_metrics({"train/loss": 0.5, "bad": "x"}, step=3)
    art = run_dir / "a.txt"
    art.write_text("hello")
    t.log_artifact(art)
    run_id = t.run_id
    t.end()
    # resume the same run and log eval metrics
    t2 = Tracker(run_dir, enabled=True, backend_uri=f"sqlite:///{db}",
                 artifact_root=str(tmp_path / "artifacts"), experiment="test-exp")
    assert t2.start(tags={"role": "eval"})
    assert t2.run_id == run_id
    t2.log_metrics(flatten_eval_summary({"episodes": [
        {"family": "LiftPot", "success": True, "tp": 1.0, "score": 0.9},
        {"family": "LiftPot", "success": False, "tp": 0.0, "score": 0.1},
    ]}), step=10)
    t2.end()
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{db}")
    run = mlflow.get_run(run_id)
    assert run.data.params["train.steps"] == "10"
    assert run.data.metrics["train/loss"] == pytest.approx(0.5)
    assert run.data.metrics["eval/LiftPot/success"] == pytest.approx(0.5)
    assert run.data.metrics["eval/all/score"] == pytest.approx(0.5)


def test_tracker_degrades_when_disabled(tmp_path):
    from roboeval_sol.ops.tracking import Tracker

    t = Tracker(tmp_path, enabled=False, backend_uri="sqlite:///nonexistent/x.db")
    assert t.start() is False
    t.log_metrics({"x": 1.0}, step=1)
    t.end()
