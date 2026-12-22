"""CPU tests for the production ops layer: config, provenance, MLflow tracking."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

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
from roboeval_sol.ops.provenance import load_manifest, write_manifest
from roboeval_sol.ops.systemd import (
    Controller,
    context_for,
    render_run_env,
    render_unit_files,
    unit_name,
    write_run_env,
)
from roboeval_sol.ops.tracking import Tracker, flatten_eval_summary


def test_defaults_match_current_run_sh():
    cfg = default_config("/tmp/rbe-root")
    assert cfg.run.name == "run1"
    assert cfg.train.steps == 30000
    assert cfg.train.resolved_bc_steps == 30000
    assert cfg.train.batch_size == 4
    assert cfg.train.lr == pytest.approx(5e-5)
    assert cfg.train.beta1 == pytest.approx(0.9)
    assert cfg.train.beta2 == pytest.approx(0.95)
    assert cfg.train.warmup_steps == 1000
    assert cfg.train.resolved_decay_steps == 30000
    assert cfg.train.min_lr == pytest.approx(2.5e-6)
    assert cfg.train.rollout_window == 6
    assert cfg.train.rollout_decay == pytest.approx(0.8)
    assert cfg.train.rollout_decay_steps == 1000
    assert cfg.train.save_every == 1000
    assert cfg.collect.episodes_per_family == 4
    assert cfg.collect.rollouts_per_seed == 2
    assert cfg.collect.noise == pytest.approx(0.01)
    assert cfg.collect.chunk_exec == 5
    assert cfg.collect.workers == 1
    assert cfg.eval.episodes == 10
    assert cfg.eval.seed_base == 2000000
    assert cfg.gate.success == pytest.approx(0.70)
    assert cfg.gate.tp == pytest.approx(0.90)
    assert cfg.gate.require is True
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
    # -1 sentinels follow steps unless overridden
    assert cfg.train.resolved_bc_steps == 123
    assert cfg.train.resolved_decay_steps == 123
    # env overrides config file
    cfg2 = resolve_config(root=tmp_path, run="myrun", environ={"TRAIN_STEPS": "7"})
    assert cfg2.train.steps == 7


def test_bc_finetune_env_semantics(tmp_path):
    env = {
        "RESUME_FROM": "runs/liftpot_bc/policies/step_050000",
        "BC_STEPS": "90000",
        "TRAIN_STEPS": "90000",
        "BC_DECAY_STEPS": "0",
        "LR": "5e-6",
        "BC_ONLY": "1",
        "BC_GATE_SUCCESS": "0.8",
        "REQUIRE_BC_GATE": "0",
    }
    cfg = resolve_config(root=tmp_path, run="liftpot_bc_2k", task="LiftPot", environ=env)
    assert cfg.train.resume_from == "runs/liftpot_bc/policies/step_050000"
    assert cfg.train.resolved_bc_steps == 90000
    assert cfg.train.resolved_bc_decay_steps == 0
    assert cfg.train.lr == pytest.approx(5e-6)
    assert cfg.train.bc_only is True
    assert cfg.gate.success == pytest.approx(0.8)
    assert cfg.gate.require is False
    # empty RESUME_FROM keeps the auto-empty default
    cfg2 = resolve_config(root=tmp_path, run="x", environ={"RESUME_FROM": ""})
    assert cfg2.train.resume_from == ""


def test_env_and_cli_override_and_runtime_overrides_file(tmp_path):
    ov = tmp_path / "overrides.json"
    ov.write_text(json.dumps({"collect": {"loop_rounds": 9}, "tracking": {"enabled": False}}))
    env = {
        "BATCH_SIZE": "8",
        "FAMILIES": "LiftPot PackBox",
        "TRAIN_GPU": "1",
        "RBE_OVERRIDES_FILE": str(ov),
    }
    cfg = resolve_config(
        root=tmp_path,
        run="x",
        environ=env,
        cli_overrides={"train": {"steps": 50}},
    )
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
    with pytest.raises(ConfigError):
        resolve_config(root=tmp_path, run="ok", environ={"BC_DECAY_STEPS": "-2"})
    with pytest.raises(ConfigError):
        resolve_config(root=tmp_path, run="ok", environ={"BC_GATE_SUCCESS": "1.5"})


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
    assert flat["gate.success"] == str(cfg.gate.success)


def test_manifest_and_resolved_config(tmp_path):
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    cfg = resolve_config(root=tmp_path, run="mtest", environ={})
    p = write_resolved_config(cfg)
    assert p.exists() and "[train]" in p.read_text()
    m = write_manifest(cfg)
    data = load_manifest(cfg.run_dir)
    assert data is not None
    assert data["run_name"] == "mtest"
    assert data["config"]["train"]["steps"] == 30000
    assert "python" in data and "venvs" in data and "git" in data
    # write_manifest(force=False) keeps the original manifest
    data["marker"] = "keep"
    m.write_text(json.dumps(data))
    write_manifest(cfg, force=False)
    assert json.loads(m.read_text())["marker"] == "keep"


def test_tracker_degrades_when_disabled(tmp_path):
    t = Tracker(tmp_path, enabled=False, backend_uri="sqlite:///nonexistent/x.db")
    assert t.start() is False
    t.log_metrics({"x": 1.0}, step=1)
    t.end()


def test_flatten_eval_summary():
    metrics = flatten_eval_summary(
        {
            "episodes": [
                {"family": "LiftPot", "success": True, "tp": 1.0, "score": 0.9},
                {"family": "LiftPot", "success": False, "tp": 0.0, "score": 0.1},
            ]
        }
    )
    assert metrics["eval/LiftPot/success"] == pytest.approx(0.5)
    assert metrics["eval/all/score"] == pytest.approx(0.5)
    assert metrics["eval/LiftPot/episodes"] == 2.0


def test_systemd_render_and_env(tmp_path):
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    cfg = resolve_config(root=tmp_path, run="svc", environ={})
    ctx = context_for(cfg)
    template_dir = Path(__file__).resolve().parents[1] / "ops" / "systemd"
    units = render_unit_files(ctx, template_dir=template_dir)
    for placeholder in ("@REPO_ROOT@", "@TRAIN_PY@", "@SIM_PY@", "@OPS_PY@", "@RUNS_DIR@"):
        for content in units.values():
            assert placeholder not in content
    assert "roboeval_sol.ops role trainer --run %i" in units["roboeval-trainer@.service"]
    assert str(tmp_path) in units["roboeval-trainer@.service"]
    assert "@OPS_PY@" not in units["roboeval-eval@.service"]
    assert cfg.ops_py.as_posix() in units["roboeval-mlflow.service"]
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


def test_prepare_run_persists_effective_config_for_roles(tmp_path, monkeypatch):
    monkeypatch.setattr(ops_cli, "ROOT", tmp_path)
    cfg = resolve_config(
        root=tmp_path,
        run="rolecheck",
        task="LiftPot",
        environ={
            "RESUME_FROM": "runs/base/policies/step_050000",
            "BC_STEPS": "90000",
            "BC_DECAY_STEPS": "0",
            "LR": "5e-6",
            "BC_ONLY": "1",
        },
    )
    ops_cli._prepare_run(cfg)
    ov_path = cfg.run_dir / "ops" / "overrides.json"
    assert ov_path.exists()
    # A role process only sees RBE_OVERRIDES_FILE + run name; reproduce that.
    role_cfg = resolve_config(
        root=tmp_path,
        run="rolecheck",
        environ={"RBE_OVERRIDES_FILE": str(ov_path)},
    )
    assert role_cfg.train.bc_only is True
    assert role_cfg.train.resume_from == "runs/base/policies/step_050000"
    assert role_cfg.train.resolved_bc_steps == 90000
    assert role_cfg.train.resolved_bc_decay_steps == 0
    assert role_cfg.train.lr == pytest.approx(5e-6)
    assert role_cfg.stores == cfg.stores

    # A later CLI command with no env vars reuses the persisted run config.
    from types import SimpleNamespace

    ns = SimpleNamespace(
        command="eval", run="rolecheck", task=None, config=None, rounds=None,
        sleep=None, steps=None, episodes=None, no_mlflow=False,
    )
    later = ops_cli._resolve(ns)
    assert later.train.bc_only is True
    assert later.train.resume_from == "runs/base/policies/step_050000"
    assert later.train.resolved_bc_decay_steps == 0


def test_build_train_argv_bc_finetune(tmp_path):
    cfg = resolve_config(
        root=tmp_path,
        run="liftpot_bc_2k",
        task="LiftPot",
        environ={
            "RESUME_FROM": "runs/liftpot_bc/policies/step_050000",
            "BC_STEPS": "90000",
            "BC_DECAY_STEPS": "0",
            "LR": "5e-6",
            "BC_ONLY": "1",
        },
    )
    argv = ops_cli.build_train_argv(cfg)
    assert "--bc-only" in argv
    assert argv[argv.index("--steps") + 1] == "90000"
    assert argv[argv.index("--decay-steps") + 1] == "0"
    assert float(argv[argv.index("--lr") + 1]) == pytest.approx(5e-6)
    assert argv[argv.index("--resume-from") + 1] == "runs/liftpot_bc/policies/step_050000"
    assert "--resume" in argv
    assert argv[argv.index("--scripted-stores") + 1] == str(cfg.stores)
    assert "--config-snapshot" in argv and "--manifest" in argv


def test_compute_gate_thresholds():
    summary = {
        "episodes": [
            {"family": "LiftPot", "success": True, "tp": 1.0, "score": 1.0},
            {"family": "LiftPot", "success": True, "tp": 1.0, "score": 0.9},
            {"family": "LiftPot", "success": False, "tp": 0.5, "score": 0.2},
            {"family": "LiftPot", "success": False, "tp": 0.25, "score": 0.1},
        ]
    }
    g = ops_cli.compute_gate(summary, success_thr=0.5, tp_thr=0.6)
    assert g["success"] == pytest.approx(0.5)
    assert g["tp"] == pytest.approx(0.6875)
    assert g["passed"] is True
    g2 = ops_cli.compute_gate(summary, success_thr=0.7, tp_thr=0.9)
    assert g2["passed"] is False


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


def test_cli_up_and_bc_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ops_cli, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    rc = ops_cli.main(["up", "--run", "dryrun1", "--dry-run", "--generate"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "dry-run" in out
    assert "roboeval-trainer@dryrun1.service" in out
    assert not (tmp_path / "runs").exists()

    rc = ops_cli.main(
        [
            "bc",
            "--run",
            "dryrun2",
            "--task",
            "LiftPot",
            "--steps",
            "90000",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "bc_only=True steps=90000" in out
    assert "roboeval-trainer@dryrun2.service" in out
    assert not (tmp_path / "runs").exists()


def test_cli_init_writes_config(tmp_path, monkeypatch):
    monkeypatch.setattr(ops_cli, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    assert ops_cli.main(["init", "--run", "fresh"]) == 0
    path = tmp_path / "configs" / "runs" / "fresh.toml"
    assert path.exists()
    data = load_config_file(path)
    assert data["train"]["steps"] == 30000
    assert data["gate"]["success"] == pytest.approx(0.70)
    assert data["paths"]["ops_py"] == ""
    assert ops_cli.main(["init", "--run", "fresh"]) == 1


def test_tracker_logs_to_sqlite(tmp_path):
    pytest.importorskip("mlflow")
    from roboeval_sol.ops.tracking import flatten_eval_summary as flatten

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
    assert run_id
    t.end()
    # resume the same run and log eval metrics
    t2 = Tracker(
        run_dir,
        enabled=True,
        backend_uri=f"sqlite:///{db}",
        artifact_root=str(tmp_path / "artifacts"),
        experiment="test-exp",
    )
    assert t2.start(tags={"role": "eval"})
    assert t2.run_id == run_id
    t2.log_metrics(
        flatten(
            {
                "episodes": [
                    {"family": "LiftPot", "success": True, "tp": 1.0, "score": 0.9},
                    {"family": "LiftPot", "success": False, "tp": 0.0, "score": 0.1},
                ]
            }
        ),
        step=10,
    )
    t2.end()
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{db}")
    run = mlflow.get_run(run_id)
    assert run.data.params["train.steps"] == "10"
    assert run.data.metrics["train/loss"] == pytest.approx(0.5)
    assert run.data.metrics["eval/LiftPot/success"] == pytest.approx(0.5)
    assert run.data.metrics["eval/all/score"] == pytest.approx(0.5)
