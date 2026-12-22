"""Production CLI for RoboEval runs on a single workstation.

Entry point: ``python -m roboeval_sol.ops <command>`` (``scripts/run.sh`` is a
thin compatibility wrapper). Service commands use ``systemd --user`` template
units; ``--fg`` keeps the old foreground behaviour for debugging.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping

from .config import (
    Config,
    ConfigError,
    config_to_dict,
    default_config,
    dump_toml,
    resolve_config,
    write_resolved_config,
)
from .provenance import write_manifest
from .systemd import (
    Controller,
    SystemdError,
    context_for,
    install_units,
    unit_name,
    write_run_env,
)

ROOT = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #


def _log(msg: str) -> None:
    print(msg, flush=True)


def _apply_cli_overrides(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    ov: dict[str, dict[str, Any]] = {}
    if getattr(args, "rounds", None) is not None:
        ov.setdefault("collect", {})["loop_rounds"] = int(args.rounds)
    if getattr(args, "sleep", None) is not None:
        ov.setdefault("collect", {})["loop_sleep"] = float(args.sleep)
    if getattr(args, "command", None) == "bc":
        ov.setdefault("train", {})["bc_only"] = True
        if getattr(args, "steps", None) is not None:
            ov["train"]["bc_steps"] = int(args.steps)
    elif getattr(args, "steps", None) is not None:
        ov.setdefault("train", {})["steps"] = int(args.steps)
    if getattr(args, "episodes", None) is not None:
        ov.setdefault("generate", {})["episodes"] = int(args.episodes)
    if getattr(args, "no_mlflow", False):
        ov.setdefault("tracking", {})["enabled"] = False
    return ov


def _resolve(args: argparse.Namespace) -> Config:
    ov = _apply_cli_overrides(args)
    env = os.environ

    def _do(environ: Mapping[str, str] | None = None) -> Config:
        return resolve_config(
            root=ROOT,
            run=getattr(args, "run", None),
            task=getattr(args, "task", None),
            config_path=getattr(args, "config", None),
            cli_overrides=ov,
            environ=environ,
        )

    cfg = _do(env)
    # If this run was prepared by the new CLI, reuse its persisted effective
    # config on later invocations (eval/gate/status) even without re-exporting
    # the launcher's environment variables. Explicit RBE_OVERRIDES_FILE wins.
    if not env.get("RBE_OVERRIDES_FILE"):
        persisted = cfg.run_dir / "ops" / "overrides.json"
        if persisted.exists():
            env2 = dict(env)
            env2["RBE_OVERRIDES_FILE"] = str(persisted)
            cfg = _do(env2)
    return cfg


def _base_env(cfg: Config, role: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(cfg.root / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["PYTHONUNBUFFERED"] = "1"
    if role == "trainer":
        env["CUDA_VISIBLE_DEVICES"] = cfg.gpus.train
    elif role == "server":
        env["CUDA_VISIBLE_DEVICES"] = cfg.gpus.serve
    elif role in ("collector", "eval"):
        env["CUDA_VISIBLE_DEVICES"] = cfg.gpus.collect
        env["MUJOCO_GL"] = "egl"
        if cfg.collect.egl_device != "":
            env["MUJOCO_EGL_DEVICE_ID"] = cfg.collect.egl_device
    return env


def _require_exe(path: Path, label: str) -> None:
    if not Path(path).exists():
        raise SystemExit(f"{label} not found: {path} (set paths.{label} in config or env)")


def _server_url(cfg: Config) -> str:
    host = cfg.serve.host
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    return f"http://{host}:{cfg.serve.port}"


def _health(cfg: Config, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        url = _server_url(cfg) + "/health"
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


def _wait_health(cfg: Config, timeout: float = 300.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        h = _health(cfg)
        if h and h.get("ok"):
            return True
        time.sleep(1.0)
    return False


def _latest_checkpoint(cfg: Config) -> str | None:
    p = cfg.run_dir / "policies" / "LATEST"
    if p.exists():
        return p.read_text().strip() or None
    return None


def _wait_latest(cfg: Config, timeout: float = 600.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _latest_checkpoint(cfg) is not None:
            return True
        time.sleep(1.0)
    return False


def _next_round_idx(rollouts_dir: Path) -> int:
    last = 0
    if rollouts_dir.exists():
        for p in rollouts_dir.glob("round_*"):
            if not p.is_dir():
                continue
            suffix = p.name[len("round_") :]
            digits = ""
            for ch in suffix:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            if digits:
                last = max(last, int(digits))
    return last + 1


def _round_dir(cfg: Config, idx: int) -> Path:
    return cfg.rollouts_dir / f"round_{idx:04d}"


def _role_args_path(cfg: Config, role: str) -> Path:
    return cfg.run_dir / "ops" / f"{role}.args"


def write_role_args(cfg: Config, role: str, extra: list[str]) -> Path:
    p = _role_args_path(cfg, role)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".args.tmp")
    tmp.write_text(json.dumps(list(extra)))
    os.replace(tmp, p)
    return p


def read_role_args(cfg: Config, role: str) -> list[str]:
    p = _role_args_path(cfg, role)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return []
    return [str(x) for x in data] if isinstance(data, list) else []


def _collector_start_path(cfg: Config) -> Path:
    return cfg.run_dir / "ops" / "collector.start"


def _ensure_run_layout(cfg: Config) -> None:
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    cfg.rollouts_dir.mkdir(parents=True, exist_ok=True)
    cfg.policies_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    (cfg.run_dir / "ops").mkdir(parents=True, exist_ok=True)


def _prepare_run(
    cfg: Config,
    *,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    reset_role_args: bool = False,
) -> None:
    _ensure_run_layout(cfg)
    write_resolved_config(cfg)
    write_manifest(cfg)
    # Persist the full effective config so later role processes (which only see
    # the systemd EnvironmentFile) resolve the same values even when the
    # launcher was driven by environment variables.
    write_run_env(cfg, overrides=config_to_dict(cfg))
    if reset_role_args:
        for role in ("trainer", "server", "collector"):
            write_role_args(cfg, role, [])
        start_p = _collector_start_path(cfg)
        if start_p.exists():
            start_p.unlink()


def _ensure_units(cfg: Config, *, dry_run: bool = False) -> None:
    ctx = context_for(cfg)
    if dry_run:
        install_units(ctx, dry_run=True)
        return
    install_units(ctx, dry_run=False)


# --------------------------------------------------------------------------- #
# Subprocess helpers
# --------------------------------------------------------------------------- #


def _run_foreground(cmd: list[str], env: Mapping[str, str]) -> int:
    res = subprocess.run(cmd, env=dict(env))
    return int(res.returncode)


def _run_interruptible(
    cmd: list[str],
    env: Mapping[str, str],
    stop_event: threading.Event | None,
) -> int:
    if stop_event is None:
        return _run_foreground(cmd, env)
    proc = subprocess.Popen(cmd, env=dict(env))
    while proc.poll() is None:
        if stop_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return 143
        time.sleep(0.5)
    return int(proc.returncode or 0)


def _build_generate_cmd(cfg: Config, extra: Iterable[str], force: bool = False) -> list[str]:
    cmd = [
        str(cfg.sim_py),
        str(cfg.root / "scripts" / "generate_scripted_data.py"),
        "--out", str(cfg.stores),
        "--policies", *cfg.run.policies,
        "--episodes", str(cfg.generate.episodes),
        "--seed0", str(cfg.generate.seed0),
        "--cameras", *cfg.run.cameras,
        "--resolution", str(cfg.run.resolution),
    ]
    if force:
        cmd.append("--overwrite")
    cmd.extend(extra)
    return cmd


def run_generate(cfg: Config, extra: Iterable[str] = (), force: bool = False) -> int:
    _require_exe(cfg.sim_py, "sim_py")
    cmd = _build_generate_cmd(cfg, extra, force=force)
    _log(f"generating scripted data -> {cfg.stores}")
    return _run_foreground(cmd, _base_env(cfg, "collector"))


def _build_collect_cmd(
    cfg: Config,
    *,
    out: Path,
    seed_base: int,
    episodes_per_family: int,
    rollouts_per_seed: int,
    noise: float,
    overwrite: bool = True,
    extra: Iterable[str] = (),
) -> list[str]:
    cmd = [
        str(cfg.sim_py),
        str(cfg.root / "scripts" / "collect_rollouts.py"),
        "--server", _server_url(cfg),
        "--out", str(out),
        "--families", *cfg.run.families,
        "--variation", cfg.collect.variation,
        "--episodes-per-family", str(episodes_per_family),
        "--rollouts-per-seed", str(rollouts_per_seed),
        "--seed-base", str(seed_base),
        "--noise", str(noise),
        "--cameras", *cfg.run.cameras,
        "--resolution", str(cfg.run.resolution),
        "--chunk-exec", str(cfg.collect.chunk_exec),
        "--jpeg-quality", str(cfg.collect.jpeg_quality),
        "--timeout", str(cfg.collect.timeout),
    ]
    if cfg.collect.max_steps > 0:
        cmd.extend(["--max-steps", str(cfg.collect.max_steps)])
    if overwrite:
        cmd.append("--overwrite")
    cmd.extend(extra)
    return cmd


def run_collect_round(
    cfg: Config,
    idx: int,
    *,
    extra: Iterable[str] = (),
    stop_event: threading.Event | None = None,
) -> int:
    out = _round_dir(cfg, idx)
    if (out / "DONE").exists():
        _log(f"skipping round_{idx:04d} (DONE exists)")
        return 0
    _require_exe(cfg.sim_py, "sim_py")
    seed_base = cfg.collect.seed_base0 + idx * cfg.collect.seed_stride
    cmd = _build_collect_cmd(
        cfg,
        out=out,
        seed_base=seed_base,
        episodes_per_family=cfg.collect.episodes_per_family,
        rollouts_per_seed=cfg.collect.rollouts_per_seed,
        noise=cfg.collect.noise,
        overwrite=out.exists(),
        extra=extra,
    )
    _log(f"collecting round_{idx:04d} -> {out}")
    return _run_interruptible(cmd, _base_env(cfg, "collector"), stop_event)


def run_collector_loop(
    cfg: Config,
    *,
    start: int | None,
    rounds: int,
    sleep_s: float,
    extra: Iterable[str] = (),
    stop_event: threading.Event | None = None,
) -> int:
    idx0 = int(start) if start is not None else _next_round_idx(cfg.rollouts_dir)
    event = stop_event or threading.Event()
    for i in range(idx0, idx0 + rounds):
        if event.is_set():
            break
        try:
            rc = run_collect_round(cfg, i, extra=extra, stop_event=event)
        except SystemExit as e:
            rc = 1
            _log(f"round_{i:04d} failed: {e}")
        if rc == 0:
            _log(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} round_{i:04d} done")
        else:
            _log(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} round_{i:04d} failed rc={rc}")
        if event.is_set():
            break
        deadline = time.time() + float(sleep_s)
        while time.time() < deadline and not event.is_set():
            time.sleep(min(0.5, max(0.0, deadline - time.time())))
    return 0


def build_train_argv(cfg: Config, extra: Iterable[str] = ()) -> list[str]:
    t = cfg.train
    steps = t.resolved_bc_steps if t.bc_only else t.steps
    decay_steps = t.resolved_bc_decay_steps if t.bc_only else t.resolved_decay_steps
    cmd = [
        str(cfg.train_py),
        str(cfg.root / "scripts" / "train.py"),
        "--run", str(cfg.run_dir),
        "--scripted-stores", str(cfg.stores),
        "--rollout-dir", str(cfg.rollouts_dir),
        "--steps", str(steps),
        "--batch-size", str(t.batch_size),
        "--lr", str(t.lr),
        "--weight-decay", str(t.weight_decay),
        "--max-grad-norm", str(t.max_grad_norm),
        "--beta1", str(t.beta1),
        "--beta2", str(t.beta2),
        "--eps", str(t.eps),
        "--warmup-steps", str(t.warmup_steps),
        "--decay-steps", str(decay_steps),
        "--min-lr", str(t.min_lr),
        "--beta", str(t.beta),
        "--max-weight", str(t.max_weight),
        "--scripted-weight", str(t.scripted_weight),
        "--rollout-weight", str(t.rollout_weight),
        "--rollout-window", str(t.rollout_window),
        "--rollout-decay", str(t.rollout_decay),
        "--rollout-decay-steps", str(t.rollout_decay_steps),
        "--device", "cuda:0",
        "--seed", str(t.seed),
        "--num-workers", str(t.num_workers),
        "--save-every", str(t.save_every),
        "--log-every", str(t.log_every),
        "--refresh-every", str(t.refresh_every),
        "--resume",
        "--config-snapshot", str(cfg.run_dir / "config.resolved.toml"),
        "--manifest", str(cfg.run_dir / "manifest.json"),
        "--mlflow-uri", cfg.tracking.backend_uri,
        "--mlflow-artifact-root", cfg.tracking.artifact_root,
        "--mlflow-experiment", cfg.tracking.experiment,
    ]
    if t.bc_only:
        cmd.append("--bc-only")
    if t.resume_from:
        cmd.extend(["--resume-from", str(t.resume_from)])
    if t.awr_weighting:
        cmd.append("--awr-weighting")
    if not t.load_vlm_weights:
        cmd.append("--no-load-vlm-weights")
    if not cfg.tracking.enabled:
        cmd.append("--no-tracking")
    cmd.extend(extra)
    return cmd


def build_serve_argv(cfg: Config, extra: Iterable[str] = ()) -> list[str]:
    cmd = [
        str(cfg.train_py),
        str(cfg.root / "scripts" / "serve_policy.py"),
        "--run", str(cfg.run_dir),
        "--host", cfg.serve.host,
        "--port", str(cfg.serve.port),
        "--device", cfg.serve.device,
    ]
    cmd.extend(extra)
    return cmd


# --------------------------------------------------------------------------- #
# Commands: service lifecycle
# --------------------------------------------------------------------------- #


def cmd_install(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    ctx = context_for(cfg)
    dry_run = bool(getattr(args, "dry_run", False))
    unit_dir = Path(args.unit_dir) if getattr(args, "unit_dir", None) else None
    written = install_units(ctx, unit_dir=unit_dir, dry_run=dry_run)
    if dry_run:
        _log("dry-run: would install systemd user units:")
        for p in written:
            _log(f"  {p}")
        return 0
    _log(f"installed {len(written)} systemd user units")
    for p in written:
        _log(f"  {p}")
    _log(f"tip: enable linger so services survive logout/reboot: {Controller().enable_linger_hint()}")
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    overrides = _apply_cli_overrides(args)
    dry_run = bool(getattr(args, "dry_run", False))
    run_n = cfg.name
    if dry_run:
        ctx = context_for(cfg)
        install_units(ctx, dry_run=True)
        _log(f"dry-run: run={run_n} dir={cfg.run_dir}")
        _log(f"dry-run: would write manifest/config/env under {cfg.run_dir}")
        if args.generate:
            _log("dry-run: would generate scripted data")
        if cfg.tracking.enabled:
            _log(f"dry-run: systemctl --user start {unit_name('mlflow', run_n)}")
        _log(f"dry-run: systemctl --user start {unit_name('trainer', run_n)}")
        _log(f"dry-run: wait for {cfg.policies_dir}/LATEST")
        _log(f"dry-run: systemctl --user start {unit_name('server', run_n)}")
        _log(f"dry-run: wait for {_server_url(cfg)}/health")
        _log(f"dry-run: systemctl --user start {unit_name('collector', run_n)}")
        return 0
    gate_path = cfg.run_dir / "bc_gate.json"
    if cfg.gate.require:
        if not gate_path.exists():
            _log(f"BC gate missing at {gate_path}; run `scripts/run.sh gate --run {run_n}` first "
                 "(or set REQUIRE_BC_GATE=0)")
            return 1
        try:
            gate = json.loads(gate_path.read_text())
            gate_ok = bool(gate.get("passed"))
        except Exception:  # noqa: BLE001
            gate_ok = False
        if not gate_ok:
            _log(f"BC gate not passed ({gate_path}); refusing to start RL "
                 "(set REQUIRE_BC_GATE=0 to bypass)")
            return 1
    _prepare_run(cfg, overrides=overrides, reset_role_args=True)
    _ensure_units(cfg, dry_run=False)
    ctl = Controller(dry_run=False)
    ctl.preflight()
    stores_dir = cfg.stores
    have_stores = (stores_dir / "meta.json").exists() or any(stores_dir.glob("*/meta.json"))
    if args.generate or not have_stores:
        rc = run_generate(cfg)
        if rc != 0:
            _log(f"generate failed rc={rc}")
            return rc
    _start_mlflow_if_enabled(cfg, ctl)
    try:
        ctl.start(unit_name("trainer", run_n))
    except SystemdError as e:
        _log(f"failed to start trainer: {e}")
        return 1
    _log(f"trainer started; waiting for {cfg.policies_dir}/LATEST ...")
    if not _wait_latest(cfg, timeout=float(args.timeout)):
        _log(f"trainer did not produce {cfg.policies_dir}/LATEST in {args.timeout}s")
        if not ctl.is_active(unit_name("trainer", run_n)):
            _log("trainer unit is not active; inspect: systemctl --user status "
                 f"{unit_name('trainer', run_n)}")
        return 1
    try:
        ctl.start(unit_name("server", run_n))
    except SystemdError as e:
        _log(f"failed to start server: {e}")
        return 1
    if not _wait_health(cfg, timeout=float(args.timeout)):
        _log(f"server did not become healthy at {_server_url(cfg)}/health")
        if not ctl.is_active(unit_name("server", run_n)):
            _log("server unit is not active; inspect: systemctl --user status "
                 f"{unit_name('server', run_n)}")
        return 1
    try:
        ctl.start(unit_name("collector", run_n))
    except SystemdError as e:
        _log(f"failed to start collector: {e}")
        return 1
    _log(
        "pipeline up.\n"
        f"  status:   scripts/run.sh status --run {run_n}\n"
        f"  logs:     scripts/run.sh logs --run {run_n}\n"
        f"  eval:     scripts/run.sh eval --run {run_n}\n"
        f"  down:     scripts/run.sh down --run {run_n}"
    )
    return 0


def _start_mlflow_if_enabled(cfg: Config, ctl: Controller) -> None:
    if not cfg.tracking.enabled or ctl.dry_run:
        return
    uri = cfg.tracking.backend_uri
    if uri.startswith("sqlite:///"):
        Path(uri[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    if cfg.tracking.artifact_root:
        Path(cfg.tracking.artifact_root).mkdir(parents=True, exist_ok=True)
    try:
        ctl.start(unit_name("mlflow", cfg.name))
    except SystemdError as e:
        _log(f"warning: could not start mlflow service: {e}")


def cmd_bc(args: argparse.Namespace) -> int:
    """Start the scripted BC(-only) trainer, then the policy server."""
    cfg = _resolve(args)
    if not cfg.train.bc_only:
        # resolve_config normally carries this through _apply_cli_overrides;
        # keep direct callers and tests honest.
        from .config import apply_overrides
        cfg = apply_overrides(cfg, {"train": {"bc_only": True}})
    extra = list(getattr(args, "extra", []) or [])
    if args.fg:
        _require_exe(cfg.train_py, "train_py")
        _prepare_run(cfg)
        return _run_foreground(build_train_argv(cfg, extra), _base_env(cfg, "trainer"))
    dry_run = bool(getattr(args, "dry_run", False))
    run_n = cfg.name
    if dry_run:
        install_units(context_for(cfg), dry_run=True)
        _log(f"dry-run: run={run_n} dir={cfg.run_dir}")
        _log(f"dry-run: bc_only=True steps={cfg.train.resolved_bc_steps} "
             f"decay_steps={cfg.train.resolved_bc_decay_steps} "
             f"resume_from={cfg.train.resume_from or '(none)'}")
        _log(f"dry-run: would write manifest/config/env under {cfg.run_dir}")
        if cfg.tracking.enabled:
            _log(f"dry-run: systemctl --user start {unit_name('mlflow', run_n)}")
        _log(f"dry-run: systemctl --user start {unit_name('trainer', run_n)}")
        _log(f"dry-run: wait for {cfg.policies_dir}/LATEST")
        _log(f"dry-run: systemctl --user start {unit_name('server', run_n)}")
        _log(f"dry-run: wait for {_server_url(cfg)}/health")
        return 0
    _prepare_run(cfg, reset_role_args=True)
    write_role_args(cfg, "trainer", extra)
    _ensure_units(cfg, dry_run=False)
    ctl = Controller()
    ctl.preflight()
    _start_mlflow_if_enabled(cfg, ctl)
    try:
        ctl.start(unit_name("trainer", run_n))
    except SystemdError as e:
        _log(f"failed to start trainer: {e}")
        return 1
    _log(f"BC trainer started; waiting for {cfg.policies_dir}/LATEST ...")
    if not _wait_latest(cfg, timeout=float(getattr(args, "timeout", 600.0))):
        _log(f"trainer did not produce {cfg.policies_dir}/LATEST in {args.timeout}s")
        if not ctl.is_active(unit_name("trainer", run_n)):
            _log(f"trainer unit is not active; inspect: systemctl --user status "
                 f"{unit_name('trainer', run_n)}")
        return 1
    try:
        ctl.start(unit_name("server", run_n))
    except SystemdError as e:
        _log(f"failed to start server: {e}")
        return 1
    if not _wait_health(cfg, timeout=float(getattr(args, "timeout", 600.0))):
        _log(f"server did not become healthy at {_server_url(cfg)}/health")
        return 1
    _log(
        "BC phase up.\n"
        f"  status:   scripts/run.sh status --run {run_n}\n"
        f"  logs:     scripts/run.sh logs --run {run_n}\n"
        f"  gate:     scripts/run.sh gate --run {run_n}\n"
        f"  down:     scripts/run.sh down --run {run_n}"
    )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    overrides = _apply_cli_overrides(args)
    extra = list(getattr(args, "extra", []) or [])
    if args.fg:
        _require_exe(cfg.train_py, "train_py")
        _prepare_run(cfg, overrides=overrides)
        return _run_foreground(build_train_argv(cfg, extra), _base_env(cfg, "trainer"))
    dry_run = bool(getattr(args, "dry_run", False))
    if dry_run:
        _log("dry-run: systemctl --user start " + unit_name("trainer", cfg.name))
        return 0
    _prepare_run(cfg, overrides=overrides, reset_role_args=False)
    write_role_args(cfg, "trainer", extra)
    _ensure_units(cfg, dry_run=False)
    ctl = Controller()
    if not dry_run:
        ctl.preflight()
    try:
        ctl.start(unit_name("trainer", cfg.name))
    except SystemdError as e:
        _log(f"failed to start trainer: {e}")
        return 1
    _log(f"started trainer service {unit_name('trainer', cfg.name)}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    overrides = _apply_cli_overrides(args)
    extra = list(getattr(args, "extra", []) or [])
    if args.fg:
        _require_exe(cfg.train_py, "train_py")
        _prepare_run(cfg, overrides=overrides)
        return _run_foreground(build_serve_argv(cfg, extra), _base_env(cfg, "server"))
    dry_run = bool(getattr(args, "dry_run", False))
    if dry_run:
        _log("dry-run: systemctl --user start " + unit_name("server", cfg.name))
        return 0
    _prepare_run(cfg, overrides=overrides)
    write_role_args(cfg, "server", extra)
    _ensure_units(cfg, dry_run=False)
    ctl = Controller()
    if not dry_run:
        ctl.preflight()
    try:
        ctl.start(unit_name("server", cfg.name))
    except SystemdError as e:
        _log(f"failed to start server: {e}")
        return 1
    if not dry_run and not _wait_health(cfg, timeout=float(args.timeout)):
        _log(f"server did not become healthy at {_server_url(cfg)}/health")
        return 1
    _log(f"started server service {unit_name('server', cfg.name)}")
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    _ensure_run_layout(cfg)
    extra = list(getattr(args, "extra", []) or [])
    raw = getattr(args, "round", None)
    if raw is None:
        idx = _next_round_idx(cfg.rollouts_dir)
    else:
        s = str(raw)
        if s.isdigit():
            idx = int(s)
        elif s.startswith("round_") and s[len("round_") :].isdigit():
            idx = int(s[len("round_") :])
        else:
            extra = [s, *extra]
            idx = _next_round_idx(cfg.rollouts_dir)
    return run_collect_round(cfg, idx, extra=extra)


def cmd_loop(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    overrides = _apply_cli_overrides(args)
    extra = list(getattr(args, "extra", []) or [])
    start = int(args.start) if getattr(args, "start", None) is not None else None
    rounds = int(args.rounds) if getattr(args, "rounds", None) is not None else cfg.collect.loop_rounds
    sleep_s = float(args.sleep) if getattr(args, "sleep", None) is not None else cfg.collect.loop_sleep
    if args.fg:
        stop = _install_stop_event()
        return run_collector_loop(cfg, start=start, rounds=rounds, sleep_s=sleep_s,
                                  extra=extra, stop_event=stop)
    dry_run = bool(getattr(args, "dry_run", False))
    if dry_run:
        _log("dry-run: systemctl --user start " + unit_name("collector", cfg.name))
        return 0
    _prepare_run(cfg, overrides=overrides)
    write_role_args(cfg, "collector", extra)
    sp = _collector_start_path(cfg)
    if start is not None:
        sp.write_text(str(start) + "\n")
    elif sp.exists():
        sp.unlink()
    _ensure_units(cfg, dry_run=dry_run)
    ctl = Controller(dry_run=dry_run)
    if not dry_run:
        ctl.preflight()
    try:
        ctl.start(unit_name("collector", cfg.name))
    except SystemdError as e:
        _log(f"failed to start collector: {e}")
        return 1
    _log(f"started collector service {unit_name('collector', cfg.name)}")
    return 0


def _install_stop_event() -> threading.Event:
    event = threading.Event()

    def _handler(signum, _frame):
        _log(f"received signal {signum}; stopping")
        event.set()

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    return event


def cmd_down(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    dry_run = bool(getattr(args, "dry_run", False))
    ctl = Controller(dry_run=dry_run)
    if not dry_run:
        try:
            ctl.preflight()
        except SystemdError as e:
            _log(f"warning: {e}")
    roles = ["collector", "server", "trainer"]
    if getattr(args, "all", False):
        roles.append("mlflow")
    for role in roles:
        unit = unit_name(role, cfg.name)
        if ctl.dry_run:
            _log(f"dry-run: systemctl --user stop {unit}")
        else:
            ctl.stop(unit)
            _log(f"stopped {unit}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    _log(f"RUN={cfg.name}")
    _log(f"run_dir={cfg.run_dir}")
    ctl = Controller()
    systemd_ok = True
    try:
        ctl.preflight()
    except SystemdError as e:
        systemd_ok = False
        _log(f"systemd: unavailable ({e})")
    for role in ("trainer", "server", "collector", "mlflow"):
        unit = unit_name(role, cfg.name)
        if systemd_ok:
            active = "active" if ctl.is_active(unit) else "stopped"
            detail = ctl.show(unit, "MainPID") if active == "active" else ""
            _log(f"{role}: {active}" + (f" pid {detail}" if detail else ""))
        else:
            _log(f"{role}: unknown (systemd unavailable)")
    latest = _latest_checkpoint(cfg)
    _log(f"latest checkpoint: {latest or 'none'}")
    health = _health(cfg)
    if health:
        _log(f"server health: {json.dumps(health)}")
    else:
        _log(f"server health: unreachable at {_server_url(cfg)}/health")
    n_done = len(list(cfg.rollouts_dir.glob("*/DONE"))) if cfg.rollouts_dir.exists() else 0
    n_dirs = len([p for p in cfg.rollouts_dir.glob("round_*") if p.is_dir()]) if cfg.rollouts_dir.exists() else 0
    _log(f"rollouts: {n_done} complete / {n_dirs} rounds")
    metrics = cfg.run_dir / "train_metrics.jsonl"
    if metrics.exists():
        lines = metrics.read_text().strip().splitlines()
        if lines:
            _log(f"last metric: {lines[-1]}")
            try:
                last = json.loads(lines[-1])
                step = last.get("step")
                new_steps = last.get("new_steps")
                rate = last.get("steps_per_s")
                bits = [f"step={step}"]
                if new_steps is not None:
                    bits.append(f"new_steps={new_steps}")
                if rate is not None:
                    bits.append(f"steps_per_s={rate}")
                if last.get("policy_action_loss") is not None:
                    bits.append(f"action_loss={last['policy_action_loss']}")
                _log("progress: " + " ".join(bits))
            except Exception:  # noqa: BLE001
                pass
    gate_path = cfg.run_dir / "bc_gate.json"
    if gate_path.exists():
        _log(f"bc gate: {gate_path.read_text().strip()[:240]}")
    _log(f"disk: run={_human_bytes(_dir_size(cfg.run_dir))} rollouts={_human_bytes(_dir_size(cfg.rollouts_dir))}")
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    roles = list(getattr(args, "roles", []) or [])
    if not roles:
        roles = ["trainer", "server", "collector"]
    units = [unit_name(r, cfg.name) if r != "mlflow" else unit_name("mlflow", cfg.name) for r in roles]
    if shutil.which("journalctl") is None:
        _log("journalctl not found; cannot show service logs")
        return 1
    cmd = ["journalctl", "--user"]
    if not getattr(args, "no_follow", False):
        cmd.append("-f")
    cmd.extend(["-n", str(getattr(args, "lines", 50)), "--no-pager"])
    for u in units:
        cmd.extend(["-u", u])
    return int(subprocess.call(cmd))


def _launch_server_if_needed(cfg: Config) -> bool:
    if _health(cfg) is not None:
        return True
    if not is_systemd_available():
        _log(f"server not healthy at {_server_url(cfg)}/health")
        return False
    try:
        ctl = Controller()
        ctl.start(unit_name("server", cfg.name))
    except SystemdError as e:
        _log(f"error: could not start server: {e}")
        return False
    return _wait_health(cfg, timeout=300.0)


def is_systemd_available() -> bool:
    try:
        Controller().preflight()
        return True
    except SystemdError:
        return False


def _eval_summary_stats(summary: Mapping[str, Any]) -> dict[str, Any]:
    from collections import defaultdict

    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in summary.get("episodes", []):
        by[str(e.get("family", "unknown"))].append(e)
    families: dict[str, dict[str, Any]] = {}
    for fam in sorted(by):
        eps = by[fam]
        n = len(eps)
        families[fam] = {
            "n": n,
            "success": sum(bool(e["success"]) for e in eps) / n,
            "tp": sum(float(e.get("tp", 0.0) or 0.0) for e in eps) / n,
            "score": sum(float(e.get("score", 0.0) or 0.0) for e in eps) / n,
        }
    return families


def compute_gate(
    summary: Mapping[str, Any],
    *,
    success_thr: float,
    tp_thr: float,
) -> dict[str, Any]:
    families = _eval_summary_stats(summary)
    if families:
        success = sum(v["success"] for v in families.values()) / len(families)
        tp = sum(v["tp"] for v in families.values()) / len(families)
        score = sum(v["score"] for v in families.values()) / len(families)
    else:
        success = tp = score = 0.0
    closed_ok = all(
        v["success"] >= success_thr and v["tp"] >= tp_thr for v in families.values()
    ) if families else False
    passed = bool(closed_ok and success >= success_thr and tp >= tp_thr)
    return {
        "passed": passed,
        "success": round(success, 4),
        "tp": round(tp, 4),
        "score": round(score, 4),
        "thresholds": {"success": success_thr, "tp": tp_thr},
        "families": families,
    }


def _run_eval(cfg: Config, tag: str, extra: list[str]) -> tuple[int, Path | None]:
    _ensure_run_layout(cfg)
    out = cfg.run_dir / "eval" / tag
    _require_exe(cfg.sim_py, "sim_py")
    cmd = _build_collect_cmd(
        cfg,
        out=out,
        seed_base=cfg.eval.seed_base,
        episodes_per_family=cfg.eval.episodes,
        rollouts_per_seed=1,
        noise=0.0,
        overwrite=True,
        extra=extra,
    )
    rc = _run_foreground(cmd, _base_env(cfg, "eval"))
    summary_path = out / "summary.json"
    if not summary_path.exists():
        return rc or 1, None
    summary = json.loads(summary_path.read_text())
    families = _eval_summary_stats(summary)
    _log("eval summary:")
    for fam, v in families.items():
        _log(f"  {fam:26s} n={v['n']:3d} success={v['success']:.3f} "
             f"tp={v['tp']:.3f} score={v['score']:.3f}")
    # log to MLflow (ops/trainer venv with mlflow; degrades gracefully otherwise)
    if cfg.tracking.enabled:
        from .tracking import Tracker, flatten_eval_summary

        step = _step_from_tag(tag, cfg)
        tracker = Tracker(
            cfg.run_dir,
            enabled=True,
            backend_uri=cfg.tracking.backend_uri,
            artifact_root=cfg.tracking.artifact_root,
            experiment=cfg.tracking.experiment,
        )
        tracker.start(tags={"role": "eval", "tag": tag})
        tracker.log_params({"eval/tag": tag, "eval/checkpoint": summary.get("checkpoint", "")})
        tracker.log_metrics(flatten_eval_summary(summary), step=step)
        tracker.log_artifact(summary_path)
        tracker.end()
    return rc, summary_path


def cmd_eval(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    tag = getattr(args, "tag", None) or _latest_checkpoint(cfg) or "step_latest"
    extra = list(getattr(args, "extra", []) or [])
    rc, _summary_path = _run_eval(cfg, tag, extra)
    return rc


def cmd_gate(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    tag = getattr(args, "tag", None) or _latest_checkpoint(cfg) or "step_latest"
    latest = _latest_checkpoint(cfg) or ""
    dry_run = bool(getattr(args, "dry_run", False))
    if dry_run:
        _log(f"dry-run: eval tag={tag} latest={latest or '(none)'} "
             f"thresholds success={cfg.gate.success:.2f} tp={cfg.gate.tp:.2f}")
        _log(f"dry-run: would write {cfg.run_dir / 'bc_gate.json'}")
        return 0
    if not _launch_server_if_needed(cfg):
        _log(f"gate: eval server unavailable at {_server_url(cfg)}/health")
        return 1
    extra = list(getattr(args, "extra", []) or [])
    rc, summary_path = _run_eval(cfg, tag, extra)
    if rc != 0 or summary_path is None:
        _log(f"gate: eval failed (rc={rc}); see {cfg.run_dir / 'eval' / tag}")
        return 1
    summary = json.loads(summary_path.read_text())
    gate = compute_gate(summary, success_thr=cfg.gate.success, tp_thr=cfg.gate.tp)
    gate.update({
        "tag": tag,
        "checkpoint": latest or tag,
        "time": time.time(),
    })
    gate_path = cfg.run_dir / "bc_gate.json"
    gate_path.write_text(json.dumps(gate, indent=1))
    _log(
        f"BC gate {'PASS' if gate['passed'] else 'FAIL'}: checkpoint={gate['checkpoint']} "
        f"success={gate['success']:.3f} (need {cfg.gate.success:.2f}), "
        f"tp={gate['tp']:.3f} (need {cfg.gate.tp:.2f}), score={gate['score']:.3f}"
    )
    if cfg.tracking.enabled:
        from .tracking import Tracker

        tracker = Tracker(
            cfg.run_dir,
            enabled=True,
            backend_uri=cfg.tracking.backend_uri,
            artifact_root=cfg.tracking.artifact_root,
            experiment=cfg.tracking.experiment,
        )
        tracker.start(tags={"role": "gate", "tag": tag})
        tracker.log_metrics(
            {
                "gate/passed": float(gate["passed"]),
                "gate/success": float(gate["success"]),
                "gate/tp": float(gate["tp"]),
                "gate/score": float(gate["score"]),
            },
            step=_step_from_tag(tag, cfg),
        )
        tracker.log_artifact(gate_path)
        tracker.end()
    return 0 if gate["passed"] else 1


def _step_from_tag(tag: str, cfg: Config) -> int | None:
    if tag.startswith("step_"):
        rest = tag[len("step_") :]
        if rest.isdigit():
            return int(rest)
    latest = _latest_checkpoint(cfg)
    if latest and latest.startswith("step_"):
        rest = latest[len("step_") :]
        if rest.isdigit():
            return int(rest)
    return None


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    extra = list(getattr(args, "extra", []) or [])
    force = bool(getattr(args, "force", False))
    if force:
        extra = [a for a in extra if a not in ("--force", "--overwrite")]
    return run_generate(cfg, extra=extra, force=force)


def cmd_hf(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    _require_exe(cfg.train_py, "train_py")
    extra = list(getattr(args, "extra", []) or [])
    cmd = [
        str(cfg.train_py),
        str(cfg.root / "scripts" / "hf_sync.py"),
        "--run", str(cfg.run_dir),
        "--bucket", cfg.hf.bucket,
    ]
    cmd.extend(extra)
    return _run_foreground(cmd, _base_env(cfg))


def cmd_hf_backup(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    _require_exe(cfg.train_py, "train_py")
    base = [
        str(cfg.train_py),
        str(cfg.root / "scripts" / "hf_sync.py"),
        "--run", str(cfg.run_dir),
        "--bucket", cfg.hf.bucket,
    ]
    env = _base_env(cfg)
    rc1 = _run_foreground([*base, "push-policy"], env)
    rc2 = _run_foreground([*base, "push-rollouts"], env)
    return rc1 or rc2


def cmd_hf_daemon(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    _require_exe(cfg.train_py, "train_py")
    role = args.role
    interval = float(args.interval or os.environ.get("SYNC_INTERVAL", "30"))
    cmd = [
        str(cfg.train_py),
        str(cfg.root / "scripts" / "hf_sync.py"),
        "--run", str(cfg.run_dir),
        "--bucket", cfg.hf.bucket,
        "daemon",
        "--role", role,
        "--interval", str(interval),
    ]
    return _run_foreground(cmd, _base_env(cfg))


def cmd_gc(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    dry_run = bool(getattr(args, "dry_run", False))
    removed: list[Path] = []
    # temp dirs from interrupted saves/merges
    for sub in (cfg.policies_dir, cfg.rollouts_dir, cfg.run_dir):
        if not sub.exists():
            continue
        for p in list(sub.iterdir()):
            if p.name.endswith((".tmp", ".shards", ".merging")):
                removed.append(p)
    keep_ckpt = getattr(args, "keep_checkpoints", None)
    latest = _latest_checkpoint(cfg)
    if keep_ckpt is not None and cfg.policies_dir.exists():
        ckpts = sorted(
            [p for p in cfg.policies_dir.glob("step_*") if p.is_dir() and not p.name.endswith(".tmp")],
            key=lambda p: (int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1),
        )
        drop = ckpts[: max(0, len(ckpts) - int(keep_ckpt))]
        for p in drop:
            if p.name == latest:
                continue
            removed.append(p)
    keep_rounds = getattr(args, "keep_rollouts", None)
    if keep_rounds is not None and cfg.rollouts_dir.exists():
        rounds = sorted([p for p in cfg.rollouts_dir.glob("round_*") if p.is_dir()])
        drop = rounds[: max(0, len(rounds) - int(keep_rounds))]
        removed.extend(drop)
    for p in removed:
        if dry_run:
            _log(f"dry-run: would remove {p}")
        else:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
            _log(f"removed {p}")
    if not removed:
        _log("nothing to clean")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    name = args.run or "run1"
    cfg = default_config(ROOT)
    path = ROOT / "configs" / "runs" / f"{name}.toml"
    if path.exists() and not args.force:
        _log(f"{path} exists (use --force to overwrite)")
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    data = config_to_dict(cfg)
    # keep the generated run config minimal and editable; drop machine-local paths
    data["paths"]["train_py"] = ""
    data["paths"]["sim_py"] = ""
    data["paths"]["ops_py"] = ""
    data["paths"]["runs_dir"] = ""
    data["tracking"]["backend_uri"] = ""
    data["tracking"]["artifact_root"] = ""
    path.write_text(dump_toml(data))
    _log(f"wrote {path}")
    return 0


def cmd_role(args: argparse.Namespace) -> int:
    cfg = _resolve(args)
    _ensure_run_layout(cfg)
    role = args.role_name
    dry_run = bool(getattr(args, "dry_run", False))
    extra = read_role_args(cfg, role)
    if role == "trainer":
        argv = build_train_argv(cfg, extra)
        env = _base_env(cfg, "trainer")
        if dry_run:
            _log("dry-run: " + " ".join(argv))
            return 0
        _require_exe(cfg.train_py, "train_py")
        os.execvpe(argv[0], argv, env)
    if role == "server":
        argv = build_serve_argv(cfg, extra)
        env = _base_env(cfg, "server")
        if dry_run:
            _log("dry-run: " + " ".join(argv))
            return 0
        _require_exe(cfg.train_py, "train_py")
        os.execvpe(argv[0], argv, env)
    if role == "collector":
        stop = _install_stop_event()
        start_p = _collector_start_path(cfg)
        start = int(start_p.read_text().strip()) if start_p.exists() else None
        if dry_run:
            _log(f"dry-run: collector loop start={start} rounds={cfg.collect.loop_rounds} "
                 f"sleep={cfg.collect.loop_sleep} extra={extra}")
            return 0
        _require_exe(cfg.sim_py, "sim_py")
        return run_collector_loop(
            cfg,
            start=start,
            rounds=int(cfg.collect.loop_rounds),
            sleep_s=float(cfg.collect.loop_sleep),
            extra=extra,
            stop_event=stop,
        )
    raise SystemExit(f"unknown role {role}")


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


def _human_bytes(n: int) -> str:
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024 or unit == "TB":
            return f"{x:.1f}{unit}" if unit != "B" else f"{int(x)}B"
        x /= 1024
    return f"{n}B"


# --------------------------------------------------------------------------- #
# Argument parser
# --------------------------------------------------------------------------- #


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run", default=None, help="run name or path (default runs/run1)")
    p.add_argument("--task", default=None, help="single task family (isolated defaults)")
    p.add_argument("--config", default=None, help="path to run TOML config")
    p.add_argument("--dry-run", action="store_true", help="print planned actions only")


def _add_fg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fg", action="store_true", help="run in foreground instead of systemd")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.sh",
        description="RoboEval production CLI (systemd --user services + MLflow tracking).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("install", help="install systemd --user unit templates")
    _add_common(sp)
    sp.add_argument("--unit-dir", default=None)
    sp.set_defaults(func=cmd_install)

    sp = sub.add_parser("init", help="write a starter configs/runs/<name>.toml")
    _add_common(sp)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_init)

    sp = sub.add_parser("up", help="generate if needed, start trainer/server/collector services")
    _add_common(sp)
    sp.add_argument("--generate", action="store_true")
    sp.add_argument("--rounds", type=int, default=None)
    sp.add_argument("--no-mlflow", action="store_true")
    sp.add_argument("--timeout", type=float, default=600.0)
    sp.set_defaults(func=cmd_up)

    sp = sub.add_parser("train", help="start the trainer (systemd, or --fg)")
    _add_common(sp)
    _add_fg(sp)
    sp.add_argument("--steps", type=int, default=None, help="absolute target optimizer step")
    sp.add_argument("--no-mlflow", action="store_true")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("bc", help="start scripted BC(-only) trainer + policy server")
    _add_common(sp)
    _add_fg(sp)
    sp.add_argument("--steps", type=int, default=None, help="absolute target optimizer step (BC_STEPS)")
    sp.add_argument("--no-mlflow", action="store_true")
    sp.add_argument("--timeout", type=float, default=600.0)
    sp.set_defaults(func=cmd_bc)

    sp = sub.add_parser("serve", help="start the policy server (systemd, or --fg)")
    _add_common(sp)
    _add_fg(sp)
    sp.add_argument("--timeout", type=float, default=300.0)
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("collect", help="collect one rollout round")
    _add_common(sp)
    sp.add_argument("round", nargs="?", default=None)
    sp.add_argument("extra", nargs=argparse.REMAINDER)
    sp.set_defaults(func=cmd_collect)

    sp = sub.add_parser("loop", help="continuously collect rollout rounds (systemd, or --fg)")
    _add_common(sp)
    _add_fg(sp)
    sp.add_argument("--rounds", type=int, default=None)
    sp.add_argument("--start", type=int, default=None)
    sp.add_argument("--sleep", type=float, default=None)
    sp.add_argument("extra", nargs=argparse.REMAINDER)
    sp.set_defaults(func=cmd_loop)

    sp = sub.add_parser("role", help="internal: run a service role in the foreground")
    _add_common(sp)
    sp.add_argument("role_name", choices=["trainer", "server", "collector"])
    sp.set_defaults(func=cmd_role)

    sp = sub.add_parser("status", help="show service, health, rollout and disk status")
    _add_common(sp)
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("logs", help="follow service logs via journalctl")
    _add_common(sp)
    sp.add_argument("roles", nargs="*", default=[])
    sp.add_argument("--no-follow", action="store_true")
    sp.add_argument("--lines", type=int, default=50)
    sp.set_defaults(func=cmd_logs)

    sp = sub.add_parser("down", help="stop run services")
    _add_common(sp)
    sp.add_argument("--all", action="store_true", help="also stop the MLflow server")
    sp.set_defaults(func=cmd_down)

    sp = sub.add_parser("eval", help="held-out evaluation against the running server")
    _add_common(sp)
    sp.add_argument("tag", nargs="?", default=None)
    sp.add_argument("extra", nargs=argparse.REMAINDER)
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("gate", help="held-out eval on LATEST and check BC gate thresholds")
    _add_common(sp)
    sp.add_argument("tag", nargs="?", default=None)
    sp.add_argument("extra", nargs=argparse.REMAINDER)
    sp.set_defaults(func=cmd_gate)

    sp = sub.add_parser("generate", help="generate scripted demonstration stores")
    _add_common(sp)
    sp.add_argument("--force", action="store_true", help="overwrite existing stores")
    sp.add_argument("--episodes", type=int, default=None)
    sp.add_argument("extra", nargs=argparse.REMAINDER)
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("gc", help="clean temporary dirs and old checkpoints/rollouts")
    _add_common(sp)
    sp.add_argument("--keep-checkpoints", type=int, default=None)
    sp.add_argument("--keep-rollouts", type=int, default=None)
    sp.set_defaults(func=cmd_gc)

    sp = sub.add_parser("hf", help="run scripts/hf_sync.py for this run")
    _add_common(sp)
    sp.add_argument("extra", nargs=argparse.REMAINDER)
    sp.set_defaults(func=cmd_hf)

    sp = sub.add_parser("hf-backup", help="one-shot optional bucket backup (push policy + rollouts)")
    _add_common(sp)
    sp.set_defaults(func=cmd_hf_backup)

    sp = sub.add_parser("hf-daemon", help="optional legacy hf_sync daemon in foreground")
    _add_common(sp)
    sp.add_argument("--role", choices=["trainer", "collector"], required=True)
    sp.add_argument("--interval", type=float, default=None)
    sp.set_defaults(func=cmd_hf_daemon)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rc = args.func(args)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    except SystemdError as e:
        print(f"systemd error: {e}", file=sys.stderr)
        return 1
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
