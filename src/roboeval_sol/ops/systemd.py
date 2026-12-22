"""systemd --user unit rendering, per-run environment files, and control helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .config import Config

TEMPLATE_DIR = Path(__file__).resolve().parents[3] / "ops" / "systemd"
TEMPLATE_FILES = (
    "roboeval-trainer@.service",
    "roboeval-server@.service",
    "roboeval-collector@.service",
    "roboeval-mlflow.service",
    "roboeval-eval@.service",
    "roboeval-hf-sync@.service",
    "roboeval-hf-sync@.timer",
)


@dataclass(frozen=True)
class UnitContext:
    repo_root: Path
    train_py: str
    sim_py: str
    ops_py: str
    runs_dir: Path


def context_for(cfg: Config) -> UnitContext:
    return UnitContext(
        repo_root=cfg.root,
        train_py=str(cfg.train_py),
        sim_py=str(cfg.sim_py),
        ops_py=str(cfg.ops_py),
        runs_dir=cfg.runs_dir,
    )


def render_template(text: str, ctx: UnitContext) -> str:
    return (
        text.replace("@REPO_ROOT@", str(ctx.repo_root))
        .replace("@TRAIN_PY@", ctx.train_py)
        .replace("@SIM_PY@", ctx.sim_py)
        .replace("@OPS_PY@", ctx.ops_py)
        .replace("@RUNS_DIR@", str(ctx.runs_dir))
    )


def render_unit_files(
    ctx: UnitContext,
    template_dir: Path | None = None,
) -> dict[str, str]:
    """Return ``{unit_filename: rendered_content}`` for all bundled templates."""
    tdir = Path(template_dir) if template_dir is not None else TEMPLATE_DIR
    out: dict[str, str] = {}
    for name in TEMPLATE_FILES:
        p = tdir / name
        if not p.exists():
            raise FileNotFoundError(f"missing systemd template: {p}")
        out[name] = render_template(p.read_text(), ctx)
    return out


def unit_dir_default(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    xdg = env.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "systemd" / "user"


def install_units(
    ctx: UnitContext,
    *,
    unit_dir: Path | None = None,
    dry_run: bool = False,
    template_dir: Path | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> list[Path]:
    """Render and write unit files into the user systemd directory (then daemon-reload)."""
    dest = Path(unit_dir) if unit_dir is not None else unit_dir_default()
    rendered = render_unit_files(ctx, template_dir=template_dir)
    written: list[Path] = []
    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    for name, content in rendered.items():
        p = dest / name
        written.append(p)
        if dry_run:
            continue
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(content)
        os.replace(tmp, p)
    if not dry_run:
        runner(["systemctl", "--user", "daemon-reload"], check=False)
    return written


# --------------------------------------------------------------------------- #
# Per-run environment files
# --------------------------------------------------------------------------- #


def _env_line(key: str, value: str) -> str:
    v = str(value)
    if any(c in v for c in " \t\"'\\"):
        v = '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return f"{key}={v}"


def render_run_env(cfg: Config) -> dict[str, str]:
    """Return ``{role: env_file_content}`` for trainer/server/collector."""
    ops_dir = cfg.run_dir / "ops"
    common = [
        _env_line("PYTHONPATH", str(cfg.root / "src")),
        _env_line("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
        _env_line("PYTHONUNBUFFERED", "1"),
        _env_line("RBE_OVERRIDES_FILE", str(ops_dir / "overrides.json")),
    ]
    trainer = [
        *common,
        _env_line("CUDA_VISIBLE_DEVICES", cfg.gpus.train),
    ]
    server = [
        *common,
        _env_line("CUDA_VISIBLE_DEVICES", cfg.gpus.serve),
    ]
    collector = [
        *common,
        _env_line("CUDA_VISIBLE_DEVICES", cfg.gpus.collect),
        _env_line("MUJOCO_GL", "egl"),
    ]
    if cfg.collect.egl_device != "":
        collector.append(_env_line("MUJOCO_EGL_DEVICE_ID", cfg.collect.egl_device))
    return {
        "trainer": "\n".join(trainer) + "\n",
        "server": "\n".join(server) + "\n",
        "collector": "\n".join(collector) + "\n",
    }


def write_run_env(cfg: Config, *, overrides: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Path]:
    """Write ``<run-dir>/ops/{trainer,server,collector}.env`` and runtime overrides."""
    import json

    ops_dir = cfg.run_dir / "ops"
    ops_dir.mkdir(parents=True, exist_ok=True)
    ov_path = ops_dir / "overrides.json"
    tmp = ov_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(overrides or {}, indent=1, sort_keys=True))
    os.replace(tmp, ov_path)
    out: dict[str, Path] = {}
    for role, content in render_run_env(cfg).items():
        p = ops_dir / f"{role}.env"
        tmp = p.with_suffix(".env.tmp")
        tmp.write_text(content)
        os.replace(tmp, p)
        out[role] = p
    return out


# --------------------------------------------------------------------------- #
# Control (systemctl --user wrapper)
# --------------------------------------------------------------------------- #


class SystemdError(RuntimeError):
    pass


class Controller:
    """Small wrapper around ``systemctl --user`` / ``journalctl --user``."""

    def __init__(
        self,
        *,
        dry_run: bool = False,
        runner: Callable[..., Any] = subprocess.run,
    ):
        self.dry_run = dry_run
        self.runner = runner

    def _run(self, cmd: list[str], *, check: bool = False) -> subprocess.CompletedProcess:
        if self.dry_run:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        res = self.runner(cmd, capture_output=True, text=True)
        if check and res.returncode != 0:
            raise SystemdError(
                f"command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr.strip()}"
            )
        return res

    def start(self, unit: str) -> None:
        self._run(["systemctl", "--user", "start", unit], check=True)

    def stop(self, unit: str) -> None:
        self._run(["systemctl", "--user", "stop", unit])

    def restart(self, unit: str) -> None:
        self._run(["systemctl", "--user", "restart", unit], check=True)

    def daemon_reload(self) -> None:
        self._run(["systemctl", "--user", "daemon-reload"], check=True)

    def is_active(self, unit: str) -> bool:
        res = self._run(["systemctl", "--user", "is-active", "--quiet", unit])
        return res.returncode == 0

    def show(self, unit: str, prop: str = "ActiveState,SubState,MainPID,ExecMainStatus") -> str:
        res = self._run(
            ["systemctl", "--user", "show", unit, f"--property={prop}", "--value"]
        )
        return res.stdout.strip()

    def preflight(self) -> None:
        if self.dry_run:
            return
        if shutil.which("systemctl") is None:
            raise SystemdError("systemctl not found; systemd --user is required for service mode")
        res = self._run(["systemctl", "--user", "show-environment"])
        if res.returncode != 0:
            raise SystemdError(
                "systemd --user is not available or not running for this user "
                f"({res.stderr.strip()})"
            )

    def enable_linger_hint(self) -> str:
        user = os.environ.get("USER", "$USER")
        return f"loginctl enable-linger {user}"


def unit_name(role: str, run_name: str) -> str:
    """Map a role to its systemd unit name for a run."""
    if role == "trainer":
        return f"roboeval-trainer@{run_name}.service"
    if role == "server":
        return f"roboeval-server@{run_name}.service"
    if role == "collector":
        return f"roboeval-collector@{run_name}.service"
    if role == "eval":
        return f"roboeval-eval@{run_name}.service"
    if role == "hf-sync":
        return f"roboeval-hf-sync@{run_name}.service"
    if role == "mlflow":
        return "roboeval-mlflow.service"
    raise ValueError(f"unknown role {role!r}")


def units_for_run(run_name: str) -> list[str]:
    return [unit_name(r, run_name) for r in ("collector", "server", "trainer")]


def unit_files_installed(unit_dir: Path | None = None) -> bool:
    d = Path(unit_dir) if unit_dir is not None else unit_dir_default()
    return all((d / name).exists() for name in TEMPLATE_FILES)
