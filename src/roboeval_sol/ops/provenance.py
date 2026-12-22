"""Run provenance: git state, resolved config, environment, package versions."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config, config_to_dict

TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "torch",
    "lerobot",
    "mlflow",
    "mujoco",
    "smolvla",
    "transformers",
)


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:  # noqa: BLE001
        return None
    return out.stdout.strip()


def git_info(root: Path) -> dict[str, Any]:
    sha = _git(root, "rev-parse", "HEAD")
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git(root, "status", "--porcelain")
    return {
        "sha": sha,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
        "dirty_files": (status.splitlines() if status else []),
    }


def package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def build_manifest(cfg: Config) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_name": cfg.name,
        "run_dir": str(cfg.run_dir),
        "root": str(cfg.root),
        "git": git_info(cfg.root),
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "platform": platform.platform(),
            "hostname": platform.node(),
        },
        "venvs": {
            "train_py": str(cfg.train_py),
            "sim_py": str(cfg.sim_py),
            "ops_py": str(cfg.ops_py),
        },
        "packages": package_versions(),
        "config": config_to_dict(cfg),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
    }


def write_manifest(cfg: Config, *, force: bool = True) -> Path:
    """Write ``<run-dir>/manifest.json`` atomically.

    When ``force`` is False an existing manifest is kept (useful for roles that
    start after the launcher already wrote it).
    """
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.run_dir / "manifest.json"
    if path.exists() and not force:
        return path
    data = build_manifest(cfg)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)
    return path


def load_manifest(run_dir: Path) -> dict[str, Any] | None:
    p = Path(run_dir) / "manifest.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None
