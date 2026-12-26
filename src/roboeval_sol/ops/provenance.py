"""Run provenance: git state, environment and package versions.

Writes ``<run>/manifest.json`` once at run start; the trainer logs it to MLflow
as an artifact so every tracked run records exactly what code and data recipe
produced it.
"""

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

TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "torch",
    "lerobot",
    "mlflow",
    "mlflow-skinny",
    "mujoco",
    "smolvla",
    "transformers",
    "ray",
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


def build_manifest(
    root: str | Path,
    run_dir: str | Path,
    *,
    run_name: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(root).resolve()
    run_dir = Path(run_dir)
    data: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_name": run_name or run_dir.name,
        "run_dir": str(run_dir),
        "root": str(root),
        "git": git_info(root),
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "platform": platform.platform(),
            "hostname": platform.node(),
        },
        "packages": package_versions(),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
        "env": {
            k: os.environ.get(k)
            for k in (
                "CUDA_VISIBLE_DEVICES",
                "MUJOCO_GL",
                "MUJOCO_EGL_DEVICE_ID",
                "MLFLOW_TRACKING_URI",
                "RBE_MLFLOW_EXPERIMENT",
            )
        },
    }
    if extra:
        data.update(extra)
    return data


def write_manifest(
    root: str | Path,
    run_dir: str | Path,
    *,
    run_name: str | None = None,
    extra: dict[str, Any] | None = None,
    force: bool = False,
) -> Path:
    """Write ``<run>/manifest.json`` atomically; keep existing unless ``force``."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "manifest.json"
    if path.exists() and not force:
        return path
    data = build_manifest(root, run_dir, run_name=run_name, extra=extra)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)
    return path


def load_manifest(run_dir: str | Path) -> dict[str, Any] | None:
    p = Path(run_dir) / "manifest.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None
