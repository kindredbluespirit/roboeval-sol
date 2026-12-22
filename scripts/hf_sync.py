#!/usr/bin/env python3
"""Optional Hugging Face Storage Bucket sync + repo publishing helpers.

Ilia's live trainer <-> collector bus is ONE Hugging Face Storage Bucket:
``hf://buckets/<user>/<bucket>/`` with ``policies/``, ``rollouts/``,
``scripted/`` and ``checkpoints/`` prefixes. We use the same layout, but keep
it optional: local filesystem sync works on a single machine.

Defaults (override with --bucket / --repo / RBE_BUCKET):
    bucket       kindredbluespirit/roboeval-sol-run   (public live bus)
    model repo   kindredbluespirit/roboeval-sol-smolvla
    dataset repo kindredbluespirit/roboeval-sol-data

Commands:
    create-bucket [--bucket NAME]
    push-policy --run NAME [--step STEP]
    pull-policy --run NAME [--keep N]
    push-rollouts --run NAME
    pull-rollouts --run NAME
    push-scripted --run NAME
    pull-scripted --run NAME
    daemon --role trainer|collector --run NAME [--interval 30]
    publish-model --run NAME [--repo USER/REPO] [--step STEP]
    publish-data --run NAME [--repo USER/REPO] [--stores DIR]

``daemon --role trainer`` periodically pushes new local policy checkpoints and
pulls completed rollout stores. ``daemon --role collector`` periodically pulls
the newest policy and pushes completed rollout stores. Run one daemon next to
each side when trainer/collector live on different machines or need backup.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUCKET = os.environ.get("RBE_BUCKET", "kindredbluespirit/roboeval-sol-run")
DEFAULT_MODEL_REPO = os.environ.get("RBE_MODEL_REPO", "kindredbluespirit/roboeval-sol-smolvla")
DEFAULT_DATASET_REPO = os.environ.get("RBE_DATASET_REPO", "kindredbluespirit/roboeval-sol-data")
HF_CLI = os.environ.get("RBE_HF_CLI", "hf").split()
TIMEOUT_S = float(os.environ.get("RBE_BUCKET_TIMEOUT", "3600"))
log = logging.getLogger("hf_sync")


class BucketError(RuntimeError):
    pass


def _uri(bucket: str, remote: str) -> str:
    return f"hf://buckets/{bucket}/{remote.strip('/')}"


def _hf(args: list[str], *, capture: bool = False, check: bool = True) -> subprocess.CompletedProcess:
    cmd = HF_CLI + args
    log.debug("+ %s", " ".join(cmd))
    if capture:
        return subprocess.run(cmd, check=check, text=True, capture_output=True,
                              stdin=subprocess.DEVNULL, timeout=300)
    return subprocess.run(cmd, check=check, text=True, stdin=subprocess.DEVNULL, timeout=TIMEOUT_S)


def push_dir(bucket: str, local: str | Path, remote: str, exclude: list[str] | None = None) -> None:
    args = ["buckets", "sync", str(local), _uri(bucket, remote), "--format", "quiet"]
    for e in exclude or []:
        args += ["--exclude", e]
    _hf(args)


def pull_dir(bucket: str, remote: str, local: str | Path) -> None:
    Path(local).mkdir(parents=True, exist_ok=True)
    _hf(["buckets", "sync", _uri(bucket, remote), str(local), "--format", "quiet"])


def put_text(bucket: str, remote: str, text: str) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
        tmp = f.name
    try:
        _hf(["buckets", "cp", tmp, _uri(bucket, remote), "--format", "quiet"])
    finally:
        os.unlink(tmp)


def get_text(bucket: str, remote: str) -> str | None:
    r = _hf(["buckets", "cp", _uri(bucket, remote), "-"], capture=True, check=False)
    if r.returncode == 0:
        return r.stdout
    err = (r.stderr or "") + (r.stdout or "")
    if "not found in bucket" in err or "not found" in err.lower():
        return None
    raise BucketError(f"reading {remote} failed (exit {r.returncode}): {err.strip()[-500:]}")


def list_dir(bucket: str, remote: str) -> list[str]:
    r = _hf(["buckets", "list", _uri(bucket, remote), "--format", "json"], capture=True, check=False)
    if r.returncode != 0:
        raise BucketError(f"listing {remote} failed (exit {r.returncode}): {(r.stderr or '').strip()[-500:]}")
    if not r.stdout.strip():
        return []
    prefix = remote.strip("/") + "/"
    entries = json.loads(r.stdout)
    names = []
    for it in entries:
        path = it.get("path", "")
        if path.startswith(prefix):
            names.append(path[len(prefix):].strip("/").split("/")[0])
        else:
            names.append(path.strip("/").split("/")[-1])
    return sorted(set(n for n in names if n))


def _run_dir(run: str) -> Path:
    p = Path(run)
    return p if p.is_absolute() else ROOT / p


def _run_label(run: str) -> str:
    """Run name for remote bucket prefixes (never include local directories)."""
    return Path(str(run).rstrip("/")).name


def _latest_local_step(run_dir: Path) -> Path | None:
    pdir = run_dir / "policies"
    latest = pdir / "LATEST"
    if latest.exists():
        cand = pdir / latest.read_text().strip()
        if cand.is_dir() and (cand / "config.json").exists():
            return cand
    cands = sorted((p for p in pdir.glob("step_*") if p.is_dir() and (p / "config.json").exists()))
    return cands[-1] if cands else None


def cmd_create_bucket(a) -> int:
    _hf(["buckets", "create", a.bucket, "--exist-ok"])
    log.info("bucket ready: hf://buckets/%s (public unless created private)", a.bucket)
    return 0


def push_policy(a) -> int:
    run_dir = _run_dir(a.run)
    ckpt = Path(a.step) if a.step and Path(a.step).exists() else (
        run_dir / "policies" / a.step if a.step else _latest_local_step(run_dir)
    )
    if ckpt is None or not (ckpt / "config.json").exists():
        raise SystemExit(f"no local policy checkpoint found under {run_dir / 'policies'}")
    ckpt = ckpt.resolve()
    name = ckpt.name
    pushed = run_dir / "policies" / ".pushed"
    pushed.mkdir(parents=True, exist_ok=True)
    if (pushed / name).exists() and not a.force:
        log.info("policy %s already pushed (use --force to re-push)", name)
        return 0
    label = _run_label(a.run)
    remote = f"policies/{label}/{name}"
    t0 = time.time()
    push_dir(a.bucket, ckpt, remote, exclude=[".pushed", "*.tmp", "LATEST"])
    put_text(a.bucket, f"policies/{label}/LATEST", name + "\n")
    (pushed / name).touch()
    log.info("pushed policy %s -> bucket %s in %.1fs", name, a.bucket, time.time() - t0)
    return 0


def pull_policy(a) -> int:
    run_dir = _run_dir(a.run)
    label = _run_label(a.run)
    latest = (get_text(a.bucket, f"policies/{label}/LATEST") or "").strip()
    if not latest:
        log.info("no remote policy LATEST for run %s", a.run)
        return 0
    pdir = run_dir / "policies"
    pdir.mkdir(parents=True, exist_ok=True)
    dest = pdir / latest
    if not (dest / "config.json").exists():
        stage = pdir / (".staging_" + latest)
        shutil.rmtree(stage, ignore_errors=True)
        t0 = time.time()
        pull_dir(a.bucket, f"policies/{label}/{latest}", stage)
        if not (stage / "config.json").exists():
            shutil.rmtree(stage, ignore_errors=True)
            raise SystemExit(f"pulled policy {latest} is incomplete")
        shutil.rmtree(dest, ignore_errors=True)
        stage.rename(dest)
        log.info("pulled policy %s in %.1fs", latest, time.time() - t0)
    tmp = pdir / "LATEST.tmp"
    tmp.write_text(latest + "\n")
    tmp.replace(pdir / "LATEST")
    if a.keep > 0:
        steps = sorted((p for p in pdir.glob("step_*") if p.is_dir()), key=lambda p: p.name)
        for old in steps[:-a.keep]:
            shutil.rmtree(old, ignore_errors=True)
    return 0


def push_rollouts(a) -> int:
    run_dir = _run_dir(a.run)
    label = _run_label(a.run)
    rdir = run_dir / "rollouts"
    n = 0
    for done in sorted(rdir.glob("*/DONE")):
        r = done.parent
        if (r / ".pushed").exists():
            continue
        name = r.name
        t0 = time.time()
        push_dir(a.bucket, r, f"rollouts/{label}/{name}",
                 exclude=["DONE", ".pushed", ".staging*"])
        put_text(a.bucket, f"rollouts/{label}/{name}/DONE", done.read_text())
        (r / ".pushed").touch()
        n += 1
        log.info("pushed rollout %s in %.1fs", name, time.time() - t0)
    if not n:
        log.info("no new completed rollouts to push")
    return 0


def pull_rollouts(a) -> int:
    run_dir = _run_dir(a.run)
    rdir = run_dir / "rollouts"
    rdir.mkdir(parents=True, exist_ok=True)
    label = _run_label(a.run)
    names = list_dir(a.bucket, f"rollouts/{label}")
    n = 0
    for name in names:
        local = rdir / name
        if (local / "DONE").exists():
            continue
        remote_done = get_text(a.bucket, f"rollouts/{label}/{name}/DONE")
        if remote_done is None:
            continue
        stage = rdir / (".staging_" + name)
        shutil.rmtree(stage, ignore_errors=True)
        t0 = time.time()
        pull_dir(a.bucket, f"rollouts/{label}/{name}", stage)
        (stage / "DONE").write_text(remote_done)
        if local.exists():
            shutil.rmtree(local)
        stage.rename(local)
        n += 1
        log.info("pulled rollout %s in %.1fs", name, time.time() - t0)
    if not n:
        log.info("no new completed rollouts to pull")
    return 0


def push_scripted(a) -> int:
    stores = Path(a.stores)
    if not stores.exists():
        raise SystemExit(f"stores not found: {stores}")
    t0 = time.time()
    push_dir(a.bucket, stores, f"scripted/{_run_label(a.run)}", exclude=["*.tmp", "summary.json"])
    log.info("pushed scripted stores %s in %.1fs", stores, time.time() - t0)
    return 0


def pull_scripted(a) -> int:
    stores = Path(a.stores)
    if stores.exists() and any(stores.glob("*/meta.json")):
        log.info("scripted stores already present at %s", stores)
        return 0
    stage = stores.parent / (".staging_" + stores.name)
    shutil.rmtree(stage, ignore_errors=True)
    t0 = time.time()
    pull_dir(a.bucket, f"scripted/{_run_label(a.run)}", stage)
    if stores.exists():
        shutil.rmtree(stores)
    stage.rename(stores)
    log.info("pulled scripted stores -> %s in %.1fs", stores, time.time() - t0)
    return 0


def daemon(a) -> int:
    log.info("sync daemon role=%s run=%s bucket=%s interval=%.0fs", a.role, a.run, a.bucket, a.interval)
    while True:
        try:
            if a.role == "trainer":
                push_policy(a)
                pull_rollouts(a)
            else:
                pull_policy(a)
                push_rollouts(a)
        except Exception as e:  # noqa: BLE001
            log.exception("sync tick failed: %s", e)
        time.sleep(a.interval)


def publish_model(a) -> int:
    run_dir = _run_dir(a.run)
    ckpt = run_dir / "policies" / a.step if a.step else _latest_local_step(run_dir)
    if ckpt is None or not (ckpt / "config.json").exists():
        raise SystemExit(f"no checkpoint found for run {a.run}")
    remote_path = f"checkpoints/{ckpt.name}"
    cmd = ["upload", a.repo, str(ckpt), remote_path, "--repo-type", "model",
           "--commit-message", f"policy checkpoint {ckpt.name} ({a.run})"]
    if a.private:
        cmd.append("--private")
    _hf(cmd)
    metrics = run_dir / "train_metrics.jsonl"
    if metrics.exists():
        cmd = ["upload", a.repo, str(metrics), "metrics/train_metrics.jsonl", "--repo-type", "model"]
        if a.private:
            cmd.append("--private")
        _hf(cmd)
    log.info("published policy %s -> https://huggingface.co/%s", ckpt.name, a.repo)
    return 0


def publish_data(a) -> int:
    stores = Path(a.stores)
    if stores.exists():
        cmd = ["upload", a.repo, str(stores), "scripted", "--repo-type", "dataset",
               "--exclude", "*.tmp"]
        if a.private:
            cmd.append("--private")
        _hf(cmd)
        log.info("published scripted stores -> https://huggingface.co/datasets/%s", a.repo)
    run_dir = _run_dir(a.run)
    rounds = [p for p in sorted((run_dir / "rollouts").glob("round_*")) if (p / "DONE").exists()]
    if a.all_rollouts:
        for r in rounds:
            cmd = ["upload", a.repo, str(r), f"rollouts/{r.name}", "--repo-type", "dataset",
                   "--exclude", ".pushed"]
            if a.private:
                cmd.append("--private")
            _hf(cmd)
            log.info("published rollout %s", r.name)
    else:
        if rounds:
            r = rounds[-1]
            cmd = ["upload", a.repo, str(r), f"rollouts/{r.name}", "--repo-type", "dataset",
                   "--exclude", ".pushed"]
            if a.private:
                cmd.append("--private")
            _hf(cmd)
            log.info("published newest rollout %s (use --all-rollouts for all)", r.name)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bucket", default=DEFAULT_BUCKET, help=f"Hugging Face Storage Bucket (default {DEFAULT_BUCKET})")
    p.add_argument("--run", default=os.environ.get("RUN", "runs/run1"))
    p.add_argument("--stores", default=str(ROOT / "data/stores/scripted"))
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--bucket", default=argparse.SUPPRESS)
        sp.add_argument("--run", default=argparse.SUPPRESS)
        sp.add_argument("--stores", default=argparse.SUPPRESS)
        return sp

    common(sub.add_parser("create-bucket"))
    sp = common(sub.add_parser("push-policy"))
    sp.add_argument("--step", default=None)
    sp.add_argument("--force", action="store_true")
    sp = common(sub.add_parser("pull-policy"))
    sp.add_argument("--keep", type=int, default=2)
    common(sub.add_parser("push-rollouts"))
    common(sub.add_parser("pull-rollouts"))
    common(sub.add_parser("push-scripted"))
    common(sub.add_parser("pull-scripted"))
    sp = common(sub.add_parser("daemon"))
    sp.add_argument("--role", choices=["trainer", "collector"], required=True)
    sp.add_argument("--interval", type=float, default=30.0)
    sp = common(sub.add_parser("publish-model"))
    sp.add_argument("--repo", default=DEFAULT_MODEL_REPO)
    sp.add_argument("--step", default=None)
    sp.add_argument("--private", action="store_true")
    sp = common(sub.add_parser("publish-data"))
    sp.add_argument("--repo", default=DEFAULT_DATASET_REPO)
    sp.add_argument("--all-rollouts", action="store_true")
    sp.add_argument("--private", action="store_true")

    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fn = {
        "create-bucket": cmd_create_bucket,
        "push-policy": push_policy,
        "pull-policy": pull_policy,
        "push-rollouts": push_rollouts,
        "pull-rollouts": pull_rollouts,
        "push-scripted": push_scripted,
        "pull-scripted": pull_scripted,
        "daemon": daemon,
        "publish-model": publish_model,
        "publish-data": publish_data,
    }[a.cmd]
    return int(fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
