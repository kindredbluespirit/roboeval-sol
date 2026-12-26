#!/usr/bin/env python3
"""Collect policy rollouts into an rbe store (run in the simulator venv).

The policy runs in ``scripts/serve_policy.py`` (training venv, GPU); this
process only talks to it over local HTTP and steps the RoboEval environment:

    MUJOCO_GL=egl .venv-sim/bin/python scripts/collect_rollouts.py \
        --server http://127.0.0.1:8765 \
        --out runs/my_run/rollouts/round_0001 \
        --families LiftPot --episodes-per-family 4 --rollouts-per-seed 2 --noise 0.01

Each episode records the observation before every action, the executed env
action, running outcome/stage/metrics, and the policy's head predictions.
A ``DONE`` marker is written last; the trainer watches ``<dir>/*/DONE`` and
refreshes its dataset and advantages without restarting.

With ``--workers N`` the episodes are partitioned deterministically across N
spawned worker processes (each with its own MuJoCo/EGL context). Each worker
writes a shard store under ``<out>.shards/worker_XX``; the parent merges the
shards into a single ``rbe_store_v1`` store at ``--out`` (and computes
advantages) and only then writes the round-level ``DONE`` marker. A
crashed/failed worker leaves no ``DONE``.
"""

from __future__ import annotations

import argparse
import base64
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.advantages import compute_advantages  # noqa: E402
from roboeval_sol.sim.metric_recorder import (  # noqa: E402
    MetricRecorder,
    m_run_row,
    stage_row,
)
from roboeval_sol.data.store import (  # noqa: E402
    StoreReader,
    StoreWriter,
    encode_jpeg,
    merge_stores,
    validate_store,
)
from roboeval_sol.data.tasks import (  # noqa: E402
    BUDGET_SECONDS,
    STAGE_COUNT,
    TASK_FAMILIES,
    TASK_TO_ID,
)

TOGO_METRIC_KEYS = (
    "total_cartesian_path_length",
    "total_joint_path_length",
    "total_orientation_path_length",
    "self_collision_count",
    "env_collision_count",
    "slip_count",
    "avg_joint_jerk",
    "avg_cartesian_jerk",
    "bimanual_arm_velocity_difference",
    "bimanual_gripper_vertical_difference",
)


def _num(info: dict, key: str, default: float = 0.0) -> float:
    v = info.get(key, default)
    if v is None:
        return default
    if isinstance(v, dict):
        return float(np.mean(list(v.values()))) if v else default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _step_outcome(info: dict) -> float:
    return 0.7 * float(info.get("task_success", 0.0)) + 0.3 * float(info.get("subtask_progress", 0.0))


def _stage_flags(info: dict) -> np.ndarray:
    flags = np.zeros(5, np.float32)
    reached = info.get("task_stage_reached", {}) or {}
    for key, value in reached.items():
        try:
            idx = int(key) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < 5:
            flags[idx] = float(bool(value))
    return flags


def _metrics_run(info: dict, t: int, hz: int) -> np.ndarray:
    vals = [t / hz]
    for key in TOGO_METRIC_KEYS:
        v = info.get(key)
        if v is None:
            alt = key.replace("avg_", "overall_avg_")
            v = info.get(alt, 0.0)
        vals.append(_num(info, key) if v is None else (float(np.mean(list(v.values()))) if isinstance(v, dict) else float(v)))
    return np.asarray(vals, np.float32)


class PolicyClient:
    def __init__(self, url: str, timeout: float = 300.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.last_checkpoint = None
        self.last_step = None
        req = urllib.request.Request(self.url + "/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            meta = json.loads(r.read())
        self.last_checkpoint = meta.get("checkpoint")
        self.last_step = meta.get("step")

    def act(self, payload: dict) -> dict:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.url + "/act", data=data, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            resp = json.loads(r.read())
        if "error" in resp:
            raise RuntimeError(f"policy server error: {resp['error']}")
        if resp.get("checkpoint") != self.last_checkpoint:
            self.last_checkpoint = resp.get("checkpoint")
            self.last_step = resp.get("step")
        return resp


def _make_interface(cameras, resolution):
    from roboeval.challenge.submission import CameraSpec, Interface

    return Interface(
        absolute=False,
        ee=True,
        control_frequency=20,
        proprioception=True,
        cameras=tuple(
            CameraSpec(name=c, resolution=(resolution, resolution), rgb=True, depth=False)
            for c in cameras
        ),
    )


def _atomic_write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) if isinstance(obj, (dict, list)) else str(obj))
    os.replace(tmp, path)


def _build_tasks(a, spec) -> list[dict]:
    tasks: list[dict] = []
    for fam_idx, family in enumerate(a.families):
        if family not in TASK_FAMILIES:
            raise SystemExit(f"unknown family {family}")
        for k in range(a.episodes_per_family):
            seed = a.seed_base + fam_idx * 10000 + k
            for r_idx in range(a.rollouts_per_seed):
                tasks.append({"family": family, "seed": int(seed), "r_idx": int(r_idx)})
    return tasks


def _partition_tasks(tasks: list[dict], n_workers: int) -> list[list[dict]]:
    """Deterministically partition tasks into ``n_workers`` contiguous chunks."""
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    n_workers = min(n_workers, len(tasks))
    chunks: list[list[dict]] = []
    for idx in range(n_workers):
        start = idx * len(tasks) // n_workers
        end = (idx + 1) * len(tasks) // n_workers
        chunks.append(tasks[start:end])
    return [c for c in chunks if c]


def _collect_worker(payload: dict) -> None:
    """Worker entry point: collect assigned episodes into ``payload['out']`` store."""
    a = SimpleNamespace(**payload["args"])
    tasks = payload["tasks"]
    out = Path(payload["out"])
    worker_idx = int(payload.get("worker_idx", 0))
    if out.exists():
        if not a.overwrite:
            raise SystemExit(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)

    from roboeval.challenge import results as res
    from roboeval.challenge import spec
    from roboeval.challenge.submission import make_env

    iface = _make_interface(a.cameras, a.resolution)
    client = PolicyClient(a.server, timeout=a.timeout)
    writer = StoreWriter(
        out,
        cameras=a.cameras,
        fps=20,
        info={"source": "rollout", "resolution": a.resolution, "noise": a.noise,
              "use_cfg": bool(a.use_cfg), "cfg_weight": a.cfg_weight,
              "checkpoint": client.last_checkpoint, "policy_step": client.last_step,
              "server": a.server, "workers": getattr(a, "workers", 1)},
    )
    try:
        from roboeval.challenge import scoring
    except Exception:
        scoring = None

    summary = []
    t_all = time.time()
    ep_counter = 0
    env = None
    cur_family = None
    try:
        for task in tasks:
            family = task["family"]
            seed = int(task["seed"])
            r_idx = int(task["r_idx"])
            max_steps = spec.max_steps(family, spec.CONTROL_FREQUENCY)
            if a.max_steps > 0:
                max_steps = min(max_steps, a.max_steps)
            if family != cur_family:
                if env is not None:
                    env.close()
                env = make_env(family, a.variation, iface)
                cur_family = family
            rng = np.random.default_rng(seed * 1000 + r_idx)
            obs, info = env.reset(seed=seed)
            recorder = None
            try:
                recorder = MetricRecorder()
                recorder.attach(env)
            except Exception as exc:  # noqa: BLE001 - recorder is optional diagnostics
                print(f"{family} seed={seed}: metric recorder unavailable: {exc}", flush=True)
                recorder = None
            states, grippers, actions = [], [], []
            outcomes, stage_flags, metrics_run = [], [], []
            m_run, ev_acc_series = [], []
            pred_success, pred_completion, pred_stage, pred_togo = [], [], [], []
            images = {c: [] for c in a.cameras}
            pending: list[np.ndarray] = []
            call_idx = 0
            latest_pred = {
                "success_pred": 0.0, "completion_pred": 0.0,
                "stage_pred": [0.0] * 5, "togo_pred": [0.0] * 11,
            }
            termination = "budget"
            info_final = info
            t = 0
            while t < max_steps:
                # record frame before action t
                img_bytes = {}
                for c in a.cameras:
                    img = np.asarray(obs[f"rgb_{c}"])
                    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
                        img = np.transpose(img, (1, 2, 0))
                    b = encode_jpeg(img, a.jpeg_quality)
                    images[c].append(b)
                    img_bytes[c] = b
                states.append(np.asarray(obs["proprioception"], np.float32))
                grippers.append(np.asarray(obs["proprioception_grippers"], np.float32))
                pred_success.append(float(latest_pred["success_pred"]))
                pred_completion.append(float(latest_pred["completion_pred"]))
                ps = list(latest_pred["stage_pred"]) + [0.0] * 5
                pt = list(latest_pred["togo_pred"]) + [0.0] * 11
                pred_stage.append(np.asarray(ps[:5], np.float32))
                pred_togo.append(np.asarray(pt[:11], np.float32))

                if not pending:
                    req = {
                        "proprio": states[-1].tolist(),
                        "grippers": grippers[-1].tolist(),
                        "images": {c: base64.b64encode(img_bytes[c]).decode()
                                   for c in a.cameras if c not in set(a.hide_cameras or [])},
                        "task_id": TASK_TO_ID[family],
                        "episode_step": int(t),
                    }
                    if a.use_cfg:
                        req["use_cfg"] = True
                    if a.cfg_weight is not None:
                        req["cfg_weight"] = float(a.cfg_weight)
                    if a.num_steps is not None:
                        req["num_steps"] = int(a.num_steps)
                    if a.noise_temperature is not None:
                        req["noise_temperature"] = float(a.noise_temperature)
                    if a.seed_noise:
                        req["noise_seed"] = int(
                            ((seed * 1009 + r_idx) * 1000003 + call_idx) & 0x7FFFFFFF
                        )
                        call_idx += 1
                    resp = client.act(req)
                    latest_pred = {
                        "success_pred": resp.get("pred_success", 0.0),
                        "completion_pred": resp.get("pred_completion", 0.0),
                        "stage_pred": resp.get("pred_stage", [0.0] * 5),
                        "togo_pred": resp.get("pred_togo", [0.0] * 11),
                    }
                    chunk = np.asarray(resp["actions_env"], np.float32)
                    n_exec = a.chunk_exec if a.chunk_exec > 0 else len(chunk)
                    pending = [chunk[i] for i in range(min(n_exec, len(chunk)))]
                    # overwrite this frame's prediction record with the fresh response
                    pred_success[-1] = float(latest_pred["success_pred"])
                    pred_completion[-1] = float(latest_pred["completion_pred"])
                    pred_stage[-1] = np.asarray(list(latest_pred["stage_pred"])[:5], np.float32)
                    pred_togo[-1] = np.asarray(list(latest_pred["togo_pred"])[:11], np.float32)
                action = np.asarray(pending.pop(0), np.float32).copy()
                # Record the clean policy action as the regression target; any
                # exploration noise is applied only to the executed action.
                clean_action = np.clip(action, env.action_space.low, env.action_space.high)
                if a.noise > 0:
                    action[:12] += rng.normal(0.0, a.noise, 12).astype(np.float32)
                action = np.clip(action, env.action_space.low, env.action_space.high)
                actions.append(clean_action)
                obs, _, terminated, truncated, info_final = env.step(action)
                # Post-step running metrics aligned with the frame of this action
                # (Ilia's recorder convention; step_increments expects m_run[t] post-action).
                outcomes.append(_step_outcome(info_final))
                stage_flags.append(_stage_flags(info_final))
                metrics_run.append(_metrics_run(info_final, t, 20))
                m_run.append(m_run_row(info_final, t))
                t += 1
                if env.success:
                    termination = "success"
                    break
                if terminated:
                    termination = "fail"
                    break
                if truncated:
                    termination = "unhealthy"
                    break
            if t == 0:
                print(f"{family} seed={seed} r={r_idx}: empty episode; skipping", flush=True)
                continue
            success = termination == "success" or bool(env.success)
            raw = res.to_jsonable(info_final)
            metrics = res.episode_metrics(raw, t, 20)
            score = scoring.task_scores(family, metrics)["score"] if scoring is not None else (
                0.7 * float(success) + 0.3 * float(raw.get("subtask_progress", 0.0))
            )
            terminal_outcome = 0.7 * float(bool(success)) + 0.3 * float(raw.get("subtask_progress", 0.0))
            if recorder is not None:
                rb_counts, ev_acc = recorder.take()
            else:
                rb_counts = np.zeros((t, 3), np.float32)
                ev_acc = np.zeros((t, 8), np.float64)
            if len(rb_counts) != t:
                rb_counts = np.resize(rb_counts, (t, 3)).astype(np.float32)
            if len(ev_acc) != t:
                ev_acc = np.resize(ev_acc, (t, 8)).astype(np.float64)
            arrays = {
                "state": np.stack(states).astype(np.float32),
                "state_gripper": np.stack(grippers).astype(np.float32),
                "actions": np.stack(actions).astype(np.float32),
                "outcome": np.asarray(outcomes, np.float32),
                "stage_flags": np.stack(stage_flags).astype(np.float32),
                "metrics_run": np.stack(metrics_run).astype(np.float32),
                "m_run": np.stack(m_run).astype(np.float64),
                "rb_counts": rb_counts.astype(np.float32),
                "ev_acc": ev_acc.astype(np.float64),
                "pred_success": np.asarray(pred_success, np.float32),
                "pred_completion": np.asarray(pred_completion, np.float32),
                "pred_stage": np.stack(pred_stage).astype(np.float32),
                "pred_togo": np.stack(pred_togo).astype(np.float32),
            }
            ep_info = {
                "family": family,
                "variation": a.variation,
                "source": "rollout",
                "seed": int(seed),
                "rollout": int(r_idx),
                "success": bool(success),
                "termination": termination,
                "steps": int(t),
                "max_steps": int(max_steps),
                "budget_steps": int(max_steps),
                "stage_count": int(STAGE_COUNT[family]),
                "stage_flags_reset": [0] * 5,
                "t0": 0,
                "metrics": metrics,
                "score": float(score),
                "terminal_outcome": float(terminal_outcome),
                "noise": float(a.noise),
                "policy_checkpoint": client.last_checkpoint,
                "policy_step": client.last_step,
            }
            writer.add_episode(arrays, images, ep_info)
            rec = {
                "family": family, "seed": seed, "rollout": r_idx,
                "termination": termination, "steps": t, "success": bool(success),
                "score": float(score), "tp": raw.get("subtask_progress", 0.0),
            }
            summary.append(rec)
            print(
                f"{family} ep {ep_counter + 1} seed={seed} r={r_idx} {termination:9s} "
                f"steps={t:4d}/{max_steps} tp={rec['tp']} score={rec['score']:.3f}",
                flush=True,
            )
            ep_counter += 1
    finally:
        if env is not None:
            env.close()
    writer.close()
    _atomic_write_json(out / "summary.json", {
        "episodes": summary,
        "seconds": round(time.time() - t_all, 1),
        "num_episodes": writer.num_episodes,
        "num_frames": writer.num_frames,
        "checkpoint": writer.info.get("checkpoint"),
        "policy_step": writer.info.get("policy_step"),
        "worker": worker_idx,
    })


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="http://127.0.0.1:8765")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--families", nargs="+", default=list(TASK_FAMILIES))
    p.add_argument("--variation", default="PositionAndOrientation")
    p.add_argument("--cameras", nargs="+",
                   default=["head", "front", "external", "left_wrist", "right_wrist"])
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--episodes-per-family", type=int, default=2, help="distinct seeds per family")
    p.add_argument("--rollouts-per-seed", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=5000)
    p.add_argument("--noise", type=float, default=0.0,
                   help="std of Gaussian noise on the 12 arm action dims (grippers untouched)")
    p.add_argument("--chunk-exec", type=int, default=5,
                   help="env steps executed per policy query (0 = whole chunk)")
    p.add_argument("--max-steps", type=int, default=0, help="optional cap for smoke runs")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--use-cfg", action="store_true",
                   help="enable classifier-free guidance on the advantage token")
    p.add_argument("--cfg-weight", type=float, default=None,
                   help="CFG scale when --use-cfg is set (policy config default if omitted)")
    p.add_argument("--num-steps", type=int, default=None,
                   help="flow denoising steps (default: checkpoint config num_steps)")
    p.add_argument("--noise-temperature", type=float, default=None,
                   help="scale of the initial flow noise (default 1.0)")
    p.add_argument("--hide-cameras", nargs="*", default=[],
                   help="camera names omitted from the policy request (still recorded in stores)")
    p.add_argument("--seed-noise", action="store_true",
                   help="derive flow noise seeds from (env seed, rollout, policy call) for reproducible runs")
    p.add_argument("--score-exact-advantages", action="store_true",
                   help="compute score-exact RDS advantages instead of outcome-delta GAE")
    p.add_argument("--adv-use-pred-value", action="store_true",
                   help="with --score-exact-advantages: use the damped predicted-value baseline")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--workers", type=int, default=1,
                   help="parallel collector worker processes (default 1; deterministic task partition)")
    p.add_argument("--run-dir", type=Path, default=None,
                   help="run directory to log this round/eval to in MLflow (shared run id)")
    a = p.parse_args()
    if a.workers < 1:
        raise SystemExit("--workers must be >= 1")

    from roboeval.challenge import spec

    out = a.out
    if out.exists():
        if not a.overwrite:
            raise SystemExit(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)
    tasks = _build_tasks(a, spec)
    if not tasks:
        raise SystemExit("no episodes requested")

    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    t_all = time.time()

    if a.workers == 1:
        _collect_worker({"args": args_dict, "tasks": tasks, "out": str(out), "worker_idx": 0})
        shard_dirs: list[Path] = [out]
        summary_eps: list[dict] = []
        sp = out / "summary.json"
        if sp.exists():
            summary_eps = json.loads(sp.read_text()).get("episodes", [])
    else:
        chunks = _partition_tasks(tasks, a.workers)
        n_workers = len(chunks)
        shard_base = out.parent / (out.name + ".shards")
        if shard_base.exists():
            shutil.rmtree(shard_base)
        shard_base.mkdir(parents=True, exist_ok=True)
        ctx = mp.get_context("spawn")
        procs: list[tuple[mp.Process, Path]] = []
        for idx, chunk in enumerate(chunks):
            shard = shard_base / f"worker_{idx:02d}"
            proc = ctx.Process(
                target=_collect_worker,
                args=({"args": args_dict, "tasks": chunk, "out": str(shard),
                       "worker_idx": idx},),
                name=f"collector-{idx}",
            )
            proc.start()
            procs.append((proc, shard))
        failed = []
        for proc, _ in procs:
            proc.join()
            if proc.exitcode != 0:
                failed.append((proc.name, proc.exitcode))
        if failed:
            for proc, _ in procs:
                if proc.is_alive():
                    proc.terminate()
            shutil.rmtree(shard_base, ignore_errors=True)
            raise SystemExit(f"collector worker(s) failed: {failed}")
        shard_dirs = [shard for _, shard in procs if (shard / "meta.json").exists()]
        if not shard_dirs:
            shutil.rmtree(shard_base, ignore_errors=True)
            raise SystemExit("no worker produced a store")
        # Read summaries before the shard directories are removed below.
        summary_eps = []
        for d in shard_dirs:
            sp = d / "summary.json"
            if sp.exists():
                summary_eps.extend(json.loads(sp.read_text()).get("episodes", []))
        merge_stores(shard_dirs, out, info={"workers": n_workers}, overwrite=True)
        problems = validate_store(out)
        if problems:
            shutil.rmtree(shard_base, ignore_errors=True)
            raise SystemExit("merged store validation failed: " + "; ".join(problems[:5]))
        shutil.rmtree(shard_base, ignore_errors=True)

    reader = StoreReader(out, load_arrays=False)
    num_episodes = int(reader.meta["num_episodes"])
    num_frames = int(reader.meta["num_frames"])
    info_meta = reader.meta.get("info", {})
    checkpoint = info_meta.get("checkpoint")
    policy_step = info_meta.get("policy_step")

    if num_frames > 0:
        compute_advantages(
            [out],
            score_exact=bool(a.score_exact_advantages),
            use_pred_value=bool(a.adv_use_pred_value),
        )
    _atomic_write_json(out / "summary.json", {
        "episodes": summary_eps,
        "seconds": round(time.time() - t_all, 1),
        "num_episodes": num_episodes,
        "num_frames": num_frames,
        "checkpoint": checkpoint,
        "workers": a.workers,
    })
    (out / "DONE").write_text(json.dumps({"episodes": num_episodes, "frames": num_frames}) + "\n")
    print(f"wrote {num_episodes} episodes / {num_frames} frames to {out}", flush=True)

    # Optional MLflow logging into the owning run (only when --run-dir is given
    # and that run already has an MLflow run id created by the trainer).
    if a.run_dir is not None:
        try:
            from roboeval_sol.ops.tracking import (
                log_summary_to_tracker,
                parse_step_from_checkpoint,
                tracker_for_run_dir,
            )

            phase = "eval" if out.parent.name == "eval" else "rollout"
            t = tracker_for_run_dir(a.run_dir, require_run_id=True, tags={"last_phase": phase})
            if t is not None:
                summary_obj = json.loads((out / "summary.json").read_text())
                step = policy_step
                if step is None:
                    step = parse_step_from_checkpoint(checkpoint)
                log_summary_to_tracker(
                    t,
                    summary_obj,
                    out / "summary.json",
                    prefix=phase,
                    step=step,
                    artifact_subdir=(f"rollouts/{out.name}" if phase == "rollout" else f"eval/{out.name}"),
                    extra_tags={
                        "last_checkpoint": str(checkpoint),
                        "last_policy_step": step,
                    },
                )
                t.end()
        except Exception as exc:  # noqa: BLE001 - tracking must never fail a collection
            print(f"mlflow tracking skipped: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
