#!/usr/bin/env python3
"""DAgger-style recovery data: run the learned policy, hand over to the scripted expert on a
policy-observable stall (missed grasp / hover), and record the expert recovery continuation.

Runs in the simulator venv against a running policy server (scripts/serve_policy.py).
Only complete, full-reward recoveries are stored; the stored frames are the recovery branch
(states observed at handover onward, scripted expert actions), like generate_scripted_data
inject mode but with the failure states coming from the policy itself (not synthetic errors).

    MUJOCO_GL=egl .venv-sim/bin/python scripts/generate_recovery_data.py \
        --server http://127.0.0.1:8765 --out data/stores/recovery/liftpot_dagger_r1 \
        --seeds 30000 30001 ...
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.store import StoreWriter, encode_jpeg  # noqa: E402
from roboeval_sol.data.tasks import TASK_TO_ID  # noqa: E402
from roboeval_sol.sim import scripted  # noqa: E402
from roboeval_sol.sim.stall import StallDetector  # noqa: E402

OFFICIAL_SEEDS = set(range(1000, 1050))


def _capture(obs, c: str) -> np.ndarray:
    img = np.asarray(obs[f"rgb_{c}"])
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
        img = np.transpose(img, (1, 2, 0))
    return img


def _metrics(family: str, info: dict, steps: int, hz: int) -> dict:
    try:
        from roboeval.challenge import results as res

        raw = res.to_jsonable(info)
        return res.episode_metrics(raw, steps, hz)
    except Exception:
        return {}


def _accepted(success: bool, metrics: dict, full_reward_only: bool) -> bool:
    if not success:
        return False
    if not full_reward_only or not metrics:
        return True
    return (
        float(metrics.get("tp", 0.0)) >= 1.0 - 1e-6
        and abs(float(metrics.get("scc", 0.0))) < 1e-9
        and abs(float(metrics.get("sc", 0.0))) < 1e-9
    )


class PolicyClient:
    def __init__(self, server: str):
        self.server = server.rstrip("/")
        meta = json.loads(urllib.request.urlopen(self.server + "/health", timeout=30).read())
        self.meta = meta

    def act(self, payload: dict) -> dict:
        req = urllib.request.Request(
            self.server + "/act", data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read())
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp


def run_episode(env, client: PolicyClient, seed: int, args):
    """Run policy until success or a handover trigger, then scripted Retry to completion.
    Returns (record, recovery_frames or None)."""
    from roboeval.challenge import spec

    family = "LiftPot"
    cameras = args.cameras
    max_steps = spec.max_steps(family, spec.CONTROL_FREQUENCY)
    if args.max_steps > 0:
        max_steps = min(max_steps, args.max_steps)

    obs, info = env.reset(seed=int(seed))
    detector = StallDetector(family)
    pending = []
    call_idx = 0
    t = 0
    termination = "budget"
    info_final = info
    handover_t = None
    trigger = None
    ctl = None
    hidden = set(args.hide_cameras or [])
    rec_states, rec_grippers, rec_actions = [], [], []
    rec_images = {c: [] for c in cameras}
    recover_trace = []

    while t < max_steps:
        if handover_t is None:
            # --- learned policy phase ---
            if not pending:
                images = {}
                for c in cameras:
                    if c in hidden:
                        continue
                    images[c] = base64.b64encode(encode_jpeg(_capture(obs, c), 95)).decode()
                payload = {
                    "proprio": np.asarray(obs["proprioception"], np.float32).tolist(),
                    "grippers": np.asarray(obs["proprioception_grippers"], np.float32).tolist(),
                    "images": images,
                    "task_id": TASK_TO_ID[family],
                    "episode_step": int(t),
                }
                if args.seed_noise:
                    payload["noise_seed"] = int((int(seed) * 1000003 + call_idx) & 0x7FFFFFFF)
                    call_idx += 1
                if args.noise_temperature is not None:
                    payload["noise_temperature"] = float(args.noise_temperature)
                if args.num_steps is not None:
                    payload["num_steps"] = int(args.num_steps)
                resp = client.act(payload)
                chunk = np.asarray(resp["actions_env"], np.float32)
                n_exec = args.chunk_exec if args.chunk_exec > 0 else len(chunk)
                pending = [chunk[k] for k in range(min(n_exec, len(chunk)))]
            action = np.asarray(pending.pop(0), np.float32).copy()
            action = np.clip(action, env.action_space.low, env.action_space.high)
            action_exec = action
        else:
            # --- scripted expert recovery phase ---
            if ctl is None:
                ctl, _ = scripted.make("liftpot", seed=int(seed) * 16, randomize=True, retry=True)
            if t == handover_t or True:
                rec_states.append(np.asarray(obs["proprioception"], np.float32))
                rec_grippers.append(np.asarray(obs["proprioception_grippers"], np.float32))
                for c in cameras:
                    rec_images[c].append(encode_jpeg(_capture(obs, c), args.jpeg_quality))
            action = np.asarray(ctl(env, t), dtype=np.float32)
            if not np.isfinite(action).all():
                raise RuntimeError(f"non-finite scripted action seed {seed} step {t}")
            action[12:14] = (action[12:14] > 0.5).astype(np.float32)
            action_exec = np.clip(action, env.action_space.low, env.action_space.high)
            rec_actions.append(action.copy())

        obs, _, terminated, truncated, info_final = env.step(action_exec)
        t += 1
        opening = np.asarray(obs["proprioception_grippers"], np.float64).ravel()[:2]

        if handover_t is None:
            events = detector.on_step(action_exec, opening, t)
            if args.trigger and any(e in args.trigger for e in events):
                trigger = "stall:" + ",".join(e for e in events if e in args.trigger)
            elif args.progress_gate > 0 and t >= args.progress_gate and not env.success:
                from roboeval.challenge import results as res

                raw_now = res.to_jsonable(info_final)
                tp_now = float(raw_now.get("subtask_progress", 0.0))
                if tp_now < args.progress_floor:
                    trigger = f"no_progress:tp={tp_now:.2f}"
            if trigger is None and args.handover_latest > 0 and t >= args.handover_latest and not env.success:
                trigger = "timeout"
            if trigger is not None:
                handover_t = t
        if env.success:
            termination = "success"
            break
        if terminated:
            termination = "fail"
            break
        if truncated:
            termination = "unhealthy"
            break

    success = termination == "success" or bool(env.success)
    metrics = _metrics(family, info_final, t, spec.CONTROL_FREQUENCY)
    rec = {
        "seed": int(seed), "handover_t": handover_t, "trigger": trigger,
        "termination": termination, "steps": int(t),
        "recovery_steps": (int(t) - int(handover_t)) if handover_t is not None else 0,
        "success": bool(success), "metrics": metrics,
    }
    frames = None
    if handover_t is not None and rec_states:
        frames = {
            "states": np.stack(rec_states).astype(np.float32),
            "grippers": np.stack(rec_grippers).astype(np.float32),
            "actions": np.stack(rec_actions).astype(np.float32),
            "images": rec_images,
        }
    return rec, frames


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="http://127.0.0.1:8765")
    p.add_argument("--out", type=Path, default=None, help="store directory (required unless --dry-run)")
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--seed0", type=int, default=30000)
    p.add_argument("--episodes", type=int, default=20, help="used when --seeds not given")
    p.add_argument("--max-attempts", type=int, default=0, help="cap total attempted seeds (default episodes or len(seeds))")
    p.add_argument("--variation", default=None)
    p.add_argument("--cameras", nargs="+", default=["head", "front", "external", "left_wrist", "right_wrist"])
    p.add_argument("--hide-cameras", nargs="*", default=[])
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--chunk-exec", type=int, default=5)
    p.add_argument("--noise-temperature", type=float, default=None)
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--seed-noise", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--trigger", nargs="*", default=["empty", "motion"],
                   help="StallDetector events that trigger expert handover")
    p.add_argument("--handover-latest", type=int, default=95,
                   help="also hand over if still running after this many env steps (0 = off)")
    p.add_argument("--progress-gate", type=int, default=0,
                   help="also hand over at this many env steps if subtask progress < --progress-floor (0 = off)")
    p.add_argument("--progress-floor", type=float, default=0.5)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--dry-run", action="store_true", help="probe only; do not write a store")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--require-full-reward", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()

    from roboeval.challenge import spec
    from roboeval.challenge.submission import CameraSpec, Interface, make_env

    if not a.dry_run:
        if a.out is None:
            raise SystemExit("--out is required unless --dry-run")
        if a.out.exists():
            if not a.overwrite:
                raise SystemExit(f"{a.out} exists; use --overwrite")
            shutil.rmtree(a.out)
        partial = a.out.parent / (a.out.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        writer = StoreWriter(
            partial, cameras=a.cameras, fps=spec.CONTROL_FREQUENCY,
            info={"source": "scripted", "policy": "liftpot", "family": "LiftPot",
                  "variation": a.variation or spec.VARIATIONS[0], "resolution": a.resolution,
                  "mode": "dagger_recovery"},
        )
    else:
        writer = partial = None

    iface = Interface(
        absolute=False, ee=True, control_frequency=spec.CONTROL_FREQUENCY, proprioception=True,
        cameras=tuple(CameraSpec(name=c, resolution=(a.resolution, a.resolution), rgb=True, depth=False)
                      for c in a.cameras),
    )
    variation = a.variation or spec.VARIATIONS[0]
    env = make_env("LiftPot", variation, iface)
    client = PolicyClient(a.server)
    print(f"policy server: {client.meta}", flush=True)

    if a.seeds:
        seeds = [int(s) for s in a.seeds]
    else:
        seeds = []
        s = a.seed0
        while len(seeds) < a.episodes:
            if s not in OFFICIAL_SEEDS:
                seeds.append(s)
            s += 1
    max_attempts = a.max_attempts if a.max_attempts > 0 else len(seeds)
    n_ok = n_attempts = n_recovered = 0
    t0 = time.time()
    for seed in seeds:
        if n_attempts >= max_attempts:
            break
        n_attempts += 1
        rec, frames = run_episode(env, client, seed, a)
        if rec["handover_t"] is not None and rec["success"]:
            n_recovered += 1
        stored = False
        if frames is not None and _accepted(rec["success"], rec["metrics"], a.require_full_reward):
            if not a.dry_run:
                writer.add_episode(
                    {"state": frames["states"], "state_gripper": frames["grippers"], "actions": frames["actions"]},
                    frames["images"],
                    {
                        "family": "LiftPot", "variation": variation, "source": "scripted",
                        "origin": "dagger_recovery", "scenario": "dagger_recovery",
                        "policy": "liftpot", "seed": int(seed),
                        "success": True, "termination": rec["termination"],
                        "steps": int(rec["steps"]),
                        "metrics": rec["metrics"],
                        "branch_t": int(rec["handover_t"]), "t0": int(rec["handover_t"]),
                        "trigger": rec["trigger"],
                        "recovery_steps": int(rec["recovery_steps"]),
                    },
                )
                stored = True
                n_ok += 1
        m = rec["metrics"]
        print(f"seed={seed} handover={rec['handover_t']} trigger={rec['trigger']} "
              f"{rec['termination']}/{rec['steps']} rec_steps={rec['recovery_steps']} "
              f"success={rec['success']} tp={m.get('tp')} stored={stored}", flush=True)
        if not a.dry_run and a.max_attempts == 0 and n_ok >= a.episodes:
            break
        if not a.dry_run and n_attempts >= max_attempts:
            break
    env.close()
    if not a.dry_run:
        writer.close()
        partial.rename(a.out)
    print(f"SUMMARY attempts={n_attempts} recovered={n_recovered} stored={n_ok} "
          f"seconds={round(time.time() - t0, 1)} "
          f"store={None if a.dry_run else str(a.out)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
