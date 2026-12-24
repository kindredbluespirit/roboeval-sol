#!/usr/bin/env python3
"""Live edge-failure recovery data: run a policy on seed list, and for every failed episode
store scripted recovery continuations (track + retry).

- Policy phase: headless episode against the policy server (operating settings:
  chunk_exec=5, noise_temperature=0.35, deterministic seed-noise by default).
- On failure:
  - track (sim/deviation.py): align the failed policy path to reference scripted runs,
    branch at the first deviation onset, record the matched scripted controller steering
    back to the reference path (Shift clock).
  - retry (sim/scripted.Retry): branch at the first stall event (or handover_latest while
    hovering), let scripted Retry reopen/rise/settle and redo the task.
  Only full-reward successful continuations are stored (frames from the branch state on).

    MUJOCO_GL=egl .venv-sim/bin/python scripts/generate_edge_recovery.py \
      --server http://127.0.0.1:8765 --seeds-file /tmp/opencode/edge_new_500.json \
      --out data/stores/recovery/liftpot_edge_r3/w0 --shard 0 4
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
from roboeval_sol.sim import deviation, scripted  # noqa: E402
from roboeval_sol.sim.stall import StallDetector  # noqa: E402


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


def _make_iface(resolution: int, cameras):
    from roboeval.challenge import spec
    from roboeval.challenge.submission import CameraSpec, Interface

    return Interface(
        absolute=False, ee=True, control_frequency=spec.CONTROL_FREQUENCY, proprioception=True,
        cameras=tuple(
            CameraSpec(name=c, resolution=(resolution, resolution), rgb=True, depth=False)
            for c in cameras
        ),
    )


class PolicyClient:
    def __init__(self, server: str):
        self.server = server.rstrip("/")
        self.meta = json.loads(urllib.request.urlopen(self.server + "/health", timeout=30).read())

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


def run_policy(env, client: PolicyClient, seed: int, args):
    from roboeval.challenge import spec

    family = "LiftPot"
    max_steps = spec.max_steps(family, spec.CONTROL_FREQUENCY)
    if args.max_steps > 0:
        max_steps = min(max_steps, args.max_steps)
    obs, info = env.reset(seed=int(seed))
    det = StallDetector(family)
    pending = []
    call_idx = 0
    t = 0
    termination = "budget"
    info_final = info
    actions = []
    handover_t = None
    trigger = None
    while t < max_steps:
        if not pending:
            images = {
                c: base64.b64encode(encode_jpeg(_capture(obs, c), 95)).decode()
                for c in args.cameras
            }
            payload = {
                "proprio": np.asarray(obs["proprioception"], np.float32).tolist(),
                "grippers": np.asarray(obs["proprioception_grippers"], np.float32).tolist(),
                "images": images,
                "task_id": TASK_TO_ID[family],
                "episode_step": int(t),
            }
            if args.seed_noise:
                payload["noise_seed"] = int((int(seed) * 1000003 + call_idx) & 0x7FFFFFFF)
            if args.noise_temperature is not None:
                payload["noise_temperature"] = float(args.noise_temperature)
            if args.num_steps is not None:
                payload["num_steps"] = int(args.num_steps)
            call_idx += 1
            resp = client.act(payload)
            chunk = np.asarray(resp["actions_env"], np.float32)
            n_exec = args.chunk_exec if args.chunk_exec > 0 else len(chunk)
            pending = [chunk[k] for k in range(min(n_exec, len(chunk)))]
        a = np.asarray(pending.pop(0), np.float32).copy()
        a = np.clip(a, env.action_space.low, env.action_space.high)
        actions.append(a.copy())
        obs, _, terminated, truncated, info_final = env.step(a)
        t += 1
        opening = np.asarray(obs["proprioception_grippers"], np.float64).ravel()[:2]
        events = det.on_step(a, opening, t)
        if handover_t is None:
            hit = [e for e in events if e in set(args.trigger)]
            if hit:
                handover_t, trigger = t, "stall:" + ",".join(hit)
            elif args.handover_latest > 0 and t >= args.handover_latest and not env.success:
                handover_t, trigger = t, "timeout"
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
    return {
        "seed": int(seed), "actions": np.asarray(actions, np.float32),
        "termination": termination, "steps": int(t), "success": bool(success),
        "metrics": _metrics(family, info_final, t, spec.CONTROL_FREQUENCY),
        "handover_t": handover_t, "trigger": trigger, "info_final": info_final,
    }


def _record_branch(env, ctl, seed: int, prefix: np.ndarray, branch_t: int, clock0: int | None,
                   args, family: str = "LiftPot", cameras_override=None):
    """Replay prefix actions, then run ctl clocked at clock0 + (t - branch_t); record from branch on."""
    cameras = args.cameras if cameras_override is None else cameras_override
    from roboeval.challenge import spec

    max_steps = spec.max_steps(family, spec.CONTROL_FREQUENCY)
    if args.max_steps > 0:
        max_steps = min(max_steps, args.max_steps)
    obs, info = env.reset(seed=int(seed))
    for i in range(int(branch_t)):
        act = np.clip(prefix[i], env.action_space.low, env.action_space.high)
        obs, _, te, tr, info = env.step(act)
        if env.success or te or tr:
            return {"skipped": f"replay ended early at {i + 1}"}, None
    states, grippers, actions = [], [], []
    images = {c: [] for c in cameras}
    t = int(branch_t)
    termination = "budget"
    info_final = info
    while t < max_steps:
        states.append(np.asarray(obs["proprioception"], np.float32))
        grippers.append(np.asarray(obs["proprioception_grippers"], np.float32))
        for c in cameras:
            images[c].append(encode_jpeg(_capture(obs, c), args.jpeg_quality))
        clock = t if clock0 is None else int(clock0) + (t - int(branch_t))
        a = np.asarray(ctl(env, clock), dtype=np.float32)
        if not np.isfinite(a).all():
            raise RuntimeError(f"non-finite scripted action seed {seed} step {t}")
        a[12:14] = (a[12:14] > 0.5).astype(np.float32)
        actions.append(a.copy())
        obs, _, terminated, truncated, info_final = env.step(
            np.clip(a, env.action_space.low, env.action_space.high)
        )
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
    success = termination == "success" or bool(env.success)
    metrics = _metrics(family, info_final, t, spec.CONTROL_FREQUENCY)
    rec = {
        "termination": termination, "steps": int(t), "recovery_steps": int(t - branch_t),
        "branch_t": int(branch_t), "success": bool(success), "metrics": metrics,
    }
    frames = None
    if states:
        frames = {
            "states": np.stack(states).astype(np.float32),
            "grippers": np.stack(grippers).astype(np.float32),
            "actions": np.stack(actions).astype(np.float32),
            "images": images,
        }
    return rec, frames


def make_track_branch(env, loc_env, seed: int, actions: np.ndarray, args):
    dev = deviation.locate(loc_env, "LiftPot", seed, actions, args.budget)
    if dev is None:
        return {"skipped": "no track branch"}, None, None
    t_b, ref_k, j = int(dev["t_b"]), int(dev["ref_k"]), int(dev["j"])
    ps, rnd = deviation.ref_seed(seed, ref_k)
    ctl, _ = scripted.make("liftpot", seed=ps, randomize=rnd)
    # advance the controller on its reference episode up to matched frame j
    env.reset(seed=int(seed))
    for t in range(j):
        a = np.asarray(ctl(env, t), np.float32)
        a[12:14] = (a[12:14] > 0.5).astype(np.float32)
        env.step(np.clip(a, env.action_space.low, env.action_space.high))
    rec, frames = _record_branch(env, ctl, seed, actions, t_b, j, args)
    if rec is not None and "skipped" not in rec:
        rec.update({"ref_k": ref_k, "ref_j": j, "ref_len": dev["ref_len"], "onset_what": dev["what"]})
    return rec, frames, dev


RETRY_VARIANTS = (
    ("default", {}),
    ("rise15", dict(rise=0.15, back=0.05, rise_steps=45, settle=12)),
    ("rise20", dict(rise=0.22, back=0.10, open_steps=10, rise_steps=60, settle=12)),
    ("rise25", dict(rise=0.30, back=0.15, open_steps=12, rise_steps=80, settle=15)),
)


def _retry_ctl(seed: int, variant: str, over: dict):
    from roboeval_sol.sim.scripted import Retry

    inner, _ = scripted.make("liftpot", seed=int(seed) * 16, randomize=True)
    if not over:
        return Retry(inner, "LiftPot")
    return Retry(inner, "LiftPot", **over)


def make_retry_branch(fast_env, env, seed: int, actions: np.ndarray, handover_t: int, args):
    """Try the Retry reset-parameter cascade on a fast env, then record the first complete success."""
    for name, over in RETRY_VARIANTS:
        ctl = _retry_ctl(seed, name, over)
        rec_f, _ = _record_branch(fast_env, ctl, seed, actions, handover_t, None, args,
                                  cameras_override=[])
        if rec_f is None or "skipped" in rec_f or not rec_f["success"]:
            continue
        if not _accepted(rec_f["success"], rec_f["metrics"], args.require_full_reward):
            continue
        ctl = _retry_ctl(seed, name, over)
        rec, frames = _record_branch(env, ctl, seed, actions, handover_t, None, args)
        if rec is not None and "skipped" not in rec:
            rec["retry_variant"] = name
            return rec, frames
    return {"skipped": "retry cascade exhausted"}, None


def _store(writer, rec, frames, seed, args, meta_extra):
    from roboeval.challenge import spec

    variation = args.variation or spec.VARIATIONS[0]
    writer.add_episode(
        {"state": frames["states"], "state_gripper": frames["grippers"], "actions": frames["actions"]},
        frames["images"],
        {
            "family": "LiftPot", "variation": variation, "source": "recovery",
            "policy": "liftpot", "seed": int(seed), "success": True,
            "termination": rec["termination"], "steps": int(rec["steps"]),
            "metrics": rec["metrics"], "branch_t": int(rec["branch_t"]),
            "t0": int(rec["branch_t"]), "recovery_steps": int(rec["recovery_steps"]),
            **meta_extra,
        },
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="http://127.0.0.1:8765")
    p.add_argument("--seeds-file", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("I", "N"))
    p.add_argument("--out", type=Path, default=None, help="store dir (required unless --dry-run)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--variation", default=None)
    p.add_argument("--cameras", nargs="+", default=["head", "front", "external", "left_wrist", "right_wrist"])
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--chunk-exec", type=int, default=5)
    p.add_argument("--noise-temperature", type=float, default=0.35)
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--seed-noise", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--trigger", nargs="*", default=["empty", "motion"])
    p.add_argument("--handover-latest", type=int, default=75)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--stages", nargs="+", default=["track", "retry"])
    p.add_argument("--require-full-reward", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()

    from roboeval.challenge import spec
    from roboeval.challenge.submission import make_env

    if a.seeds is not None:
        seeds = [int(s) for s in a.seeds]
    elif a.seeds_file is not None:
        txt = a.seeds_file.read_text().strip()
        if txt.startswith("["):
            seeds = [int(s) for s in json.loads(txt)]
        else:
            seeds = [int(s) for s in txt.split()]
    else:
        raise SystemExit("provide --seeds or --seeds-file")
    seeds = [s for idx, s in enumerate(seeds) if idx % a.shard[1] == a.shard[0]]
    if a.limit:
        seeds = seeds[:a.limit]

    if not a.dry_run:
        if a.out is None:
            raise SystemExit("--out required unless --dry-run")
        if a.out.exists():
            if not a.overwrite:
                raise SystemExit(f"{a.out} exists; use --overwrite")
            shutil.rmtree(a.out)
        partial = a.out.parent / (a.out.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        writer = StoreWriter(
            partial, cameras=a.cameras, fps=spec.CONTROL_FREQUENCY,
            info={"source": "recovery", "origin": "recovery_edge_live", "policy": "liftpot",
                  "family": "LiftPot", "variation": a.variation or spec.VARIATIONS[0],
                  "resolution": a.resolution, "mode": "edge_recovery_live",
                  "stages": list(a.stages)},
        )
    else:
        writer = partial = None

    variation = a.variation or spec.VARIATIONS[0]
    env = make_env("LiftPot", variation, _make_iface(a.resolution, a.cameras))
    fast_env = make_env("LiftPot", variation, _make_iface(32, []))
    loc_env = fast_env
    a.budget = spec.max_steps("LiftPot", spec.CONTROL_FREQUENCY)
    client = PolicyClient(a.server)
    print(f"policy server: {client.meta}", flush=True)

    n_ep = n_pol_succ = n_fail = n_tr = n_tt = n_tr_st = n_tt_st = 0
    t0 = time.time()
    for seed in seeds:
        n_ep += 1
        pr = run_policy(env, client, seed, a)
        if pr["success"]:
            n_pol_succ += 1
            print(f"seed={seed} policy success steps={pr['steps']} tp={pr['metrics'].get('tp')}", flush=True)
            continue
        n_fail += 1
        actions = pr["actions"]
        stored_any = False
        extra_base = {"policy_checkpoint": client.meta.get("checkpoint"),
                      "policy_step": client.meta.get("step"),
                      "policy_termination": pr["termination"], "policy_steps": pr["steps"],
                      "handover_t": pr["handover_t"], "trigger": pr["trigger"]}
        if "track" in a.stages:
            rec, frames, dev = make_track_branch(env, loc_env, seed, actions, a)
            if rec is not None and "skipped" not in rec:
                n_tr += 1
                stored = False
                if frames is not None and _accepted(rec["success"], rec["metrics"], a.require_full_reward):
                    if not a.dry_run:
                        _store(writer, rec, frames, seed, a, {
                            **extra_base, "origin": "recovery_track", "scenario": "track",
                            "ref_k": rec["ref_k"], "ref_j": rec["ref_j"],
                            "onset_what": rec["onset_what"],
                        })
                        n_tr_st += 1; stored_any = True
                    stored = True
                print(f"seed={seed} FAIL policy_steps={pr['steps']} | TRACK t_b={rec['branch_t']} "
                      f"ref_k={rec['ref_k']} j={rec['ref_j']} what={rec['onset_what']} "
                      f"{rec['termination']}/{rec['steps']} rec_steps={rec['recovery_steps']} "
                      f"success={rec['success']} tp={rec['metrics'].get('tp')} stored={stored}", flush=True)
            else:
                print(f"seed={seed} FAIL policy_steps={pr['steps']} | TRACK skip "
                      f"{(rec or {}).get('skipped', 'none')}", flush=True)
        if "retry" in a.stages and pr["handover_t"] is not None:
            rec, frames = make_retry_branch(fast_env, env, seed, actions, int(pr["handover_t"]), a)
            if rec is not None and "skipped" not in rec:
                n_tt += 1
                stored = False
                if frames is not None and _accepted(rec["success"], rec["metrics"], a.require_full_reward):
                    if not a.dry_run:
                        _store(writer, rec, frames, seed, a, {
                            **extra_base, "origin": "recovery_retry", "scenario": "retry",
                            "retry_variant": rec.get("retry_variant"),
                        })
                        n_tt_st += 1; stored_any = True
                    stored = True
                print(f"seed={seed} FAIL policy_steps={pr['steps']} | RETRY t_b={rec['branch_t']} "
                      f"trigger={pr['trigger']} variant={rec.get('retry_variant')} "
                      f"{rec['termination']}/{rec['steps']} rec_steps={rec['recovery_steps']} "
                      f"success={rec['success']} tp={rec['metrics'].get('tp')} stored={stored}", flush=True)
            else:
                print(f"seed={seed} FAIL policy_steps={pr['steps']} | RETRY skip "
                      f"{(rec or {}).get('skipped', 'none')}", flush=True)
        if not stored_any and pr["handover_t"] is None:
            print(f"seed={seed} FAIL policy_steps={pr['steps']} (no trigger)", flush=True)
    env.close()
    fast_env.close()
    if not a.dry_run:
        writer.close()
        partial.rename(a.out)
    print(f"SUMMARY episodes={n_ep} policy_success={n_pol_succ} failures={n_fail} "
          f"track_found={n_tr} track_stored={n_tr_st} retry_found={n_tt} retry_stored={n_tt_st} "
          f"seconds={round(time.time() - t0, 1)} store={None if a.dry_run else str(a.out)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
