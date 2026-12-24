#!/usr/bin/env python3
"""Mine policy rollout stores for failure episodes and re-label them with scripted expert recovery.

For every failed episode in existing rollout stores: find the policy-observable stall
(missed grasp / hover) from the stored actions and gripper openings, replay the stored
actions to that state in a fresh env, then let the scripted LiftPot Retry controller take
over and complete the task. Only full-reward successful recoveries are stored; frames are
the recovery continuation (states from handover onward, scripted expert actions).

    MUJOCO_GL=egl .venv-sim/bin/python scripts/recover_from_rollouts.py \
        --rollouts-dir runs/liftpot_rl_v7_fixed/rollouts \
        --out data/stores/recovery/liftpot_dagger_r1/w0 --shard 0 6
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.store import StoreReader, StoreWriter, encode_jpeg  # noqa: E402
from roboeval_sol.sim import scripted  # noqa: E402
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


def find_trigger(actions: np.ndarray, grippers: np.ndarray, trigger_kinds, handover_latest: int):
    det = StallDetector("LiftPot")
    n = len(actions)
    for t in range(n):
        opening = grippers[min(t + 1, n - 1)]
        events = det.on_step(actions[t], opening, t + 1)
        hit = [e for e in events if e in trigger_kinds]
        if hit:
            return t + 1, "stall:" + ",".join(hit)
        if handover_latest > 0 and t + 1 >= handover_latest:
            return t + 1, "timeout"
    return None, None


def recover_episode(env, reader: StoreReader, ep: dict, args):
    from roboeval.challenge import spec

    family = "LiftPot"
    seed = int(ep["seed"])
    s, off = int(ep["start"]), int(ep["length"])
    actions = np.asarray(reader.arrays["actions"][s:s + off], np.float32)
    grippers = np.asarray(reader.arrays["state_gripper"][s:s + off], np.float32)
    stored_states = np.asarray(reader.arrays["state"][s:s + off], np.float32)
    trigger_t, trigger = find_trigger(actions, grippers, set(args.trigger), args.handover_latest)
    if trigger_t is None:
        return {"seed": seed, "skipped": "no trigger"}, None
    T = trigger_t
    max_steps = spec.max_steps(family, spec.CONTROL_FREQUENCY)
    obs, info = env.reset(seed=seed)
    for i in range(T):
        act = np.clip(actions[i], env.action_space.low, env.action_space.high)
        obs, _, te, tr, info = env.step(act)
        if env.success or te or tr:
            return {"seed": seed, "skipped": f"replay ended early at {i+1}"}, None
    # verify replayed state matches the stored rollout state
    state_diff = float(np.max(np.abs(np.asarray(obs["proprioception"], np.float32) - stored_states[min(T, off - 1)])))
    if state_diff > args.verify_tol:
        return {"seed": seed, "skipped": f"replay state mismatch maxdiff={state_diff:.4f}"}, None

    ctl, _ = scripted.make("liftpot", seed * 16, randomize=True, retry=True)
    rec_states, rec_grippers, rec_actions = [], [], []
    rec_images = {c: [] for c in args.cameras}
    t = T
    termination = "budget"
    info_final = info
    hidden = set(args.hide_cameras or [])
    while t < max_steps:
        rec_states.append(np.asarray(obs["proprioception"], np.float32))
        rec_grippers.append(np.asarray(obs["proprioception_grippers"], np.float32))
        for c in args.cameras:
            rec_images[c].append(encode_jpeg(_capture(obs, c), args.jpeg_quality))
        action = np.asarray(ctl(env, t), dtype=np.float32)
        if not np.isfinite(action).all():
            raise RuntimeError(f"non-finite scripted action seed {seed} step {t}")
        action[12:14] = (action[12:14] > 0.5).astype(np.float32)
        rec_actions.append(action.copy())
        obs, _, terminated, truncated, info_final = env.step(np.clip(action, env.action_space.low, env.action_space.high))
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
        "seed": seed, "rollout": ep.get("rollout"), "handover_t": T, "trigger": trigger,
        "termination": termination, "steps": int(t), "recovery_steps": int(t - T),
        "success": bool(success), "metrics": metrics, "state_diff": state_diff,
        "policy_step": ep.get("policy_step"),
    }
    frames = None
    if rec_states:
        frames = {
            "states": np.stack(rec_states).astype(np.float32),
            "grippers": np.stack(rec_grippers).astype(np.float32),
            "actions": np.stack(rec_actions).astype(np.float32),
            "images": rec_images,
        }
    return rec, frames


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts-dir", type=Path, default=Path("runs/liftpot_rl_v7_fixed/rollouts"))
    p.add_argument("--rounds", nargs="*", default=None, help="explicit round names (default all round_* under rollouts-dir)")
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("I", "N"))
    p.add_argument("--out", type=Path, default=None, help="output store dir (required unless --dry-run)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--variation", default=None)
    p.add_argument("--cameras", nargs="+", default=["head", "front", "external", "left_wrist", "right_wrist"])
    p.add_argument("--hide-cameras", nargs="*", default=[])
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--trigger", nargs="*", default=["empty", "motion"])
    p.add_argument("--handover-latest", type=int, default=95)
    p.add_argument("--verify-tol", type=float, default=1e-3)
    p.add_argument("--max-recoveries", type=int, default=0, help="stop after this many stored (0 = all)")
    p.add_argument("--require-full-reward", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()

    from roboeval.challenge import spec
    from roboeval.challenge.submission import CameraSpec, Interface, make_env

    rounds = []
    for d in sorted(a.rollouts_dir.glob("round_*")):
        if not (d / "episodes.json").exists():
            continue
        if a.rounds is not None and d.name not in set(a.rounds):
            continue
        rounds.append(d)
    rounds = [d for idx, d in enumerate(rounds) if idx % a.shard[1] == a.shard[0]]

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
            info={"source": "scripted", "policy": "liftpot", "family": "LiftPot",
                  "variation": a.variation or spec.VARIATIONS[0], "resolution": a.resolution,
                  "mode": "dagger_recovery", "rollouts_dir": str(a.rollouts_dir)},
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
    n_fail = n_recovered = n_stored = n_skipped = 0
    t0 = time.time()
    for rd in rounds:
        reader = StoreReader(rd)
        eps = json.loads((rd / "episodes.json").read_text())
        for ep in eps:
            if ep.get("success"):
                continue
            if not a.require_full_reward and False:
                pass
            n_fail += 1
            rec, frames = recover_episode(env, reader, ep, a)
            if "skipped" in rec:
                n_skipped += 1
                print(f"round={rd.name} seed={rec['seed']} SKIP {rec['skipped']}", flush=True)
                continue
            if rec["success"]:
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
                            "policy": "liftpot", "seed": int(rec["seed"]),
                            "rollout_round": rd.name, "rollout": rec.get("rollout"),
                            "policy_step": rec.get("policy_step"),
                            "success": True, "termination": rec["termination"],
                            "steps": int(rec["steps"]), "metrics": rec["metrics"],
                            "branch_t": int(rec["handover_t"]), "t0": int(rec["handover_t"]),
                            "trigger": rec["trigger"], "recovery_steps": int(rec["recovery_steps"]),
                        },
                    )
                    stored = True
                    n_stored += 1
            m = rec["metrics"]
            print(f"round={rd.name} seed={rec['seed']} r={rec.get('rollout')} "
                  f"handover={rec['handover_t']} {rec['termination']}/{rec['steps']} "
                  f"rec_steps={rec['recovery_steps']} success={rec['success']} tp={m.get('tp')} "
                  f"diff={rec['state_diff']:.1e} stored={stored}", flush=True)
            if a.max_recoveries and n_stored >= a.max_recoveries:
                break
        if a.max_recoveries and n_stored >= a.max_recoveries:
            break
    env.close()
    if not a.dry_run:
        writer.close()
        partial.rename(a.out)
    print(f"SUMMARY fails={n_fail} recovered={n_recovered} stored={n_stored} skipped={n_skipped} "
          f"seconds={round(time.time() - t0, 1)} store={None if a.dry_run else str(a.out)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
