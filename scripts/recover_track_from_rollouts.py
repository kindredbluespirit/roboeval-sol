#!/usr/bin/env python3
"""Mine policy rollout failures for scripted 'track' recovery continuations.

For every failed LiftPot episode in rollout stores: align the failed policy path to
reference scripted runs (sim/deviation.py), find the first deviation onset, replay the
policy actions to that branch frame, then let the matched scripted controller (advanced
on its own reference episode to the matched frame) steer the state back onto the
reference path and finish the task. Only full-reward successful continuations are stored.
Stored frames start at the branch state (states observed there, scripted expert actions),
like recover_from_rollouts.py does for the Retry stage.

    MUJOCO_GL=egl .venv-sim/bin/python scripts/recover_track_from_rollouts.py \
        --rollouts-dir runs/liftpot_rl_v7_fixed/rollouts \
        --out data/stores/recovery/liftpot_track_r3/w0 --shard 0 6 --dry-run --limit 5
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
from roboeval_sol.sim import deviation, scripted  # noqa: E402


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


def recover_track_episode(loc_env, rec_env, reader: StoreReader, ep: dict, args):
    from roboeval.challenge import spec

    family = "LiftPot"
    seed = int(ep["seed"])
    s, n = int(ep["start"]), int(ep["length"])
    actions = np.asarray(reader.arrays["actions"][s:s + n], np.float32)
    budget = int(ep.get("budget_steps") or spec.max_steps(family, spec.CONTROL_FREQUENCY))
    dev = deviation.locate(loc_env, family, seed, actions, budget)
    if dev is None:
        return {"seed": seed, "skipped": "no track branch"}, None
    t_b, ref_k, j = int(dev["t_b"]), int(dev["ref_k"]), int(dev["j"])
    ps, rnd = deviation.ref_seed(seed, ref_k)
    ctl, _ = scripted.make("liftpot", seed=ps, randomize=rnd)
    # Advance the scripted controller on its own reference episode up to the matched frame.
    rec_env.reset(seed=seed)
    for t in range(j):
        a = np.asarray(ctl(rec_env, t), np.float32)
        a[12:14] = (a[12:14] > 0.5).astype(np.float32)
        rec_env.step(np.clip(a, rec_env.action_space.low, rec_env.action_space.high))
    # Reset and replay the policy's actions to the deviation onset.
    obs, info = rec_env.reset(seed=seed)
    for i in range(t_b):
        act = np.clip(actions[i], rec_env.action_space.low, rec_env.action_space.high)
        obs, _, te, tr, info = rec_env.step(act)
        if rec_env.success or te or tr:
            return {"seed": seed, "skipped": f"replay ended early at {i + 1}"}, None
    max_steps = spec.max_steps(family, spec.CONTROL_FREQUENCY)
    if args.max_steps > 0:
        max_steps = min(max_steps, args.max_steps)
    rec_states, rec_grippers, rec_actions = [], [], []
    rec_images = {c: [] for c in args.cameras}
    t = t_b
    termination = "budget"
    info_final = info
    while t < max_steps:
        rec_states.append(np.asarray(obs["proprioception"], np.float32))
        rec_grippers.append(np.asarray(obs["proprioception_grippers"], np.float32))
        for c in args.cameras:
            rec_images[c].append(encode_jpeg(_capture(obs, c), args.jpeg_quality))
        action = np.asarray(ctl(rec_env, j + (t - t_b)), dtype=np.float32)
        if not np.isfinite(action).all():
            raise RuntimeError(f"non-finite scripted action seed {seed} step {t}")
        action[12:14] = (action[12:14] > 0.5).astype(np.float32)
        rec_actions.append(action.copy())
        obs, _, terminated, truncated, info_final = rec_env.step(
            np.clip(action, rec_env.action_space.low, rec_env.action_space.high)
        )
        t += 1
        if rec_env.success:
            termination = "success"
            break
        if terminated:
            termination = "fail"
            break
        if truncated:
            termination = "unhealthy"
            break
    success = termination == "success" or bool(rec_env.success)
    metrics = _metrics(family, info_final, t, spec.CONTROL_FREQUENCY)
    rec = {
        "seed": seed, "rollout": ep.get("rollout"), "policy_step": ep.get("policy_step"),
        "branch_t": t_b, "ref_k": ref_k, "ref_j": j, "ref_len": dev["ref_len"],
        "onset_what": dev["what"], "termination": termination, "steps": int(t),
        "recovery_steps": int(t - t_b), "success": bool(success), "metrics": metrics,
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
    p.add_argument("--rounds", nargs="*", default=None)
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("I", "N"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--variation", default=None)
    p.add_argument("--cameras", nargs="+", default=["head", "front", "external", "left_wrist", "right_wrist"])
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--require-full-reward", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()

    from roboeval.challenge import spec
    from roboeval.challenge.submission import make_env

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
            info={"source": "recovery", "origin": "recovery_track", "policy": "liftpot",
                  "family": "LiftPot", "variation": a.variation or spec.VARIATIONS[0],
                  "resolution": a.resolution, "mode": "recovery_track",
                  "rollouts_dir": str(a.rollouts_dir)},
        )
    else:
        writer = partial = None

    variation = a.variation or spec.VARIATIONS[0]
    loc_env = make_env("LiftPot", variation, _make_iface(32, []))
    rec_env = make_env("LiftPot", variation, _make_iface(a.resolution, a.cameras))
    n_fail = n_found = n_recovered = n_stored = n_skipped = 0
    t0 = time.time()
    stop = False
    for rd in rounds:
        reader = StoreReader(rd)
        eps = json.loads((rd / "episodes.json").read_text())
        for ep in eps:
            if ep.get("success"):
                continue
            if a.limit and n_fail >= a.limit:
                stop = True
                break
            n_fail += 1
            rec, frames = recover_track_episode(loc_env, rec_env, reader, ep, a)
            if "skipped" in rec and rec.get("skipped", "").startswith("no track"):
                n_skipped += 1
                print(f"round={rd.name} seed={rec['seed']} SKIP {rec['skipped']}", flush=True)
                continue
            if rec.get("branch_t") is not None:
                n_found += 1
            if rec.get("success"):
                n_recovered += 1
            stored = False
            if frames is not None and _accepted(rec["success"], rec["metrics"], a.require_full_reward):
                if not a.dry_run:
                    writer.add_episode(
                        {"state": frames["states"], "state_gripper": frames["grippers"], "actions": frames["actions"]},
                        frames["images"],
                        {
                            "family": "LiftPot", "variation": variation, "source": "recovery",
                            "origin": "recovery_track", "scenario": "track",
                            "policy": "liftpot", "seed": int(rec["seed"]),
                            "rollout_round": rd.name, "rollout": rec.get("rollout"),
                            "policy_step": rec.get("policy_step"),
                            "success": True, "termination": rec["termination"],
                            "steps": int(rec["steps"]), "metrics": rec["metrics"],
                            "branch_t": int(rec["branch_t"]), "t0": int(rec["branch_t"]),
                            "ref_k": int(rec["ref_k"]), "ref_j": int(rec["ref_j"]),
                            "onset_what": rec["onset_what"],
                            "recovery_steps": int(rec["recovery_steps"]),
                        },
                    )
                    stored = True
                    n_stored += 1
            m = rec["metrics"]
            print(f"round={rd.name} seed={rec['seed']} t_b={rec.get('branch_t')} ref_k={rec.get('ref_k')} "
                  f"j={rec.get('ref_j')} what={rec.get('onset_what')} {rec['termination']}/{rec['steps']} "
                  f"rec_steps={rec['recovery_steps']} success={rec['success']} tp={m.get('tp')} "
                  f"stored={stored}", flush=True)
            if a.limit and n_fail >= a.limit:
                stop = True
                break
        if stop:
            break
    loc_env.close()
    rec_env.close()
    if not a.dry_run:
        writer.close()
        partial.rename(a.out)
    print(f"SUMMARY fails={n_fail} found={n_found} recovered={n_recovered} stored={n_stored} "
          f"skipped={n_skipped} seconds={round(time.time() - t0, 1)} store={None if a.dry_run else str(a.out)}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
