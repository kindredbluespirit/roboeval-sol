#!/usr/bin/env python3
"""Expand recovery demonstrations from intermediate states of existing recovery episodes.

For each stored recovery episode that carries rollout metadata (r1/r2 stores), replay the
original policy prefix and the stored recovery actions to an intermediate frame k, then
run the scripted Retry cascade from that live state. Full-reward successes are stored as
new recovery episodes (frames from that state on). This gives the recovery policy expert
labels on states along/around its own recovery trajectories (DAgger-style coverage).

    MUJOCO_GL=egl .venv-sim/bin/python scripts/expand_recovery_dagger.py \
      --out data/stores/recovery/liftpot_dagger_mid_r4/w0 --shard 0 8 --dry-run --limit 2
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.store import StoreReader, StoreWriter  # noqa: E402
import generate_edge_recovery as ger  # noqa: E402


def _replay_state(env, seed: int, actions: np.ndarray):
    env.reset(seed=int(seed))
    for a in actions:
        obs, _, te, tr, info = env.step(np.clip(a, env.action_space.low, env.action_space.high))
        if env.success or te or tr:
            return None, None, True
    return obs, env, False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", type=Path, default=[
        Path("data/stores/recovery/liftpot_dagger_r1"), Path("data/stores/recovery/liftpot_dagger_r2")])
    p.add_argument("--rollouts-dir", type=Path, default=Path("runs/liftpot_rl_v7_fixed/rollouts"))
    p.add_argument("--frames", type=int, nargs="+", default=[12, 25, 40, 55])
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    p.add_argument("--limit", type=int, default=0, help="limit source episodes")
    p.add_argument("--variation", default=None)
    p.add_argument("--cameras", nargs="+", default=["head", "front", "external", "left_wrist", "right_wrist"])
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--require-full-reward", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()

    from roboeval.challenge import spec
    from roboeval.challenge.submission import make_env

    # collect source episodes with metadata
    items = []
    for src in a.sources:
        for root in sorted(glob.glob(str(src / "*"))):
            epj = Path(root) / "episodes.json"
            if not epj.exists():
                continue
            for ep in json.loads(epj.read_text()):
                if ep.get("rollout_round") and ep.get("seed") is not None:
                    items.append((Path(root), ep))
    items = [x for i, x in enumerate(items) if i % a.shard[1] == a.shard[0]]
    if a.limit:
        items = items[:a.limit]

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
            info={"source": "recovery", "origin": "recovery_dagger_mid", "policy": "liftpot",
                  "family": "LiftPot", "variation": a.variation or spec.VARIATIONS[0],
                  "resolution": a.resolution, "mode": "dagger_mid"},
        )
    else:
        writer = partial = None

    variation = a.variation or spec.VARIATIONS[0]
    rec_env = make_env("LiftPot", variation, ger._make_iface(a.resolution, a.cameras))
    fast_env = make_env("LiftPot", variation, ger._make_iface(32, []))
    args = argparse.Namespace(cameras=a.cameras, jpeg_quality=a.jpeg_quality,
                              max_steps=a.max_steps, resolution=a.resolution,
                              require_full_reward=a.require_full_reward)
    n_att = n_ok = n_stored = n_skip = 0
    t0 = time.time()
    for root, ep in items:
        seed = int(ep["seed"])
        rnd = ep["rollout_round"]
        roll = ep.get("rollout")
        T = int(ep["branch_t"])
        src_name = Path(root).parent.name + "/" + Path(root).name
        rd = a.rollouts_dir / rnd
        if not (rd / "episodes.json").exists():
            continue
        rreader = StoreReader(rd)
        cand = [e for e in rreader.episodes
                if int(e.get("seed", -1)) == seed and (roll is None or e.get("rollout") == roll)]
        if not cand:
            n_skip += 1
            continue
        re = cand[0]
        roll_actions = np.asarray(rreader.arrays["actions"][re["start"]:re["start"] + re["length"]], np.float32)
        sreader = StoreReader(root)
        rec_actions = np.asarray(sreader.arrays["actions"][ep["start"]:ep["start"] + ep["length"]], np.float32)
        for k in a.frames:
            if k >= len(rec_actions):
                continue
            n_att += 1
            prefix = np.concatenate([roll_actions[:T], rec_actions[:k]], axis=0)
            chosen = None
            for name, over in ger.RETRY_VARIANTS:
                ctl = ger._retry_ctl(seed, name, over)
                rec, _ = ger._record_branch(
                    fast_env, ctl, seed, prefix, len(prefix), None, args, cameras_override=[])
                if rec and "skipped" not in rec and rec["success"] and ger._accepted(
                        rec["success"], rec["metrics"], a.require_full_reward):
                    chosen = (name, over, rec)
                    break
            if chosen is None:
                continue
            n_ok += 1
            name, over, recf = chosen
            ctl = ger._retry_ctl(seed, name, over)
            rec, frames = ger._record_branch(rec_env, ctl, seed, prefix, len(prefix), None, args)
            if rec is None or "skipped" in rec or frames is None:
                continue
            metrics = rec["metrics"]
            if not ger._accepted(rec["success"], metrics, a.require_full_reward):
                continue
            if not a.dry_run:
                writer.add_episode(
                    {"state": frames["states"], "state_gripper": frames["grippers"],
                     "actions": frames["actions"]},
                    frames["images"],
                    {"family": "LiftPot", "variation": variation, "source": "recovery",
                     "origin": "recovery_dagger_mid", "scenario": "dagger_mid",
                     "policy": "liftpot", "seed": seed,
                     "rollout_round": rnd, "rollout": roll,
                     "policy_step": ep.get("policy_step"),
                     "source_store": src_name, "source_branch_t": T,
                     "mid_frame": int(k), "branch_t": 0, "t0": 0,
                     "retry_variant": name, "success": True,
                     "termination": rec["termination"], "steps": int(rec["steps"]),
                     "metrics": metrics, "recovery_steps": int(rec["recovery_steps"])},
                )
                n_stored += 1
            print(f"src={src_name} seed={seed} T={T} k={k} variant={name} "
                  f"{rec['termination']}/{rec['steps']} rec_steps={rec['recovery_steps']} "
                  f"tp={metrics.get('tp')} stored={not a.dry_run}", flush=True)
    rec_env.close()
    fast_env.close()
    if not a.dry_run:
        writer.close()
        partial.rename(a.out)
    print(f"SUMMARY attempts={n_att} cascade_ok={n_ok} stored={n_stored} skip={n_skip} "
          f"seconds={round(time.time() - t0, 1)} store={None if a.dry_run else str(a.out)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
