#!/usr/bin/env python3
"""DAgger-style recovery data from the trained recovery specialist's own rollouts.

For each stored recovery source episode (r1/r2 with rollout metadata): replay the base
rollout prefix to the branch state, roll out the recovery policy server from there,
then at selected frames s (after s specialist steps) run the scripted Retry cascade
from that live drifted state. Full-reward successes are stored as new recovery episodes.

    MUJOCO_GL=egl .venv-sim/bin/python scripts/collect_recovery_dagger_live.py \
      --server http://127.0.0.1:8766 --out data/stores/recovery/liftpot_dagger_live_r5/w0
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.store import StoreReader, StoreWriter, encode_jpeg  # noqa: E402
from roboeval_sol.data.tasks import TASK_TO_ID  # noqa: E402
import generate_edge_recovery as ger  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="http://127.0.0.1:8766")
    p.add_argument("--sources", nargs="+", type=Path, default=[
        Path("data/stores/recovery/liftpot_dagger_r1"), Path("data/stores/recovery/liftpot_dagger_r2")])
    p.add_argument("--rollouts-dir", type=Path, default=Path("runs/liftpot_rl_v7_fixed/rollouts"))
    p.add_argument("--steps", type=int, nargs="+", default=[5, 15, 25, 35])
    p.add_argument("--roll-steps", type=int, default=70)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--variation", default=None)
    p.add_argument("--cameras", nargs="+", default=["head", "front", "external", "left_wrist", "right_wrist"])
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--noise-temperature", type=float, default=1.0)
    p.add_argument("--chunk-exec", type=int, default=5)
    p.add_argument("--require-full-reward", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()

    from roboeval.challenge import spec
    from roboeval.challenge.submission import make_env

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

    if a.out.exists():
        if not a.overwrite:
            raise SystemExit(f"{a.out} exists; use --overwrite")
        shutil.rmtree(a.out)
    partial = a.out.parent / (a.out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    writer = StoreWriter(
        partial, cameras=a.cameras, fps=spec.CONTROL_FREQUENCY,
        info={"source": "recovery", "origin": "recovery_dagger_live", "policy": "liftpot",
              "family": "LiftPot", "variation": a.variation or spec.VARIATIONS[0],
              "resolution": a.resolution, "mode": "dagger_live"},
    )

    variation = a.variation or spec.VARIATIONS[0]
    env = make_env("LiftPot", variation, ger._make_iface(a.resolution, a.cameras))
    fast_env = make_env("LiftPot", variation, ger._make_iface(32, []))
    client = ger.PolicyClient(a.server)
    print("policy server:", client.meta, flush=True)
    args = argparse.Namespace(cameras=a.cameras, jpeg_quality=a.jpeg_quality,
                              max_steps=0, resolution=a.resolution,
                              require_full_reward=a.require_full_reward)
    n_att = n_stored = 0
    t0 = time.time()
    for root, ep in items:
        seed = int(ep["seed"]); rnd = ep["rollout_round"]; roll = ep.get("rollout")
        T = int(ep["branch_t"])
        rd = a.rollouts_dir / rnd
        if not (rd / "episodes.json").exists():
            continue
        rreader = StoreReader(rd)
        cand = [e for e in rreader.episodes
                if int(e.get("seed", -1)) == seed and (roll is None or e.get("rollout") == roll)]
        if not cand:
            continue
        re = cand[0]
        roll_actions = np.asarray(rreader.arrays["actions"][re["start"]:re["start"] + re["length"]], np.float32)
        # replay base prefix to the branch state, then roll the recovery specialist
        obs, info = env.reset(seed=seed)
        for act in roll_actions[:T]:
            obs, _, te, tr, info = env.step(np.clip(act, env.action_space.low, env.action_space.high))
        spec_actions = []
        pending = []
        call_idx = 0
        rec_t = 0
        max_steps = spec.max_steps("LiftPot", spec.CONTROL_FREQUENCY)
        while T + rec_t < max_steps and rec_t < a.roll_steps:
            if not pending:
                images = {c: base64.b64encode(encode_jpeg(ger._capture(obs, c), 95)).decode() for c in a.cameras}
                payload = {
                    "proprio": np.asarray(obs["proprioception"], np.float32).tolist(),
                    "grippers": np.asarray(obs["proprioception_grippers"], np.float32).tolist(),
                    "images": images, "task_id": TASK_TO_ID["LiftPot"],
                    "episode_step": int(rec_t),
                    "noise_seed": int((seed * 1000003 + call_idx) & 0x7FFFFFFF),
                    "noise_temperature": float(a.noise_temperature),
                }
                call_idx += 1
                resp = client.act(payload)
                chunk = np.asarray(resp["actions_env"], np.float32)
                pending = [chunk[k] for k in range(min(a.chunk_exec, len(chunk)))]
            act = np.clip(np.asarray(pending.pop(0), np.float32),
                          env.action_space.low, env.action_space.high)
            spec_actions.append(act.copy())
            obs, _, te, tr, info = env.step(act)
            rec_t += 1
            if env.success or te or tr:
                break
        if env.success:
            print(f"seed={seed} T={T} specialist recovered in {rec_t} steps (no dagger needed)", flush=True)
            continue
        for s in a.steps:
            if s >= len(spec_actions):
                continue
            n_att += 1
            prefix = np.concatenate([roll_actions[:T], np.stack(spec_actions[:s])], axis=0)
            chosen = None
            for name, over in ger.RETRY_VARIANTS:
                ctl = ger._retry_ctl(seed, name, over)
                rec, _ = ger._record_branch(fast_env, ctl, seed, prefix, len(prefix), None,
                                            args, cameras_override=[])
                if rec and "skipped" not in rec and rec["success"] and ger._accepted(
                        rec["success"], rec["metrics"], a.require_full_reward):
                    chosen = (name, over)
                    break
            if chosen is None:
                continue
            name, over = chosen
            ctl = ger._retry_ctl(seed, name, over)
            rec, frames = ger._record_branch(env, ctl, seed, prefix, len(prefix), None, args)
            if rec is None or "skipped" in rec or frames is None:
                continue
            if not ger._accepted(rec["success"], rec["metrics"], a.require_full_reward):
                continue
            writer.add_episode(
                {"state": frames["states"], "state_gripper": frames["grippers"], "actions": frames["actions"]},
                frames["images"],
                {"family": "LiftPot", "variation": variation, "source": "recovery",
                 "origin": "recovery_dagger_live", "scenario": "dagger_live",
                 "policy": "liftpot", "seed": seed,
                 "rollout_round": rnd, "rollout": roll,
                 "policy_step": ep.get("policy_step"),
                 "source_branch_t": T, "spec_steps": int(s),
                 "branch_t": 0, "t0": 0, "retry_variant": name,
                 "success": True, "termination": rec["termination"],
                 "steps": int(rec["steps"]), "metrics": rec["metrics"],
                 "recovery_steps": int(rec["recovery_steps"])},
            )
            n_stored += 1
            print(f"seed={seed} T={T} s={s} variant={name} {rec['termination']}/{rec['steps']} "
                  f"rec_steps={rec['recovery_steps']} tp={rec['metrics'].get('tp')} stored=True", flush=True)
    env.close(); fast_env.close()
    writer.close(); partial.rename(a.out)
    print(f"SUMMARY attempts={n_att} stored={n_stored} seconds={round(time.time() - t0, 1)} "
          f"store={a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
