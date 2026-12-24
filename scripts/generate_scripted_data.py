#!/usr/bin/env python3
"""Generate scripted demonstrations into rbe stores (run in the simulator venv).

    MUJOCO_GL=egl .venv-sim/bin/python scripts/generate_scripted_data.py \
        --out data/stores/tasks/liftpot --policies liftpot --episodes 5 \
        --seed0 20000 --tag g0001_plain

Plain mode runs the privileged scripted controller with per-episode parameter
randomisation (controller seed = env seed * 16).  Inject mode (`--inject`) first
runs the controller with ONE programmatic execution error (`roboeval_sol.sim.inject`),
replays that prefix, then records the scripted `Retry` recovery from the error
state.  Official challenge evaluation seeds 1000-1049 are skipped by default
(`--include-official` to allow them).  Only full-reward episodes without
self-collision or slip are stored by default (`--no-full-reward-only` to keep all
successes).  Stores are written atomically to `<out>/<policy>[_<tag>]`.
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

from roboeval_sol.data.store import StoreWriter, encode_jpeg  # noqa: E402
from roboeval_sol.sim import scripted  # noqa: E402

OFFICIAL_SEEDS = set(range(1000, 1050))


def _metrics(family: str, info: dict, steps: int, hz: int) -> dict:
    try:
        from roboeval.challenge import results as res

        raw = res.to_jsonable(info)
        return res.episode_metrics(raw, steps, hz)
    except Exception:
        return {}


def _seed_iter(seed0: int, exclude_official: bool):
    s = int(seed0)
    while True:
        if not (exclude_official and s in OFFICIAL_SEEDS):
            yield s
        s += 1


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


def _capture(obs, c: str) -> np.ndarray:
    img = np.asarray(obs[f"rgb_{c}"])
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
        img = np.transpose(img, (1, 2, 0))
    return img


def _ee_state(env) -> np.ndarray:
    from roboeval_sol.sim.scripted_common import ee_sites

    return np.asarray(ee_sites(env), np.float32).reshape(-1)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policies", nargs="+", default=list(scripted.POLICIES))
    p.add_argument("--episodes", type=int, default=4,
                   help="plain: episodes attempted; inject: episodes stored (target)")
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="*", default=None,
                   help="explicit env seeds (plain mode; overrides --seed0/--episodes)")
    p.add_argument("--tag", default="", help="store suffix: <policy>_<tag>")
    p.add_argument("--inject", action="store_true",
                   help="generate injected-error + scripted Retry recovery episodes")
    p.add_argument("--max-attempts", type=int, default=0,
                   help="inject mode: cap attempts (default max(4*episodes, episodes+10))")
    p.add_argument("--cameras", nargs="+",
                   default=["head", "front", "external", "left_wrist", "right_wrist"])
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=0, help="optional cap (for smoke runs)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--exclude-official", action=argparse.BooleanOptionalAction, default=True,
                   help="skip official challenge evaluation seeds 1000-1049 (default: on)")
    p.add_argument("--full-reward-only", action=argparse.BooleanOptionalAction, default=True,
                   help="store only full tp plus zero self-collision/slip (default: on)")
    a = p.parse_args()

    from roboeval.challenge import spec
    from roboeval.challenge.submission import CameraSpec, Interface, make_env

    iface = Interface(
        absolute=False,
        ee=True,
        control_frequency=spec.CONTROL_FREQUENCY,
        proprioception=True,
        cameras=tuple(
            CameraSpec(name=c, resolution=(a.resolution, a.resolution), rgb=True, depth=False)
            for c in a.cameras
        ),
    )
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    mode = "inject" if a.inject else "plain"
    for policy in a.policies:
        family = scripted.family(policy)
        variation = spec.VARIATIONS[0]
        store_name = f"{policy}_{a.tag}" if a.tag else policy
        store_dir = a.out / store_name
        if store_dir.exists():
            if not a.overwrite:
                print(f"{policy}: {store_dir} exists; skipping (use --overwrite)")
                continue
            shutil.rmtree(store_dir)
        writer_dir = a.out / (store_name + ".partial")
        if writer_dir.exists():
            shutil.rmtree(writer_dir)
        max_steps = spec.max_steps(family, spec.CONTROL_FREQUENCY)
        if a.max_steps > 0:
            max_steps = min(max_steps, a.max_steps)
        env = make_env(family, variation, iface)
        writer = StoreWriter(
            writer_dir,
            cameras=a.cameras,
            fps=spec.CONTROL_FREQUENCY,
            info={"source": "scripted", "policy": policy, "family": family,
                  "variation": variation, "resolution": a.resolution,
                  "mode": mode, "tag": a.tag},
        )
        t0 = time.time()
        n_ok = 0          # accepted and stored
        n_attempts = 0
        n_skipped = 0
        seed_gen = _seed_iter(a.seed0, a.exclude_official)
        max_attempts = a.episodes if not a.inject else (
            a.max_attempts if a.max_attempts > 0 else max(4 * a.episodes, a.episodes + 10)
        )
        if not a.inject:
            seeds = list(a.seeds) if a.seeds else [next(seed_gen) for _ in range(a.episodes)]
        else:
            from roboeval_sol.sim import inject
            from roboeval_sol.sim.recovery import RETRY_LEFT

        while True:
            if not a.inject and n_attempts >= len(seeds):
                break
            if a.inject and (n_ok >= a.episodes or n_attempts >= max_attempts):
                break
            seed = seeds[n_attempts] if not a.inject else next(seed_gen)
            n_attempts += 1
            origin = "inject" if a.inject else "plain"
            branch_t = 0
            inject_spec = None
            inject_result = None
            if a.inject:
                inject_spec = inject.draw(family, int(seed) * 16)
                if inject_spec is None:
                    print(f"{policy} seed={seed} inject: no error spec for {family}", flush=True)
                    n_skipped += 1
                    continue
                job = {"family": family, "variation": variation, "seed": int(seed),
                       "repeat": 0, "inject": inject_spec}
                pre, res_info = inject.make_prefix(
                    env, job, policy, max_steps, RETRY_LEFT[family], _ee_state)
                if pre is None:
                    print(f"{policy} seed={seed} inject skip: {res_info}", flush=True)
                    n_skipped += 1
                    continue
                inject_result = res_info
                branch_t = len(pre)
                # fresh env + replay prefix unrecorded
                obs, info = env.reset(seed=int(seed))
                replay_bad = False
                for act in pre:
                    obs, _, term, trunc, info = env.step(np.asarray(act, np.float32))
                    if env.success or term or trunc:
                        replay_bad = True
                        break
                if replay_bad:
                    print(f"{policy} seed={seed} inject skip: prefix replay ended early", flush=True)
                    n_skipped += 1
                    continue
                ctl, params = scripted.make(policy, seed=int(seed) * 16,
                                            randomize=True, retry=True)
                t = branch_t
            else:
                obs, info = env.reset(seed=int(seed))
                ctl, params = scripted.make(policy, seed=int(seed) * 16, randomize=True)
                t = 0
            states, grippers, actions = [], [], []
            images = {c: [] for c in a.cameras}
            termination = "budget"
            info_final = info
            while t < max_steps:
                for c in a.cameras:
                    images[c].append(encode_jpeg(_capture(obs, c), a.jpeg_quality))
                states.append(np.asarray(obs["proprioception"], np.float32))
                grippers.append(np.asarray(obs["proprioception_grippers"], np.float32))
                action = np.asarray(ctl(env, t), dtype=np.float32)
                if not np.isfinite(action).all():
                    raise RuntimeError(f"non-finite scripted action {policy} seed {seed} step {t}")
                action[12:14] = (action[12:14] > 0.5).astype(np.float32)
                actions.append(action.copy())
                obs, _, terminated, truncated, info_final = env.step(action)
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
            if not states or not actions:
                n_skipped += 1
                continue
            if not _accepted(success, metrics, a.full_reward_only):
                print(f"{policy} seed={seed} {origin} skip: success={success} "
                      f"tp={metrics.get('tp')} scc={metrics.get('scc')} sc={metrics.get('sc')}",
                      flush=True)
                n_skipped += 1
                continue
            writer.add_episode(
                {
                    "state": np.stack(states).astype(np.float32),
                    "state_gripper": np.stack(grippers).astype(np.float32),
                    "actions": np.stack(actions).astype(np.float32),
                },
                images,
                {
                    "family": family,
                    "variation": variation,
                    "source": "scripted",
                    "origin": origin,
                    "scenario": origin,
                    "policy": policy,
                    "seed": int(seed),
                    "success": bool(success),
                    "termination": termination,
                    "steps": int(t),
                    "metrics": metrics,
                    "params": params,
                    **({"inject": inject_spec, "inject_result": inject_result,
                        "branch_t": int(branch_t), "t0": int(branch_t)} if a.inject else {}),
                },
            )
            n_ok += 1
            print(
                f"{policy} [{mode}] ep {n_ok}/{a.episodes} attempt={n_attempts} seed={seed} "
                f"{termination} steps={t}/{max_steps} "
                f"tp={info_final.get('subtask_progress')}",
                flush=True,
            )
        writer.close()
        env.close()
        writer_dir.rename(store_dir)
        summary[policy] = {
            "episodes": a.episodes, "stored": n_ok, "attempts": n_attempts,
            "skipped": n_skipped, "success": n_ok,
            "seconds": round(time.time() - t0, 1), "store": str(store_dir),
            "mode": mode, "tag": a.tag, "seed0": a.seed0,
        }
        print(f"{policy} [{mode}]: stored {n_ok}/{a.episodes} "
              f"(attempts={n_attempts}, skipped={n_skipped}), "
              f"store={store_dir} ({summary[policy]['seconds']}s)", flush=True)
    summary_path = a.out / (f"summary_{a.tag}.json" if a.tag else "summary.json")
    summary_path.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
