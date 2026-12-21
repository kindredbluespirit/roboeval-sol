#!/usr/bin/env python3
"""Generate scripted demonstrations into rbe stores (run in the simulator venv).

    MUJOCO_GL=egl .venv-sim/bin/python scripts/generate_scripted_data.py \
        --out data/stores/scripted --policies liftpot pickbook --episodes 5 \
        --cameras head front external left_wrist right_wrist --resolution 256

Each policy writes its own store under ``<out>/<policy>/`` with arrays
``state`` [T,36], ``state_gripper`` [T,2], ``actions`` [T,14] (env ee-deltas)
and JPEG frames per camera. Episodes are marked ``source="scripted"`` and
BC-only (fixed advantage +1.0 in training).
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


def _metrics(family: str, info: dict, steps: int, hz: int) -> dict:
    try:
        from roboeval.challenge import results as res

        raw = res.to_jsonable(info)
        return res.episode_metrics(raw, steps, hz)
    except Exception:
        return {}


def _num(info: dict, key: str, default: float = 0.0) -> float:
    v = info.get(key, default)
    if isinstance(v, dict):
        return float(np.mean(list(v.values()))) if v else default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policies", nargs="+", default=list(scripted.POLICIES))
    p.add_argument("--episodes", type=int, default=4, help="episodes per policy")
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--cameras", nargs="+",
                   default=["head", "front", "external", "left_wrist", "right_wrist"])
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=0, help="optional cap (for smoke runs)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--jpeg-quality", type=int, default=95)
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
    for policy in a.policies:
        family = scripted.family(policy)
        variation = spec.VARIATIONS[0]
        store_dir = a.out / policy
        if store_dir.exists():
            if not a.overwrite:
                print(f"{policy}: {store_dir} exists; skipping (use --overwrite)")
                continue
            shutil.rmtree(store_dir)
        max_steps = spec.max_steps(family, spec.CONTROL_FREQUENCY)
        if a.max_steps > 0:
            max_steps = min(max_steps, a.max_steps)
        env = make_env(family, variation, iface)
        writer = StoreWriter(
            store_dir,
            cameras=a.cameras,
            fps=spec.CONTROL_FREQUENCY,
            info={"source": "scripted", "policy": policy, "family": family,
                  "variation": variation, "resolution": a.resolution},
        )
        t0 = time.time()
        n_ok = 0
        for k in range(a.episodes):
            seed = a.seed0 + k
            obs, info = env.reset(seed=seed)
            ctl, params = scripted.make(policy, seed=seed * 16, randomize=True)
            states, grippers, actions = [], [], []
            images = {c: [] for c in a.cameras}
            termination = "budget"
            t = 0
            info_final = info
            while t < max_steps:
                for c in a.cameras:
                    img = np.asarray(obs[f"rgb_{c}"])
                    if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
                        img = np.transpose(img, (1, 2, 0))
                    images[c].append(encode_jpeg(img, a.jpeg_quality))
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
            n_ok += int(success)
            metrics = _metrics(family, info_final, t, spec.CONTROL_FREQUENCY)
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
                    "policy": policy,
                    "seed": int(seed),
                    "success": bool(success),
                    "termination": termination,
                    "steps": int(t),
                    "metrics": metrics,
                    "params": params,
                },
            )
            print(
                f"{policy} ep {k + 1}/{a.episodes} seed={seed} {termination} "
                f"steps={t}/{max_steps} tp={info_final.get('subtask_progress')}",
                flush=True,
            )
        writer.close()
        env.close()
        summary[policy] = {"episodes": a.episodes, "success": n_ok,
                           "seconds": round(time.time() - t0, 1), "store": str(store_dir)}
        print(f"{policy}: {n_ok}/{a.episodes} success, store={store_dir} ({summary[policy]['seconds']}s)", flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
