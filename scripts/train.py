#!/usr/bin/env python3
"""Train `smolvla_roboeval` with RECAP on scripted stores + policy rollouts.

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train.py \
        --run runs/my_run \
        --scripted-stores data/stores/scripted \
        --rollout-dir runs/my_run/rollouts \
        --steps 10000 --batch-size 16 --device cuda:0

The loop is continuous: every ``--refresh-every`` steps it checks
``<rollout-dir>/*/DONE`` for new completed rollout stores, recomputes GAE
advantages over the rollout pool, rebuilds the weighted dataset/loader and
continues training without restarting. Checkpoints are saved to
``<run>/policies/step_XXXXXX/`` and ``<run>/policies/LATEST`` points at the
newest one for ``scripts/serve_policy.py`` (parallel inference).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.advantages import compute_advantages  # noqa: E402
from roboeval_sol.data.dataset import (  # noqa: E402
    DEFAULT_CAMERA_MAP,
    RoboEvalDataset,
    SamplingConfig,
    StoreSource,
)
from roboeval_sol.data.normalize import NormStats, compute_norm_stats  # noqa: E402
from roboeval_sol.data.store import StoreReader, list_stores  # noqa: E402
from roboeval_sol.ops.config import flat_params  # noqa: E402
from roboeval_sol.ops.tracking import Tracker  # noqa: E402
from roboeval_sol.rl import RECAPAlgorithm, RECAPConfig  # noqa: E402
from roboeval_sol.training.collate import (  # noqa: E402
    collate_items,
    image_hw_from_stores,
    latest_checkpoint,
    load_policy_and_stats,
    make_policy_config,
    publish_latest,
    save_checkpoint,
)


def _count_frames(paths: list[Path]) -> int:
    n = 0
    for root in list_stores(paths):
        r = StoreReader(root, load_arrays=False)
        n += len(r)
    return n


def _completed_rounds(rollout_dir: Path) -> list[Path]:
    if not rollout_dir.exists():
        return []
    return sorted(p.parent for p in rollout_dir.glob("*/DONE"))


def _rollout_metrics(rounds: list[Path]) -> dict[str, float]:
    """Aggregate summary.json over completed rollout rounds into flat metrics."""
    from collections import defaultdict

    by: dict[str, list[dict]] = defaultdict(list)
    for r in rounds:
        p = r / "summary.json"
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        for ep in data.get("episodes", []):
            by[str(ep.get("family", "unknown"))].append(ep)
    out: dict[str, float] = {}
    all_eps = [e for eps in by.values() for e in eps]
    for fam, eps in by.items():
        n = len(eps)
        out[f"rollout/{fam}/success"] = sum(bool(e.get("success")) for e in eps) / n
        out[f"rollout/{fam}/score"] = sum(float(e.get("score", 0.0) or 0.0) for e in eps) / n
    if all_eps:
        out["rollout/all/success"] = sum(bool(e.get("success")) for e in all_eps) / len(all_eps)
        out["rollout/all/score"] = sum(
            float(e.get("score", 0.0) or 0.0) for e in all_eps
        ) / len(all_eps)
        out["rollout/episodes"] = float(len(all_eps))
    return out


def _round_signature(rounds: list[Path]) -> tuple:
    return tuple((str(p), (p / "DONE").stat().st_mtime_ns) for p in rounds)


def _make_iterator(dataset: RoboEvalDataset, batch_size: int, num_workers: int, seed: int):
    if len(dataset) < batch_size:
        raise ValueError(f"Dataset has {len(dataset)} frames but batch_size={batch_size}.")
    gen = torch.Generator()
    gen.manual_seed(seed)
    sampler = WeightedRandomSampler(
        torch.as_tensor(dataset.weights, dtype=torch.float64),
        num_samples=len(dataset),
        replacement=True,
        generator=gen,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_items,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    return loader


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def _build_dataset(
    *,
    scripted_paths: list[Path],
    rollout_paths: list[Path],
    camera_map,
    norm_stats: NormStats,
    action_horizon: int,
    scripted_weight: float,
    rollout_weight: float,
) -> RoboEvalDataset:
    sources: list[StoreSource] = []
    if scripted_paths:
        n = _count_frames(scripted_paths)
        sources.append(StoreSource(
            paths=tuple(str(p) for p in scripted_paths),
            name="scripted",
            fixed_advantage=1.0,
            share=1.0,
            weight_scale=max(float(n), 1.0) * scripted_weight,
        ))
    if rollout_paths:
        n = _count_frames(rollout_paths)
        sources.append(StoreSource(
            paths=tuple(str(p) for p in rollout_paths),
            name="rollouts",
            prioritized=True,
            share=1.0,
            weight_scale=max(float(n), 1.0) * rollout_weight,
        ))
    if not sources:
        raise ValueError("No scripted or rollout stores available.")
    return RoboEvalDataset(
        sources=sources,
        action_horizon=action_horizon,
        camera_map=camera_map,
        norm_stats=norm_stats,
        sampling=SamplingConfig(task_balance_power=0.5),
        use_value_targets=True,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--scripted-stores", nargs="*", type=Path, default=[Path("data/stores/scripted")])
    p.add_argument("--rollout-dir", type=Path, default=None,
                   help="completed rollout stores <dir>/*/DONE (default: <run>/rollouts)")
    p.add_argument("--norm-stats", type=Path, default=None,
                   help="norm_stats.json (default: <run>/norm_stats.json, computed if missing)")
    p.add_argument("--steps", type=int, default=1000, help="total optimizer steps")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-10)
    p.add_argument("--max-grad-norm", type=float, default=10.0)
    p.add_argument("--awr-weighting", action="store_true",
                   help="optional ablation: weight the actor loss by exp(A/beta)")
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--max-weight", type=float, default=20.0)
    p.add_argument("--scripted-weight", type=float, default=1.0)
    p.add_argument("--rollout-weight", type=float, default=1.0)
    p.add_argument("--load-vlm-weights", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--refresh-every", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--config-snapshot", type=Path, default=None,
                   help="resolved config TOML to log as MLflow params")
    p.add_argument("--manifest", type=Path, default=None,
                   help="run manifest.json to log as an MLflow artifact")
    p.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", ""))
    p.add_argument("--mlflow-artifact-root", default=os.environ.get("MLFLOW_ARTIFACT_ROOT", ""))
    p.add_argument("--mlflow-experiment", default=os.environ.get("RBE_MLFLOW_EXPERIMENT", "roboeval"))
    p.add_argument("--no-tracking", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("train")
    args.run.mkdir(parents=True, exist_ok=True)
    rollout_dir = args.rollout_dir or (args.run / "rollouts")
    rollout_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.run / "train_metrics.jsonl"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    tracker = Tracker(
        args.run,
        enabled=not args.no_tracking,
        backend_uri=args.mlflow_uri,
        artifact_root=args.mlflow_artifact_root,
        experiment=args.mlflow_experiment,
    )
    tracker.start(tags={"role": "trainer", "run_name": args.run.name})
    params: dict[str, str] = {}
    if args.config_snapshot is not None and args.config_snapshot.exists():
        import tomllib

        try:
            with args.config_snapshot.open("rb") as f:
                params.update(flat_params(tomllib.load(f)))
        except Exception as e:  # noqa: BLE001
            log.warning("could not read config snapshot %s: %s", args.config_snapshot, e)
    else:
        params.update(flat_params({"args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        }}))
    tracker.log_params(params)
    if args.manifest is not None:
        tracker.log_artifact(args.manifest)

    # discover stores
    scripted_roots = list_stores(args.scripted_stores)
    rounds = _completed_rounds(rollout_dir)
    all_data_stores = scripted_roots + rounds
    if not all_data_stores:
        raise SystemExit(
            f"No scripted stores under {args.scripted_stores} and no completed rollout rounds under {rollout_dir}. "
            "Run scripts/generate_scripted_data.py first."
        )

    # checkpoint / resume
    ckpt_before = latest_checkpoint(args.run) if args.resume else None
    start_step = 0
    if ckpt_before is not None:
        policy, norm_stats = load_policy_and_stats(ckpt_before, device=str(device))
        step_file = ckpt_before / "STEP"
        if step_file.exists():
            start_step = int(step_file.read_text().strip())
        else:
            try:
                start_step = int(ckpt_before.name.split("_")[-1])
            except ValueError:
                start_step = 0
        config = policy.config
        camera_map = tuple((mk, cam) for mk, cam in DEFAULT_CAMERA_MAP if mk in config.image_keys)
        log.info("resuming from %s at step %d", ckpt_before, start_step)
    else:
        norm_path = args.norm_stats or (args.run / "norm_stats.json")
        if norm_path.exists():
            norm_stats = NormStats.load(norm_path)
        else:
            log.info("computing norm stats from %s", [str(p) for p in scripted_roots or all_data_stores])
            norm_stats = compute_norm_stats(scripted_roots or all_data_stores)
            norm_stats.save(norm_path)
        hw = image_hw_from_stores(scripted_roots or all_data_stores)
        model_keys = [mk for mk, cam in DEFAULT_CAMERA_MAP
                      if any(cam in StoreReader(r, load_arrays=False).cameras for r in all_data_stores)]
        config = make_policy_config(
            model_keys,
            hw,
            device=str(device),
            load_vlm_weights=args.load_vlm_weights,
        )
        from roboeval_sol.policies.smolvla_roboeval import SmolVLARoboEvalPolicy

        policy = SmolVLARoboEvalPolicy(config).to(device)
        camera_map = tuple((mk, cam) for mk, cam in DEFAULT_CAMERA_MAP if mk in model_keys)
    policy.train()

    algo_cfg = RECAPConfig(
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        beta=args.beta,
        max_weight=args.max_weight,
        use_awr_weighting=args.awr_weighting,
        critic_loss_coef=0.0,
    )
    algo = RECAPAlgorithm(policy, algo_cfg)
    algo.optimization_step = start_step

    def refresh(rounds_now: list[Path], tag: str, step: int = 0) -> tuple[RoboEvalDataset, object]:
        if rounds_now:
            compute_advantages(rounds_now)
        dataset = _build_dataset(
            scripted_paths=scripted_roots,
            rollout_paths=rounds_now,
            camera_map=camera_map,
            norm_stats=norm_stats,
            action_horizon=config.chunk_size,
            scripted_weight=args.scripted_weight,
            rollout_weight=args.rollout_weight,
        )
        loader = _make_iterator(dataset, args.batch_size, args.num_workers, args.seed + start_step)
        # infinite batch iterator
        def gen():
            while True:
                for batch in loader:
                    yield batch
        log.info(
            "%s: dataset %d frames (%d stores, %d rounds), cameras=%s",
            tag, len(dataset), len(scripted_roots) + len(rounds_now), len(rounds_now),
            [mk for mk, _ in dataset.camera_map],
        )
        tracker.log_metrics(
            {
                "data/frames": len(dataset),
                "data/stores": len(scripted_roots) + len(rounds_now),
                "data/rounds": len(rounds_now),
            },
            step=step,
        )
        if rounds_now:
            tracker.log_metrics(_rollout_metrics(rounds_now), step=step)
        return dataset, gen()

    stop_event = threading.Event()

    def _handle_stop(signum, _frame):
        log.info("received signal %s; finishing current step then checkpointing", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    try:
        main_rounds = rounds
        dataset, batch_iter = refresh(main_rounds, "data", step=start_step)
        sig = _round_signature(main_rounds)
        # make an initial checkpoint so a parallel collector can start immediately
        last_saved_step = start_step
        if ckpt_before is None:
            ckpt0 = save_checkpoint(policy, norm_stats, args.run / "policies" / "step_000000", step=0)
            publish_latest(args.run, ckpt0)
            log.info("saved initial checkpoint %s", ckpt0)
            last_saved_step = 0

        t0 = time.time()
        step_done = start_step
        for step_idx in range(start_step, args.steps):
            if stop_event.is_set():
                log.info("stop requested at step %d", step_idx)
                break
            if args.refresh_every > 0 and step_idx > start_step and (step_idx - start_step) % args.refresh_every == 0:
                rounds_now = _completed_rounds(rollout_dir)
                new_sig = _round_signature(rounds_now)
                if new_sig != sig:
                    main_rounds = rounds_now
                    sig = new_sig
                    dataset, batch_iter = refresh(main_rounds, f"refresh@{step_idx}", step=step_idx)
            batch = next(batch_iter)
            batch = _to_device(batch, device)
            stats = algo.update(iter([batch]))
            step = step_idx + 1
            step_done = step
            if args.log_every > 0 and (step % args.log_every == 0 or step == args.steps):
                losses = stats.losses
                line = {
                    "step": step,
                    "time": round(time.time() - t0, 1),
                    **{k: round(float(v), 6) for k, v in losses.items()},
                    "grad_norm": round(float(stats.grad_norms.get("actor", 0.0)), 4),
                }
                print(json.dumps(line), flush=True)
                with metrics_path.open("a") as f:
                    f.write(json.dumps(line) + "\n")
                tracker.log_metrics(
                    {f"train/{k}": float(v) for k, v in losses.items()}
                    | {"train/grad_norm": float(stats.grad_norms.get("actor", 0.0))},
                    step=step,
                )
            if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
                ckpt = save_checkpoint(
                    policy, norm_stats, args.run / "policies" / f"step_{step:06d}", step=step
                )
                publish_latest(args.run, ckpt)
                last_saved_step = step
                log.info("saved checkpoint %s", ckpt)
        if step_done > 0 and step_done != last_saved_step:
            ckpt = save_checkpoint(
                policy, norm_stats, args.run / "policies" / f"step_{step_done:06d}", step=step_done
            )
            publish_latest(args.run, ckpt)
            log.info("saved final checkpoint %s", ckpt)
        log.info("done: %d steps in %.1fs", step_done, time.time() - t0)
        return 0
    finally:
        tracker.end()


if __name__ == "__main__":
    raise SystemExit(main())
