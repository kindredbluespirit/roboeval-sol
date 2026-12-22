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

import os
import argparse
import json
import logging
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


def _round_signature(rounds: list[Path]) -> tuple:
    return tuple((str(p), (p / "DONE").stat().st_mtime_ns) for p in rounds)


def _rollout_first_steps_path(run_dir: Path) -> Path:
    return run_dir / "rollout_first_step.json"


def _rollout_rounds_and_decays(
    run_dir: Path,
    rollout_dir: Path,
    step: int,
    *,
    window: int,
    decay: float,
    decay_steps: int,
) -> tuple[list[Path], dict[str, float]]:
    """Newest `window` completed rounds and their age-decay sample shares."""
    rounds = _completed_rounds(rollout_dir)
    if window > 0:
        rounds = rounds[-window:]
    state_path = _rollout_first_steps_path(run_dir)
    state: dict = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except (OSError, json.JSONDecodeError):
            state = {}
    first = state.setdefault("first_step", {})
    changed = False
    for p in rounds:
        if p.name not in first:
            first[p.name] = int(step)
            changed = True
    if changed:
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
        tmp.replace(state_path)
    decays: dict[str, float] = {}
    for p in rounds:
        if decay_steps > 0 and 0.0 < decay < 1.0:
            age = max(int(step) - int(first[p.name]), 0)
            decays[p.name] = float(decay) ** (age / float(decay_steps))
        else:
            decays[p.name] = 1.0
    return rounds, decays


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
    rollout_decays: dict[str, float] | None = None,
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
            force_advantage_active=True,
        ))
    if rollout_paths:
        decays = rollout_decays or {}
        for p in rollout_paths:
            n = _count_frames([p])
            sources.append(StoreSource(
                paths=(str(p),),
                name=f"rollouts_{p.name}",
                prioritized=True,
                share=1.0,
                weight_scale=max(float(n), 1.0)
                * rollout_weight
                * float(decays.get(p.name, 1.0)),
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
    p.add_argument("--bc-only", action="store_true",
                   help="train only on scripted stores; never load or refresh rollout stores")
    p.add_argument("--rollout-window", type=int, default=6,
                   help="keep only the newest N completed rollout rounds (0 = all)")
    p.add_argument("--rollout-decay", type=float, default=0.8,
                   help="per-decay-steps sampling-share multiplier for older rollout rounds")
    p.add_argument("--rollout-decay-steps", type=int, default=1000,
                   help="optimizer steps between rollout-share decay steps")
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
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--decay-steps", type=int, default=30000,
                   help="cosine decay horizon in absolute optimizer steps (0 disables schedule)")
    p.add_argument("--min-lr", type=float, default=2.5e-6)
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
    p.add_argument("--resume-from", type=Path, default=None,
                   help="explicit checkpoint directory to resume from (overrides --resume)")
    p.add_argument("--config-snapshot", type=Path, default=None,
                   help="resolved config TOML to log as tracking params")
    p.add_argument("--manifest", type=Path, default=None,
                   help="run manifest.json to log as a tracking artifact")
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

    # discover stores
    scripted_roots = list_stores(args.scripted_stores)
    rounds = [] if args.bc_only else _completed_rounds(rollout_dir)
    all_data_stores = scripted_roots + rounds
    if not all_data_stores:
        raise SystemExit(
            f"No scripted stores under {args.scripted_stores} and no completed rollout rounds under {rollout_dir}. "
            "Run scripts/generate_scripted_data.py first."
        )

    # checkpoint / resume
    if args.resume_from is not None:
        ckpt_before = args.resume_from
        if not (ckpt_before / "config.json").exists():
            raise SystemExit(f"--resume-from checkpoint has no config.json: {ckpt_before}")
    else:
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
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        warmup_steps=args.warmup_steps,
        decay_steps=args.decay_steps,
        min_lr=args.min_lr,
        beta=args.beta,
        max_weight=args.max_weight,
        use_awr_weighting=args.awr_weighting,
        critic_loss_coef=0.0,
    )
    algo = RECAPAlgorithm(policy, algo_cfg)
    algo.optimization_step = start_step

    # Optional experiment tracking: off by default so legacy scripted runs are
    # unchanged; enabled by an explicit --mlflow-uri/MLFLOW_TRACKING_URI or
    # RBE_TRACKING=1 (which falls back to the local SQLite store).
    tracking_enabled = (not args.no_tracking) and (
        bool(args.mlflow_uri)
        or bool(os.environ.get("MLFLOW_TRACKING_URI"))
        or os.environ.get("RBE_TRACKING", "").strip().lower() in ("1", "true", "yes", "on")
    )
    if tracking_enabled and not args.mlflow_uri:
        args.mlflow_uri = f"sqlite:///{ROOT / 'var' / 'mlflow' / 'mlflow.db'}"
    if tracking_enabled and not args.mlflow_artifact_root and not os.environ.get("MLFLOW_ARTIFACT_ROOT"):
        args.mlflow_artifact_root = str(ROOT / "var" / "mlflow" / "artifacts")
    tracker = Tracker(
        args.run,
        enabled=tracking_enabled,
        backend_uri=args.mlflow_uri,
        artifact_root=args.mlflow_artifact_root,
        experiment=args.mlflow_experiment,
    )
    tracker.start(tags={
        "role": "trainer",
        "run_name": args.run.name,
        "bc_only": str(bool(args.bc_only)),
        "resume_from": str(args.resume_from or ""),
    })
    params: dict[str, str] = {}
    if args.config_snapshot is not None and args.config_snapshot.exists():
        try:
            import tomllib

            with args.config_snapshot.open("rb") as f:
                params.update(flat_params(tomllib.load(f)))
        except Exception as e:  # noqa: BLE001
            log.warning("could not read config snapshot %s: %s", args.config_snapshot, e)
    if not params:
        params.update(flat_params({"args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        }}))
    params.update({
        "progress.start_step": str(start_step),
        "progress.target_step": str(args.steps),
        "progress.new_steps_planned": str(max(args.steps - start_step, 0)),
    })
    tracker.log_params(params)
    if args.manifest is not None:
        tracker.log_artifact(args.manifest)

    def refresh(step_now: int, tag: str) -> tuple[RoboEvalDataset, object]:
        if args.bc_only:
            rounds_now: list[Path] = []
            decays_now: dict[str, float] = {}
        else:
            rounds_now, decays_now = _rollout_rounds_and_decays(
                args.run,
                rollout_dir,
                step_now,
                window=args.rollout_window,
                decay=args.rollout_decay,
                decay_steps=args.rollout_decay_steps,
            )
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
            rollout_decays=decays_now,
        )
        loader = _make_iterator(dataset, args.batch_size, args.num_workers, args.seed + start_step)
        # infinite batch iterator
        def gen():
            while True:
                for batch in loader:
                    yield batch
        mix = []
        if scripted_roots:
            mix.append(f"scripted={_count_frames(scripted_roots)}f")
        if args.bc_only:
            mix.append("rollouts=off(bc-only)")
        else:
            for p in rounds_now:
                mix.append(f"{p.name}={_count_frames([p])}f x{decays_now.get(p.name, 1.0):.2f}")
        msg = (
            f"[data] {tag}: dataset {len(dataset)} frames "
            f"({len(scripted_roots)} scripted stores, {len(rounds_now)} rollout rounds), "
            f"cameras={[mk for mk, _ in dataset.camera_map]}, mix: {', '.join(mix) or 'none'}"
        )
        log.info("%s", msg)
        print(msg, flush=True)
        tracker.log_metrics(
            {
                "data/frames": len(dataset),
                "data/stores": len(scripted_roots) + len(rounds_now),
                "data/rounds": len(rounds_now),
            },
            step=step_now,
        )
        return dataset, gen()

    stop_event = threading.Event()

    def _handle_stop(_signum, _frame):
        # Signal handlers must stay minimal; the loop logs and checkpoints.
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    try:
        if args.bc_only:
            print("[train] BC-only mode: scripted stores only; rollout refresh disabled", flush=True)
        dataset, batch_iter = refresh(start_step, "data")
        sig = _round_signature([] if args.bc_only else _completed_rounds(rollout_dir))
        # make an initial checkpoint so a parallel collector can start immediately
        last_saved_step = start_step
        if ckpt_before is None:
            ckpt0 = save_checkpoint(policy, norm_stats, args.run / "policies" / "step_000000", step=0)
            publish_latest(args.run, ckpt0)
            log.info("saved initial checkpoint %s", ckpt0)
            last_saved_step = 0

        if start_step >= args.steps:
            print(
                f"[train] start_step={start_step} >= --steps={args.steps}: nothing to do",
                flush=True,
            )
        t0 = time.time()
        last_log_step = start_step
        step_done = start_step
        for step_idx in range(start_step, args.steps):
            if stop_event.is_set():
                log.info("stop requested at step %d", step_idx)
                break
            if (
                not args.bc_only
                and args.refresh_every > 0
                and step_idx > start_step
                and (step_idx - start_step) % args.refresh_every == 0
            ):
                rounds_now = _completed_rounds(rollout_dir)
                new_sig = _round_signature(rounds_now)
                if new_sig != sig:
                    sig = new_sig
                    dataset, batch_iter = refresh(step_idx, f"refresh@{step_idx}")
            batch = next(batch_iter)
            batch = _to_device(batch, device)
            stats = algo.update(iter([batch]))
            step = step_idx + 1
            step_done = step
            if args.log_every > 0 and (step % args.log_every == 0 or step == args.steps):
                elapsed = time.time() - t0
                losses = stats.losses
                new_steps = step - start_step
                rate = round(new_steps / max(elapsed, 1e-9), 4)
                line = {
                    "step": step,
                    "new_steps": new_steps,
                    "start_step": start_step,
                    "time": round(elapsed, 1),
                    **{k: round(float(v), 6) for k, v in losses.items()},
                    "grad_norm": round(float(stats.grad_norms.get("actor", 0.0)), 4),
                    "steps_per_s": rate,
                }
                print(json.dumps(line), flush=True)
                with metrics_path.open("a") as f:
                    f.write(json.dumps(line) + "\n")
                tracker.log_metrics(
                    {f"train/{k}": float(v) for k, v in losses.items()}
                    | {
                        "train/grad_norm": float(stats.grad_norms.get("actor", 0.0)),
                        "train/steps_per_s": float(rate),
                        "progress/new_steps": float(new_steps),
                    },
                    step=step,
                )
                last_log_step = step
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
