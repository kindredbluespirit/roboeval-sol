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
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import torch
import torch.distributed as dist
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
from roboeval_sol.ops.provenance import git_info, write_manifest  # noqa: E402
from roboeval_sol.ops.tracking import Tracker, tracking_enabled_from_env  # noqa: E402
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


class _DDPPolicy(torch.nn.parallel.DistributedDataParallel):
    """DDP wrapper that forwards unknown attribute lookups to the wrapped policy.

    DDP only intercepts ``forward``; our trainer/algorithm also call policy
    methods/attributes (``get_optim_params``, ``save_pretrained``, ``config``,
    ``update_value_target``) and those must resolve on the underlying policy.
    """

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules", {})
            module = modules.get("module") if isinstance(modules, dict) else None
            if module is not None:
                return getattr(module, name)
            raise


def _count_frames(paths: list[Path], *, success_only: bool = False) -> int:
    n = 0
    for root in list_stores(paths):
        r = StoreReader(root, load_arrays=False)
        if success_only:
            n += sum(int(e["length"]) for e in r.episodes if e.get("success", False))
        else:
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


def _scripted_first_steps_path(run_dir: Path) -> Path:
    return run_dir / "scripted_first_step.json"


def _store_signature(paths: list[Path]) -> tuple:
    return tuple(
        (str(r), (r / "meta.json").stat().st_mtime_ns)
        for r in list_stores(paths)
        if (r / "meta.json").exists()
    )


def _scripted_roots_and_decays(
    run_dir: Path,
    scripted_store_paths: list[Path],
    step: int,
    *,
    decay: float,
    decay_steps: int,
) -> tuple[list[Path], dict[str, float]]:
    """All current scripted store roots and their age-decay sample shares."""
    roots = list_stores(scripted_store_paths)
    state_path = _scripted_first_steps_path(run_dir)
    state: dict = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except (OSError, json.JSONDecodeError):
            state = {}
    first = state.setdefault("first_step", {})
    changed = False
    for root in roots:
        key = root.name
        if key not in first:
            first[key] = int(step)
            changed = True
    if changed:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
        tmp.replace(state_path)
    decays: dict[str, float] = {}
    for root in roots:
        if decay_steps > 0 and 0.0 < decay < 1.0:
            age = max(int(step) - int(first[root.name]), 0)
            decays[root.name] = float(decay) ** (age / float(decay_steps))
        else:
            decays[root.name] = 1.0
    return roots, decays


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
        state_path.parent.mkdir(parents=True, exist_ok=True)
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


def _make_iterator(
    dataset: RoboEvalDataset,
    batch_size: int,
    num_workers: int,
    seed: int,
    *,
    rank: int = 0,
    world_size: int = 1,
):
    if len(dataset) < batch_size:
        raise ValueError(f"Dataset has {len(dataset)} frames but batch_size={batch_size}.")
    gen = torch.Generator()
    # Each data-parallel rank samples from the same weighted distribution with
    # an independent seed (so ranks see different minibatches).
    gen.manual_seed(seed + 1000003 * rank)
    num_samples = len(dataset) if world_size <= 1 else max(batch_size, len(dataset) // world_size)
    sampler = WeightedRandomSampler(
        torch.as_tensor(dataset.weights, dtype=torch.float64),
        num_samples=num_samples,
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
    rollout_success_only: bool = False,
    scripted_force_active: bool = False,
    scripted_decays: dict[str, float] | None = None,
    recovery_paths: list[Path] | None = None,
    recovery_weight: float = 1.0,
    recovery_advantage: float = -1.0,
) -> RoboEvalDataset:
    sources: list[StoreSource] = []
    if scripted_paths:
        decays = scripted_decays or {}
        for root in scripted_paths:
            n = _count_frames([root])
            if n <= 0:
                continue
            sources.append(StoreSource(
                paths=(str(root),),
                name=f"scripted_{root.name}",
                fixed_advantage=1.0,
                share=1.0,
                weight_scale=max(float(n), 1.0)
                * scripted_weight
                * float(decays.get(root.name, 1.0)),
                # Ilia-style RECAP trains the neutral branch via stochastic neutral masking;
                # force-active is kept only as a legacy/ablation option.
                force_advantage_active=scripted_force_active,
            ))
    for root in recovery_paths or []:
        n = _count_frames([root])
        if n <= 0:
            continue
        sources.append(StoreSource(
            paths=(str(root),),
            name=f"recovery_{root.name}",
            # Recovery/retry data is trained as the neutral (unconditional) branch so it
            # does not conflict with normal demo labels on the active branch at inference.
            fixed_advantage=float(recovery_advantage),
            share=1.0,
            weight_scale=max(float(n), 1.0) * recovery_weight,
            force_advantage_active=bool(recovery_advantage >= 0.0),
        ))
    if rollout_paths:
        decays = rollout_decays or {}
        for p in rollout_paths:
            n = _count_frames([p], success_only=rollout_success_only)
            if n <= 0:
                log.info("skipping rollout source %s: no %s episodes", p.name,
                         "successful" if rollout_success_only else "usable")
                continue
            sources.append(StoreSource(
                paths=(str(p),),
                name=f"rollouts_{p.name}",
                prioritized=True,
                share=1.0,
                success_only=rollout_success_only,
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
    p.add_argument("--recovery-stores", nargs="*", type=Path, default=[],
                   help="DAgger recovery stores (trained as the neutral branch by default)")
    p.add_argument("--recovery-weight", type=float, default=1.0,
                   help="sampling weight multiplier for recovery stores")
    p.add_argument("--recovery-advantage", type=float, default=-1.0,
                   help="advantage label for recovery stores (<0 trains the neutral branch)")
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
    p.add_argument("--scripted-decay", type=float, default=1.0,
                   help="per-decay-steps sampling-share multiplier for older scripted stores (1.0 = no decay)")
    p.add_argument("--scripted-decay-steps", type=int, default=1000,
                   help="optimizer steps between scripted-share decay steps")
    p.add_argument("--norm-stats", type=Path, default=None,
                   help="norm_stats.json (default: <run>/norm_stats.json, computed if missing)")
    p.add_argument("--steps", type=int, default=1000, help="total optimizer steps")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--train-horizon", type=int, default=0,
                   help="supervise only the first N action-chunk steps (0 = full chunk); "
                        "matches inference chunk_exec when N < config.chunk_size")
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
    p.add_argument("--rollout-success-only", action="store_true",
                   help="train only on successful episodes from rollout stores (clean first-stage RL data)")
    p.add_argument("--score-exact-advantages", action="store_true",
                   help="linearised official RDS reward + completion shaping advantages (Ilia-style)")
    p.add_argument("--adv-use-pred-value", action="store_true",
                   help="with --score-exact-advantages: use the damped predicted-value baseline")
    p.add_argument("--adv-lam", type=float, default=0.95)
    p.add_argument("--adv-completion-weight", type=float, default=0.3)
    p.add_argument("--scripted-force-active", action="store_true",
                   help="legacy ablation: disable neutral advantage masking on scripted frames (default: off, Ilia-style)")
    p.add_argument("--resume-optimizer", action=argparse.BooleanOptionalAction, default=True,
                   help="restore optimizer + RNG state from optimizer_state.pt when resuming (default: on)")
    p.add_argument("--save-optimizer-state", action=argparse.BooleanOptionalAction, default=True,
                   help="write optimizer_state.pt next to each saved policy checkpoint (default: on)")
    p.add_argument("--load-vlm-weights", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--refresh-every", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-from", type=Path, default=None,
                   help="explicit checkpoint directory to resume from (overrides --resume)")
    p.add_argument("--no-tracking", action="store_true",
                   help="disable MLflow tracking for this run (also RBE_TRACKING=0)")
    p.add_argument("--ddp-find-unused", action="store_true",
                   help="DDP find_unused_parameters (slower; only if the model has unused heads)")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("train")
    args.run.mkdir(parents=True, exist_ok=True)
    rollout_dir = args.rollout_dir or (args.run / "rollouts")
    rollout_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.run / "train_metrics.jsonl"

    # Multi-GPU data parallel via torchrun (`WORLD_SIZE>1` + RANK/LOCAL_RANK env);
    # single-process runs keep the exact previous behavior (rank 0, world 1).
    world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or 0)
    distributed = world_size > 1
    if distributed:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        rank = dist.get_rank()
    else:
        rank = 0
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Experiment tracking + provenance (rank 0 only; graceful no-op if MLflow/server unavailable).
    tracker = Tracker(
        args.run,
        enabled=(rank == 0) and (not args.no_tracking) and tracking_enabled_from_env(),
        run_name=args.run.name,
    )
    started = False
    if rank == 0:
        git = git_info(ROOT)
        started = tracker.start(tags={
            "task": os.environ.get("TASK") or "unspecified",
            "mode": "bc" if args.bc_only else "rl",
            "run_name": args.run.name,
            "git_sha": git.get("sha"),
            "git_branch": git.get("branch"),
            "git_dirty": git.get("dirty"),
            "world_size": world_size,
        })
        manifest_path = write_manifest(
            ROOT, args.run,
            extra={"task": os.environ.get("TASK") or None, "mode": "bc" if args.bc_only else "rl",
                   "world_size": world_size},
        )
        if started:
            tracker.log_params({f"arg_{k}": v for k, v in sorted(vars(args).items())})
            tracker.log_params({"world_size": world_size, "batch_size_effective": args.batch_size * world_size})
            tracker.log_artifact(manifest_path)
            if tracker.run_id:
                tracker.set_tags({"mlflow_run_id": tracker.run_id})
    if distributed:
        log.info("distributed training: rank=%d/%d local_rank=%d device=%s", rank, world_size, local_rank, device)
    if rank != 0:
        log.setLevel(logging.WARNING)

    # discover stores
    scripted_roots = list_stores(args.scripted_stores)
    recovery_roots = list_stores(args.recovery_stores) if args.recovery_stores else []
    rounds = [] if args.bc_only else _completed_rounds(rollout_dir)
    all_data_stores = scripted_roots + recovery_roots + rounds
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
        elif distributed:
            # Only rank 0 computes/writes norm stats; others wait and load it.
            if rank == 0:
                log.info("computing norm stats from %s", [str(p) for p in scripted_roots or all_data_stores])
                norm_stats = compute_norm_stats(scripted_roots or all_data_stores)
                norm_stats.save(norm_path)
            dist.barrier()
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
    if distributed:
        policy = _DDPPolicy(
            policy,
            device_ids=[local_rank],
            output_device=None,
            find_unused_parameters=args.ddp_find_unused,
        )
        # Decorrelate flow-noise sampling across ranks (params/grads are synced by DDP).
        torch.manual_seed(args.seed + 7919 * rank)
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
    opt_state_path = (ckpt_before / "optimizer_state.pt") if ckpt_before is not None else None
    if ckpt_before is not None and args.resume_optimizer and opt_state_path is not None and opt_state_path.exists():
        state = torch.load(opt_state_path, map_location="cpu", weights_only=False)
        algo.make_optimizers_and_scheduler()
        algo.get_optimizers()["actor"].load_state_dict(state["optimizer"])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        if "numpy_rng" in state:
            np.random.set_state(state["numpy_rng"])
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        log.info("restored optimizer/RNG state from %s", opt_state_path)
    elif ckpt_before is not None:
        log.info("resuming without saved optimizer state (fresh AdamW moments)")

    def _save_ckpt(step_value: int) -> Path:
        ckpt = save_checkpoint(
            policy, norm_stats, args.run / "policies" / f"step_{step_value:06d}", step=step_value
        )
        if args.save_optimizer_state:
            opt = algo.get_optimizers().get("actor")
            payload = {"step": int(step_value)}
            if opt is not None:
                payload["optimizer"] = opt.state_dict()
            payload["torch_rng"] = torch.get_rng_state()
            payload["numpy_rng"] = np.random.get_state()
            payload["python_rng"] = random.getstate()
            torch.save(payload, ckpt / "optimizer_state.pt")
        if started:
            art = f"checkpoints/step_{step_value:06d}"
            for fname in ("config.json", "norm_stats.json", "STEP"):
                if (ckpt / fname).exists():
                    tracker.log_artifact(ckpt / fname, artifact_path=art)
            tracker.set_tags({"checkpoint_latest": str(ckpt)})
        return ckpt

    def _collect_sources(step_now: int, tag: str) -> dict:
        # Side effects (advantage file writes) must only run on rank 0.
        scripted_now, scripted_decays_now = _scripted_roots_and_decays(
            args.run,
            args.scripted_stores,
            step_now,
            decay=args.scripted_decay,
            decay_steps=args.scripted_decay_steps,
        )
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
                compute_advantages(
                    rounds_now,
                    lam=args.adv_lam,
                    use_pred_value=args.adv_use_pred_value,
                    score_exact=args.score_exact_advantages,
                    completion_weight=args.adv_completion_weight,
                )
        recovery_now = list_stores(args.recovery_stores) if args.recovery_stores else []
        return {
            "scripted": [str(p) for p in scripted_now],
            "scripted_decays": dict(scripted_decays_now),
            "rounds": [str(p) for p in rounds_now],
            "decays": dict(decays_now),
            "recovery": [str(p) for p in recovery_now],
        }

    def _build_from_sources(sources: dict, step_now: int, tag: str) -> tuple[RoboEvalDataset, object]:
        scripted_now = [Path(p) for p in sources["scripted"]]
        scripted_decays_now = sources["scripted_decays"]
        rounds_now = [Path(p) for p in sources["rounds"]]
        decays_now = sources["decays"]
        recovery_now = [Path(p) for p in sources["recovery"]]
        dataset = _build_dataset(
            scripted_paths=scripted_now,
            rollout_paths=rounds_now,
            camera_map=camera_map,
            norm_stats=norm_stats,
            action_horizon=config.chunk_size,
            scripted_weight=args.scripted_weight,
            rollout_weight=args.rollout_weight,
            rollout_decays=decays_now,
            rollout_success_only=args.rollout_success_only,
            scripted_force_active=args.scripted_force_active,
            scripted_decays=scripted_decays_now,
            recovery_paths=recovery_now,
            recovery_weight=args.recovery_weight,
            recovery_advantage=args.recovery_advantage,
        )
        loader = _make_iterator(
            dataset, args.batch_size, args.num_workers, args.seed + start_step,
            rank=rank, world_size=world_size,
        )
        # infinite batch iterator
        def gen():
            while True:
                for batch in loader:
                    yield batch
        if rank == 0:
            mix = []
            for p in scripted_now:
                mix.append(f"{p.name}={_count_frames([p])}f x{scripted_decays_now.get(p.name, 1.0):.2f}")
            for p in recovery_now:
                mix.append(f"rec:{p.name}={_count_frames([p])}f x{args.recovery_weight:.2f}(A={args.recovery_advantage:+.1f})")
            if args.bc_only:
                mix.append("rollouts=off(bc-only)")
            else:
                for p in rounds_now:
                    mix.append(
                        f"{p.name}={_count_frames([p], success_only=args.rollout_success_only)}f"
                        f" x{decays_now.get(p.name, 1.0):.2f}"
                    )
            msg = (
                f"[data] {tag}: dataset {len(dataset)} frames "
                f"({len(scripted_now)} scripted stores, {len(recovery_now)} recovery stores, {len(rounds_now)} rollout rounds), "
                f"cameras={[mk for mk, _ in dataset.camera_map]}, mix: {', '.join(mix) or 'none'}"
            )
            log.info("%s", msg)
            print(msg, flush=True)
            if started:
                tracker.log_metrics(
                    {
                        "data/frames": len(dataset),
                        "data/scripted_stores": len(scripted_now),
                        "data/recovery_stores": len(recovery_now),
                        "data/rollout_rounds": len(rounds_now),
                    },
                    step=step_now,
                )
                with mix_path.open("a") as f:
                    f.write(json.dumps({"step": step_now, "tag": tag, "mix": mix,
                                        "frames": len(dataset)}) + "\n")
        return dataset, gen()

    def refresh(step_now: int, tag: str) -> tuple[RoboEvalDataset, object]:
        # Rank 0 computes the data mix (and writes advantages); all ranks build
        # the dataset/loader from the broadcast source paths.
        if distributed:
            payload = [_collect_sources(step_now, tag) if rank == 0 else None]
            dist.broadcast_object_list(payload, src=0)
            sources = payload[0]
        else:
            sources = _collect_sources(step_now, tag)
        return _build_from_sources(sources, step_now, tag)

    if args.bc_only:
        print("[train] BC-only mode: scripted stores only; rollout refresh disabled", flush=True)
    mix_path = args.run / "dataset_mix.jsonl"
    dataset, batch_iter = refresh(start_step, "data")
    sig = (
        _round_signature([] if args.bc_only else _completed_rounds(rollout_dir)),
        _store_signature(args.scripted_stores),
        _store_signature(args.recovery_stores or []),
    )
    # make an initial checkpoint so a parallel collector can start immediately
    if ckpt_before is None:
        if rank == 0:
            ckpt0 = _save_ckpt(0)
            publish_latest(args.run, ckpt0)
            log.info("saved initial checkpoint %s", ckpt0)
        if distributed:
            dist.barrier()

    if start_step >= args.steps:
        print(
            f"[train] start_step={start_step} >= --steps={args.steps}: nothing to do",
            flush=True,
        )
    stop = {"requested": False}

    def _handle_stop(signum, frame):  # noqa: ARG001
        stop["requested"] = True

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    t0 = time.time()
    last_log_step = start_step
    t_start = time.time()
    def _save_and_publish(step_value: int) -> None:
        if rank == 0:
            ckpt = _save_ckpt(step_value)
            publish_latest(args.run, ckpt)
            log.info("saved checkpoint %s", ckpt)
        if distributed:
            dist.barrier()

    for step_idx in range(start_step, args.steps):
        if stop["requested"]:
            if rank == 0:
                log.info("stop signal received at step %d; saving checkpoint and exiting", step_idx)
            _save_and_publish(step_idx)
            break
        if (
            not args.bc_only
            and args.refresh_every > 0
            and step_idx > start_step
            and (step_idx - start_step) % args.refresh_every == 0
        ):
            flag = torch.zeros(1, dtype=torch.int32, device=device)
            if rank == 0:
                rounds_now = _completed_rounds(rollout_dir)
                new_sig = (
                    _round_signature(rounds_now),
                    _store_signature(args.scripted_stores),
                    _store_signature(args.recovery_stores or []),
                )
                if new_sig != sig:
                    sig = new_sig
                    flag[0] = 1
            if distributed:
                dist.broadcast(flag, src=0)
            if bool(flag.item()):
                dataset, batch_iter = refresh(step_idx, f"refresh@{step_idx}")
        batch = next(batch_iter)
        if args.train_horizon > 0 and "action_is_pad" in batch:
            pad = batch["action_is_pad"].clone()
            pad[:, args.train_horizon:] = True
            batch["action_is_pad"] = pad
        batch = _to_device(batch, device)
        stats = algo.update(iter([batch]))
        step = step_idx + 1
        if args.log_every > 0 and (step % args.log_every == 0 or step == args.steps):
            values = {k: float(v) for k, v in stats.losses.items()}
            values["grad_norm"] = float(stats.grad_norms.get("actor", 0.0))
            if distributed:
                keys = sorted(values)
                tvec = torch.tensor([values[k] for k in keys], dtype=torch.float64, device=device)
                dist.all_reduce(tvec, op=dist.ReduceOp.SUM)
                tvec = tvec / world_size
                values = {k: float(v) for k, v in zip(keys, tvec.cpu().tolist())}
            if rank == 0:
                line = {
                    "step": step,
                    "time": round(time.time() - t0, 1),
                    **{k: round(v, 6) for k, v in values.items()},
                }
                print(json.dumps(line), flush=True)
                with metrics_path.open("a") as f:
                    f.write(json.dumps(line) + "\n")
                if started:
                    mlog = {k: v for k, v in line.items() if k != "time"}
                    mlog["steps_per_s"] = round((step - start_step) / max(time.time() - t_start, 1e-9), 4)
                    opt = algo.get_optimizers().get("actor")
                    if opt is not None and opt.param_groups:
                        mlog["lr"] = float(opt.param_groups[0]["lr"])
                    tracker.log_metrics(mlog, step=step)
                last_log_step = step
        if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
            _save_and_publish(step)
    if rank == 0:
        log.info("done: %d steps in %.1fs", args.steps, time.time() - t0)
        if started:
            tracker.log_artifact(metrics_path)
            if mix_path.exists():
                tracker.log_artifact(mix_path)
            tracker.end()
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
