#!/usr/bin/env python3
"""Fine-tune only the value / Q heads of a frozen `smolvla_roboeval` policy.

The v7 policy was trained with success-only rollouts, so its WM-flow Q head
(`wm_flow_vector_head`, used for best-of-N action ranking) never saw a failed
trajectory. This script keeps the VLM + action expert frozen and trains the
value/Q heads on *all* rollout stores (successes and failures) so the Q head
can rank sampled action chunks at inference (best-of-K rerank).

Frozen backbone forward is run under no_grad; gradients flow only into the
head modules, so the action sampling distribution of the policy is unchanged.

Example:
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src ../lam/.venv/bin/python \
      scripts/train_value_head.py \
        --checkpoint runs/liftpot_rl_v7_fixed/policies/step_160000 \
        --rollout-dir runs/liftpot_rl_v7_fixed/rollouts \
        --out runs/liftpot_v7_qhead --steps 3000 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboeval_sol.data.dataset import RoboEvalDataset, StoreSource  # noqa: E402
from roboeval_sol.data.store import list_stores  # noqa: E402
from roboeval_sol.training.collate import (  # noqa: E402
    collate_items,
    load_policy_and_stats,
    save_checkpoint,
)
from lerobot.policies.common.flow_matching import (  # noqa: E402
    FlowConvention,
    make_flow_matching_inputs,
)

log = logging.getLogger("train_value_head")


def _completed_rounds(rollout_dir: Path) -> list[Path]:
    return sorted(p.parent for p in rollout_dir.glob("*/DONE"))


def _build_dataset(rounds: list[Path], norm_stats, chunk_size: int) -> RoboEvalDataset:
    return RoboEvalDataset(
        sources=[StoreSource(
            paths=tuple(str(p) for p in rounds),
            name="rollouts",
            share=1.0,
            success_only=False,
            fixed_advantage=1.0,
        )],
        action_horizon=chunk_size,
        norm_stats=norm_stats,
        use_value_targets=True,
    )


def _frame_sampling_weights(ds: RoboEvalDataset, *, late_decay: float, t_late: int,
                            class_balance: bool) -> np.ndarray:
    """Per-frame sampling weights: balance success/failure mass and downweight late failure hangs."""
    w = np.zeros(len(ds), np.float64)
    for ri, reader in enumerate(ds.readers):
        off = int(ds._offsets[ri])
        succ = []
        fail = []
        for ep in reader.episodes:
            st, n = int(ep["start"]), int(ep["length"])
            t = np.arange(n, dtype=np.float64)
            tw = np.where(t <= t_late, 1.0, late_decay)
            (succ if ep.get("success", False) else fail).append((st, n, tw))
        for bucket, target in ((fail, 0.5), (succ, 0.5)):
            if not bucket:
                continue
            mass = sum(float(tw.sum()) for _, _, tw in bucket)
            scale = target / max(mass, 1e-9) if class_balance else 1.0
            for st, n, tw in bucket:
                w[off + st: off + st + n] = tw * scale
    if w.sum() <= 0:
        raise ValueError("empty sampling weights")
    return w / w.sum()


class HeadTrainer:
    def __init__(self, policy, device: torch.device, loss_weights: dict[str, float]):
        self.policy = policy
        self.model = policy.model
        self.device = device
        self.loss_weights = loss_weights
        # Freeze everything, then enable the value / Q head modules only.
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.head_modules = [
            self.model.success_head,
            self.model.completion_head,
            self.model.stage_head,
            self.model.togo_head,
            self.model.aux_time_value,
            self.model.wm_flow_vector_head,
            self.model.wm_flow_completion_head,
            self.model.aux_time_wm_flow,
        ]
        for m in self.head_modules:
            for p in m.parameters():
                p.requires_grad_(True)
        self.params = [p for m in self.head_modules for p in m.parameters() if p.requires_grad]

    def _features(self, batch: dict[str, torch.Tensor], time: torch.Tensor):
        pol = self.policy
        model = self.model
        images, img_masks = pol.prepare_images(batch)
        state = pol.prepare_state(batch)
        actions = pol.prepare_action(batch)
        bsize = state.shape[0]
        device = state.device
        task_id = pol._prepare_task_id(batch, bsize, device)
        advantage = pol._prepare_advantage(batch, bsize, device)
        episode_step = pol._prepare_episode_step(batch, bsize, device)
        force_active = batch.get("advantage_always_active")
        if force_active is not None:
            force_active = force_active.to(device=device, dtype=torch.bool).reshape(bsize)
        noise = torch.randn(actions.shape, device=device, dtype=torch.float32)
        x_t, _u_t, _ = make_flow_matching_inputs(
            actions, noise, time, convention=FlowConvention.NOISE_AT_ONE
        )
        with torch.no_grad():
            prefix_embs, prefix_pad, prefix_att, meta = model.embed_prefix(
                images, img_masks, state, task_id,
                advantage=advantage, force_advantage_active=force_active, inference=False,
            )
            suffix_embs, suffix_pad, suffix_att, cond = model.embed_suffix(
                x_t, time, task_id, meta["advantage_active"]
            )
            pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
            att_masks = torch.cat([prefix_att, suffix_att], dim=1)
            att_2d = _make_att_2d_masks(pad_masks, att_masks)
            position_ids = torch.cumsum(pad_masks.long(), dim=1) - 1
            outputs, _ = model.vlm_with_expert.forward(
                attention_mask=att_2d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, cond],
            )
            prefix_out, suffix_out = outputs
        time_feat = model._time_features(episode_step, bsize, device)
        targets = self.policy._targets(batch)
        return prefix_out, suffix_out, meta, time_feat, targets

    def head_loss(self, batch: dict[str, torch.Tensor], time: torch.Tensor):
        prefix_out, suffix_out, meta, time_feat, targets = self._features(batch, time)
        head_total, preds, hc = self.model._head_losses(
            prefix_out, meta, time_feat, targets, time
        )
        wm_total, wc = self.model._wm_flow_losses(
            suffix_out, preds, time_feat, time, targets
        )
        lw = self.loss_weights
        loss = (
            head_total * lw["head"]
            + wm_total * lw["wm_flow"]
        ).mean()
        metrics = {
            "loss": float(loss.detach()),
            "success_loss": float(hc["success_loss"].detach().mean()),
            "completion_loss": float(hc["completion_loss"].detach().mean()),
            "stage_loss": float(hc["stage_loss"].detach().mean()),
            "togo_loss": float(hc["togo_loss"].detach().mean()),
            "wm_vector_loss": float(wc["wm_flow_vector_loss"].detach().mean()),
            "wm_success_loss": float(wc["wm_flow_success_loss"].detach().mean()),
            "wm_completion_loss": float(wc["wm_flow_completion_loss"].detach().mean()),
        }
        return loss, metrics

    @torch.no_grad()
    def predict_q(self, batch: dict[str, torch.Tensor], time_value: float = 0.1):
        """Mirror inference: evaluate Q head at the final denoise timestep."""
        bsize = batch["observation.state"].shape[0]
        time = torch.full((bsize,), float(time_value), device=self.device)
        prefix_out, suffix_out, meta, time_feat, targets = self._features(batch, time)
        preds = self.model._prefix_predictions(prefix_out, meta, time_feat)
        wm_raw = suffix_out[:, -1, :]
        wm_hidden = self.model.aux_time_wm_flow(wm_raw, time_feat)
        wm_resid = self.model.wm_flow_vector_head(wm_hidden).float()
        q_success = preds["success_pred"].float() + wm_resid[:, 0]
        return {
            "q_success": q_success.detach().cpu().numpy(),
            "success_pred": preds["success_pred"].float().detach().cpu().numpy(),
            "wm_resid_success": wm_resid[:, 0].detach().cpu().numpy(),
            "success_target": batch["success_target"].float().detach().cpu().numpy(),
            "remainder": wm_resid[:, 1:].detach().cpu().numpy(),
        }


def _make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    from lerobot.policies.common.vla_utils import make_att_2d_masks as _m
    return _m(pad_masks, att_masks)


def _eval_val(trainer: HeadTrainer, val: list[tuple[RoboEvalDataset, int]], batch_size: int):
    """Return validation Q metrics on pre-selected (dataset, flat index) frames."""
    ys, qs, ps, rs = [], [], [], []
    for start in range(0, len(val), batch_size):
        items = [val[i][0][val[i][1]] for i in range(start, min(start + batch_size, len(val)))]
        batch = collate_items(items)
        batch = {k: v.to(trainer.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        out = trainer.predict_q(batch)
        ys.append(out["success_target"])
        qs.append(out["q_success"])
        ps.append(out["success_pred"])
        rs.append(out["wm_resid_success"])
    if not ys:
        return {}
    y = np.concatenate(ys)
    q = np.concatenate(qs)
    p = np.concatenate(ps)
    r = np.concatenate(rs)
    def auc(yy, ss):
        pos, neg = yy > 0.5, yy <= 0.5
        if not pos.any() or not neg.any():
            return float("nan")
        order = np.argsort(ss)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(ss) + 1)
        npos, nneg = pos.sum(), neg.sum()
        return float((ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return {
        "n": int(len(y)),
        "frac_fail": float((y <= 0.5).mean()),
        "auc_q_success": auc(y, q),
        "auc_success_pred": auc(y, p),
        "auc_wm_resid": auc(y, r),
        "q_success_mean_succ": float(q[y > 0.5].mean()) if (y > 0.5).any() else float("nan"),
        "q_success_mean_fail": float(q[y <= 0.5].mean()) if (y <= 0.5).any() else float("nan"),
        "success_pred_mean_succ": float(p[y > 0.5].mean()) if (y > 0.5).any() else float("nan"),
        "success_pred_mean_fail": float(p[y <= 0.5].mean()) if (y <= 0.5).any() else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--rollout-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-rounds", type=int, default=6,
                    help="hold out the last N completed rollout rounds for validation (0 = none)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--t-min", type=float, default=0.02)
    ap.add_argument("--t-max", type=float, default=0.5)
    ap.add_argument("--t-late", type=int, default=100,
                    help="failed-episode frames after this step are downweighted (hover tail)")
    ap.add_argument("--late-decay", type=float, default=0.2)
    ap.add_argument("--no-class-balance", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-per-episode", type=int, default=20,
                    help="validation frames sampled per episode (0..100)?")
    ap.add_argument("--loss-head", type=float, default=1.0)
    ap.add_argument("--loss-wm-flow", type=float, default=1.0)
    ap.add_argument("--trainable-prefix-heads", action="store_true",
                    help="also train prefix value heads (success/stage/togo/completion)")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    logging.getLogger().setLevel(logging.INFO)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)

    policy, norm_stats = load_policy_and_stats(a.checkpoint, device=str(device))
    policy.eval()
    rounds = _completed_rounds(a.rollout_dir)
    if not rounds:
        raise SystemExit(f"no completed rounds under {a.rollout_dir}")
    if a.val_rounds > 0 and len(rounds) > a.val_rounds:
        train_rounds, val_rounds = rounds[:-a.val_rounds], rounds[-a.val_rounds:]
    else:
        train_rounds, val_rounds = rounds, []

    train_ds = _build_dataset(train_rounds, norm_stats, policy.config.chunk_size)
    log.info("train: %d frames, %d episodes", len(train_ds), sum(len(r.episodes) for r in train_ds.readers))
    weights = _frame_sampling_weights(
        train_ds, late_decay=a.late_decay, t_late=a.t_late,
        class_balance=not a.no_class_balance,
    )
    gen = torch.Generator()
    gen.manual_seed(a.seed)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.float64),
        num_samples=a.steps * a.batch_size,
        replacement=True,
        generator=gen,
    )
    loader = iter(DataLoader(
        train_ds, batch_size=a.batch_size, sampler=sampler,
        num_workers=a.num_workers, collate_fn=collate_items,
        drop_last=True, persistent_workers=a.num_workers > 0,
    ))

    val_items: list[tuple[RoboEvalDataset, int]] = []
    if val_rounds:
        val_ds = _build_dataset(val_rounds, norm_stats, policy.config.chunk_size)
        log.info("val: %d frames, %d episodes", len(val_ds), sum(len(r.episodes) for r in val_ds.readers))
        rng = np.random.default_rng(a.seed + 1234)
        # stride over the first 100 frames of each validation episode, keep up to val-per-episode frames
        for ri, reader in enumerate(val_ds.readers):
            off = int(val_ds._offsets[ri])
            for ep in reader.episodes:
                st, n = int(ep["start"]), int(ep["length"])
                hi = min(n, 100)
                if hi <= 0:
                    continue
                if a.val_per_episode > 0 and hi > a.val_per_episode:
                    ts = np.linspace(0, hi - 1, a.val_per_episode).astype(int)
                else:
                    ts = np.arange(hi)
                for t in ts:
                    val_items.append((val_ds, off + st + int(t)))
        log.info("val selected frames: %d", len(val_items))

    trainer = HeadTrainer(policy, device, {
        "head": a.loss_head, "wm_flow": a.loss_wm_flow,
    })
    if not a.trainable_prefix_heads:
        # Keep prefix value heads frozen; only the WM-flow Q head (action-chunk
        # conditioned) is trained. Still keep them in optimizer harmlessly.
        for m in (trainer.model.success_head, trainer.model.completion_head,
                  trainer.model.stage_head, trainer.model.togo_head,
                  trainer.model.aux_time_value):
            for p in m.parameters():
                p.requires_grad_(False)
        trainer.params = [p for p in trainer.params if p.requires_grad]
    log.info("trainable params: %d", sum(p.numel() for p in trainer.params))

    opt = torch.optim.AdamW(trainer.params, lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(a.steps * 0.8), 1), eta_min=a.lr * 0.1)

    out_log = a.out / "logs"
    out_log.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    history = []
    best = None
    running = {}
    for step in range(1, a.steps + 1):
        batch = next(loader)
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        bsize = batch["observation.state"].shape[0]
        time_t = (torch.rand(bsize, device=device) * (a.t_max - a.t_min) + a.t_min)
        opt.zero_grad(set_to_none=True)
        loss, metrics = trainer.head_loss(batch, time_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainer.params, 10.0)
        opt.step()
        sched.step()
        for k, v in metrics.items():
            running[k] = running.get(k, 0.0) + v
        if step % 10 == 0 or step == 1:
            line = {"step": step, "time": round(time.time() - t0, 1),
                    **{k: round(v / (50 if step > 1 else 1), 5) for k, v in running.items()}}
            log.info("%s", json.dumps(line))
            running = {}
        if val_items and (step % a.eval_every == 0 or step == a.steps):
            val = _eval_val(trainer, val_items, a.batch_size)
            rec = {"step": step, "time": round(time.time() - t0, 1), "val": val}
            log.info("VAL %s", json.dumps(rec))
            history.append(rec)
            score = val.get("auc_q_success", float("-inf"))
            if best is None or score > best[0]:
                best = (score, step)
                # save best heads checkpoint immediately
                _save(a, policy, norm_stats, trainer, step, val)
    if not val_items or best is None:
        _save(a, policy, norm_stats, trainer, a.steps, {})
    log.info("done in %.1fs; best val auc_q_success=%s at step %s",
             time.time() - t0, None if best is None else round(best[0], 4),
             None if best is None else best[1])
    return 0


def _save(a, policy, norm_stats, trainer, step, val):
    ckpt = save_checkpoint(policy, norm_stats, a.out / "policies" / f"step_{step:06d}", step=step)
    meta = {
        "source_checkpoint": str(a.checkpoint),
        "rollout_dir": str(a.rollout_dir),
        "step": int(step),
        "val": val,
        "loss_weights": trainer.loss_weights,
        "trainable": [n for n, p in trainer.model.named_parameters() if p.requires_grad],
        "args": {k: str(v) for k, v in vars(a).items()},
    }
    (a.out / "qhead_meta.json").write_text(json.dumps(meta, indent=1))
    (ckpt / "STEP").write_text(f"{int(step)}\n")
    latest = a.out / "policies" / "LATEST"
    latest.write_text(ckpt.name + "\n")
    log.info("saved %s", ckpt)


if __name__ == "__main__":
    raise SystemExit(main())
