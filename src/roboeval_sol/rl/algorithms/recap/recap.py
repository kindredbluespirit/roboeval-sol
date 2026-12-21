from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from lerobot.lerobot_types import BatchType
from lerobot.rl.algorithms.configs import TrainingStats

from ...advantages import require_advantage
from ...batch import batch_size
from ...losses import awr_weights, masked_mean
from ..base import RoboEvalRLAlgorithm
from ..policy_api import critic_values, policy_metrics, policy_per_sample_loss
from .configuration_recap import RECAPConfig


class RECAPAlgorithm(RoboEvalRLAlgorithm):
    """RoboEval RECAP-style update: advantage-conditioned policy + optional critic.

    The batch carries the continuous normalised ``advantage`` [B] key. The policy
    receives that tensor directly and applies its own signing/neutral schedule
    and AdaRMS conditioning; no binary ``advantage_conditioned`` key is injected.
    By default the actor loss is an unweighted per-sample flow-matching loss (the
    main RECAP recipe relies on advantage conditioning and prioritised sampling);
    set ``use_awr_weighting=True`` to optionally multiply it by ``exp(A / beta)``.
    """

    def __init__(
        self,
        policy: nn.Module,
        config: RECAPConfig,
        *,
        critic: nn.Module | None = None,
    ) -> None:
        super().__init__(policy, config, extra_modules={"critic": critic} if critic is not None else None)
        self.critic = critic

    def compute_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        advantage = require_advantage(batch, algorithm="RECAP")
        if self.config.use_awr_weighting:
            weights = awr_weights(
                advantage,
                beta=self.config.beta,
                max_weight=self.config.max_weight,
            )
        else:
            weights = torch.ones_like(advantage, dtype=torch.float32)
        per_sample_loss, info = policy_per_sample_loss(self.policy, batch)
        actor_loss = masked_mean(weights.to(per_sample_loss.device) * per_sample_loss)
        loss = actor_loss
        metrics = {
            "recap_actor_loss": float(actor_loss.detach()),
            "recap_weight_mean": float(weights.mean().detach()),
            "recap_advantage_mean": float(advantage.float().mean().detach()),
            "recap_advantage_std": float(advantage.float().std(unbiased=False).detach()),
        }
        metrics.update(policy_metrics("policy", info))

        returns = batch.get("returns")
        value_loss_fn = getattr(self.policy, "value_loss", None)
        use_policy_value_loss = self.critic is None and callable(value_loss_fn)
        can_compute_critic_loss = returns is not None or (
            use_policy_value_loss and {"rewards", "dones"} <= batch.keys()
        )
        if self.config.critic_loss_coef > 0 and can_compute_critic_loss:
            if use_policy_value_loss:
                critic_loss = value_loss_fn(batch)
            else:
                values = critic_values(self.critic, self.policy, batch)
                if values is None:
                    raise ValueError(
                        "RECAP batch has `returns` and critic_loss_coef > 0, but neither a critic "
                        "nor a policy `value_loss` / `value` hook is available."
                    )
                critic_loss = masked_mean(
                    (values.to(torch.float32) - returns.to(torch.float32)) ** 2
                )
            loss = loss + self.config.critic_loss_coef * critic_loss
            metrics["recap_critic_loss"] = float(critic_loss.detach())
        metrics["recap_loss"] = float(loss.detach())
        return loss, metrics

    def update(self, batch_iterator: Iterator[BatchType]) -> TrainingStats:
        loss_stats: list[dict[str, float]] = []
        grad_norms: list[float] = []
        num_samples = 0
        for batch in batch_iterator:
            loss, metrics = self.compute_loss(batch)
            grad_norm = self._optimize(loss)
            update_target = getattr(self.policy, "update_value_target", None)
            if callable(update_target):
                update_target()
            loss_stats.append(metrics)
            grad_norms.append(grad_norm)
            num_samples += batch_size(batch)
        if not loss_stats:
            raise ValueError("RECAPAlgorithm.update() received an empty batch iterator.")
        return TrainingStats(
            losses=self._accumulate(loss_stats),
            grad_norms={"actor": sum(grad_norms) / len(grad_norms)},
            extra={"num_samples": float(num_samples), "optimization_step": float(self.optimization_step)},
        )
