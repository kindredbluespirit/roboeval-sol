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
from ..policy_api import policy_metrics, policy_per_sample_loss
from .configuration_awr import AWRConfig


class AWRAlgorithm(RoboEvalRLAlgorithm):
    """Advantage-weighted policy update for RoboEval batches.

    Expected batch keys: policy input/action features (including the continuous
    normalised ``advantage`` [B] consumed by the policy for conditioning) and
    precomputed continuous normalised ``advantage`` used for the ``exp(A / beta)``
    regression weights. The advantage must be the continuous RoboEval value in
    ``[-2, 2]``, not a binary advantage-conditioned flag.
    """

    def __init__(self, policy: nn.Module, config: AWRConfig) -> None:
        super().__init__(policy, config)

    def compute_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        advantage = require_advantage(batch, algorithm="AWR")
        weights = awr_weights(advantage, beta=self.config.beta, max_weight=self.config.max_weight)
        per_sample_loss, info = policy_per_sample_loss(self.policy, batch)
        loss = masked_mean(weights.to(per_sample_loss.device) * per_sample_loss)
        metrics = {
            "awr_loss": float(loss.detach()),
            "awr_weight_mean": float(weights.mean().detach()),
            "awr_weight_max": float(weights.max().detach()),
        }
        metrics.update(policy_metrics("policy", info))
        return loss, metrics

    def update(self, batch_iterator: Iterator[BatchType]) -> TrainingStats:
        loss_stats: list[dict[str, float]] = []
        grad_norms: list[float] = []
        num_samples = 0
        for batch in batch_iterator:
            loss, metrics = self.compute_loss(batch)
            grad_norm = self._optimize(loss)
            loss_stats.append(metrics)
            grad_norms.append(grad_norm)
            num_samples += batch_size(batch)
        if not loss_stats:
            raise ValueError("AWRAlgorithm.update() received an empty batch iterator.")
        return TrainingStats(
            losses=self._accumulate(loss_stats),
            grad_norms={"actor": sum(grad_norms) / len(grad_norms)},
            extra={"num_samples": float(num_samples), "optimization_step": float(self.optimization_step)},
        )
