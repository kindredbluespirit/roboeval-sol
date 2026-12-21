"""Common base config for RoboEval RL algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lerobot.configs import PreTrainedConfig
from lerobot.rl.algorithms.configs import RLAlgorithmConfig


@dataclass
class RoboEvalAlgorithmConfig(RLAlgorithmConfig):
    """Shared hyperparameters for RoboEval's RL algorithms."""

    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    # Optional cosine-with-linear-warmup schedule (absolute optimizer step):
    # decay_steps=0 disables the schedule and keeps learning_rate constant.
    warmup_steps: int = 0
    decay_steps: int = 0
    min_lr: float = 0.0
    policy_config: PreTrainedConfig | None = None

    @classmethod
    def from_policy_config(cls, policy_cfg: Any) -> "RoboEvalAlgorithmConfig":
        return cls(policy_config=policy_cfg)
