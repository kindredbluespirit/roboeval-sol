"""Reinforcement learning utilities for the RoboEval solution."""

from .advantages import ADVANTAGE_KEY, require_advantage
from .algorithms import (
    AWRAlgorithm,
    AWRConfig,
    GRPOAlgorithm,
    GRPOConfig,
    RoboEvalAlgorithmConfig,
    RoboEvalRLAlgorithm,
    PPOAlgorithm,
    PPOConfig,
    RECAPAlgorithm,
    RECAPConfig,
    get_algorithm_class,
    make_algorithm,
    make_algorithm_config,
)
from .batch import RolloutBuffer, batch_size, slice_batch, stack_batches, to_device
from .losses import (
    awr_weights,
    compute_gae,
    grpo_policy_loss,
    group_normalize,
    masked_mean,
    ppo_policy_loss,
    ppo_value_loss,
)
from .trainer import OnPolicyTrainer

__all__ = [
    "ADVANTAGE_KEY",
    "AWRAlgorithm",
    "AWRConfig",
    "GRPOAlgorithm",
    "GRPOConfig",
    "RoboEvalAlgorithmConfig",
    "RoboEvalRLAlgorithm",
    "OnPolicyTrainer",
    "PPOAlgorithm",
    "PPOConfig",
    "RECAPAlgorithm",
    "RECAPConfig",
    "RolloutBuffer",
    "awr_weights",
    "batch_size",
    "compute_gae",
    "get_algorithm_class",
    "grpo_policy_loss",
    "group_normalize",
    "make_algorithm",
    "make_algorithm_config",
    "masked_mean",
    "ppo_policy_loss",
    "ppo_value_loss",
    "require_advantage",
    "slice_batch",
    "stack_batches",
    "to_device",
]
