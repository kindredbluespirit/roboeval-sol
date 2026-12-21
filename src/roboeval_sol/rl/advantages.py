"""Helpers for the RoboEval advantage-conditioning contract.

RoboEval policies consume a single continuous, normalised advantage per sample under
the ``advantage`` key (clipped to ``[-2, 2]`` by the policy). The signing/neutral
schedule lives inside the policy; RL algorithms must not replace this value with a
binary ``advantage_conditioned`` flag or read the plural ``advantages`` key.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

ADVANTAGE_KEY = "advantage"


def require_advantage(batch: dict[str, Any], *, algorithm: str) -> Tensor:
    """Return the continuous normalised ``advantage`` tensor [B] from a batch."""
    advantage = batch.get(ADVANTAGE_KEY)
    if advantage is None:
        if "advantages" in batch:
            raise KeyError(
                f"{algorithm} expects the continuous normalised '{ADVANTAGE_KEY}' key, "
                "not the plural 'advantages' key from the generic lam/gym contract. "
                "Rename the batch field to 'advantage'."
            )
        raise KeyError(f"{algorithm} batch must contain continuous normalised '{ADVANTAGE_KEY}'.")
    advantage = torch.as_tensor(advantage)
    if advantage.ndim == 2 and advantage.shape[-1] == 1:
        advantage = advantage.squeeze(-1)
    if advantage.ndim != 1:
        raise ValueError(
            f"{algorithm} expects '{ADVANTAGE_KEY}' to have shape [B], got {tuple(advantage.shape)}."
        )
    return advantage
