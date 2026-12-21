from __future__ import annotations

from dataclasses import dataclass

from lerobot.rl.algorithms.configs import RLAlgorithmConfig

from ..configs import RoboEvalAlgorithmConfig


@RLAlgorithmConfig.register_subclass("recap")
@dataclass
class RECAPConfig(RoboEvalAlgorithmConfig):
    """RoboEval RECAP configuration.

    The main training path is advantage-conditioned flow matching with
    prioritised sampling; ``use_awr_weighting`` enables the offline
    ``exp(A / beta)`` regression weighting only as an ablation. Advantages are
    continuous and normalised in ``[-2, 2]`` under the ``advantage`` key.
    """

    beta: float = 1.0
    max_weight: float | None = 20.0
    use_awr_weighting: bool = False
    critic_loss_coef: float = 0.5
    epochs: int = 1
