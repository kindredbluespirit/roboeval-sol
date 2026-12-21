"""RoboEval-specific policies.

Importing this package registers its config classes with LeRobot's
``PreTrainedConfig`` registry. Keep it out of ``roboeval_sol/__init__.py`` so the
simulator environment does not need torch/lerobot.
"""

from .smolvla_roboeval import SmolVLARoboEvalConfig as SmolVLARoboEvalConfig
from .smolvla_roboeval import SmolVLARoboEvalPolicy as SmolVLARoboEvalPolicy

__all__ = [
    "SmolVLARoboEvalConfig",
    "SmolVLARoboEvalPolicy",
]
