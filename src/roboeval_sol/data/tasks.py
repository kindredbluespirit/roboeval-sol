"""RoboEval task families, ids and budgets (adapted from Ilia Larchenko's RoboEvalSolution, Apache-2.0)."""

from __future__ import annotations

# Canonical order = roboeval.challenge.spec.TASK_FAMILIES. Do not reorder: the id is a model input.
TASK_FAMILIES = (
    "LiftPot",
    "LiftTray",
    "StackTwoBlocks",
    "StackSingleBookShelf",
    "CubeHandover",
    "PackBox",
    "PickSingleBookFromTable",
    "RotateValve",
)
TASK_TO_ID = {name: i for i, name in enumerate(TASK_FAMILIES)}
NUM_TASKS = len(TASK_FAMILIES)

VARIATIONS = ("PositionAndOrientation", "Position", "Orientation", "")

# Evaluation budget (simulated seconds) per family, from roboeval/challenge/spec.py.
BUDGET_SECONDS = {
    "LiftPot": 10.0,
    "LiftTray": 10.0,
    "StackTwoBlocks": 20.0,
    "StackSingleBookShelf": 40.0,
    "CubeHandover": 20.0,
    "PackBox": 20.0,
    "PickSingleBookFromTable": 15.0,
    "RotateValve": 20.0,
}
STAGE_COUNT = {
    "LiftPot": 4,
    "LiftTray": 4,
    "StackTwoBlocks": 3,
    "StackSingleBookShelf": 4,
    "CubeHandover": 3,
    "PackBox": 5,
    "PickSingleBookFromTable": 2,
    "RotateValve": 4,
}
CONTROL_HZ = 20
STATE_DIM = 30
ACTION_DIM = 14
ACTION_HORIZON = 30
MAX_STAGES = 5
NUM_TOGO = 11
WM_VECTOR_DIM = 1 + MAX_STAGES + NUM_TOGO


def split_variation_name(name: str) -> tuple[str, str]:
    """'CubeHandoverPositionAndOrientation' -> ('CubeHandover', 'PositionAndOrientation')."""
    for fam in sorted(TASK_FAMILIES, key=len, reverse=True):
        if name.startswith(fam):
            rest = name[len(fam):]
            if rest in VARIATIONS:
                return fam, rest
    raise ValueError(f"Unknown task variation name: {name!r}")


def max_steps(family: str, control_hz: int = CONTROL_HZ) -> int:
    return int(round(BUDGET_SECONDS[family] * control_hz))
