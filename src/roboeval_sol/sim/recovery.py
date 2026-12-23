"""Recovery helpers for scripted hard-case injection (constant subset of Ilia's recovery.py)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

TWIST_WINDOW, TWIST_MIN_DEG, TWIST_RATIO = 10, 15.0, 3.0
RETRY_LEFT = {"LiftPot": 110, "LiftTray": 115, "RotateValve": 125, "StackTwoBlocks": 135, "CubeHandover": 150,
              "PickSingleBookFromTable": 150, "StackSingleBookShelf": 195, "PackBox": 205}

def event_frame(fam: str, actions: np.ndarray, opening: np.ndarray, state_ee: np.ndarray,
                after: int = 0) -> tuple[int, str] | None:
    """(frame, kind) of the first observable stall event of a recorded episode, or None: tuning/stall.StallDetector's
    "empty" / "motion" on the executed actions and the gripper openings (opening[i + 1] follows action i), and for
    RotateValve a blocked twist: a hand closed on the wheel (opening >= 0.3) commanding >= TWIST_MIN_DEG of wrist
    rotation over TWIST_WINDOW frames while executing < 1 / TWIST_RATIO of it (a low grasp jams the twist). Only
    events after frame `after` count (the detector still runs from the start)."""
    from roboeval_sol.tuning.stall import StallDetector

    acts = np.asarray(actions, np.float64).copy()
    acts[:, 12:14] = acts[:, 12:14] > 0.5
    opening = np.asarray(opening, np.float64)
    n = len(acts)
    d = StallDetector(fam)
    found = None
    for i in range(n):
        ev = d.on_step(acts[i], opening[min(i + 1, len(opening) - 1)], i + 1)
        if ev and i + 1 > after:
            found = (i + 1, ev[0])
            break
    if fam == "RotateValve":
        ee = np.asarray(state_ee, np.float64)
        rot = [R.from_rotvec(ee[:, 3:6]), R.from_rotvec(ee[:, 9:12])]
        cmd = np.stack([np.linalg.norm(acts[:, 3:6], axis=1), np.linalg.norm(acts[:, 9:12], axis=1)], 1)
        W = TWIST_WINDOW
        for i in range(max(W, after + 1), min(n, found[0] if found else n)):
            for h in (0, 1):
                if acts[i, 12 + h] < 0.5 or opening[i, h] < 0.3:
                    continue
                c = np.degrees(cmd[i - W: i, h].sum())
                done = np.degrees((rot[h][i] * rot[h][i - W].inv()).magnitude())
                if c >= TWIST_MIN_DEG and done < c / TWIST_RATIO:
                    return i, "twist"
    return found
