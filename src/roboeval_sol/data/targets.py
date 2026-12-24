"""Value-head targets and simple RoboEval-specific shaping (numpy only).

Kept close to Ilia Larchenko's RoboEvalSolution value targets, but simplified:
the collector records per-frame running outcome / stage flags / raw metrics and
the dataset builds the targets from the episode summary.

Fields:
    success_target             1 if the episode succeeds, 0 otherwise
    stage_target / stage_mask  stage j still ahead (or reached <= 0.5 s ago) [5]
    togo_target / togo_mask    normalised behaviour-to-go (11 channels) [11]
    wm_vector_target / mask    psi = [success, stage x5, togo x11] [17]
    completion_target          t/T on successful episodes, 0 on failed ones
    completion_future_target   min((t+30)/T, 1) on successful episodes
    success_future_target      same as success_target
    completion_weight_scale    1.0
"""

from __future__ import annotations

import numpy as np

from .tasks import BUDGET_SECONDS, CONTROL_HZ, MAX_STAGES, NUM_TOGO, STAGE_COUNT, WM_VECTOR_DIM

FUTURE_HORIZON = 30
STAGE_GRACE = 10
NOT_AHEAD = -(10 ** 9)
TOGO_CAP = 5.0

TOGO_KEYS = ("time", "cpl", "jpl", "opl", "scc", "ecc", "sc", "mjj", "mcj", "bavd", "bgvd")
# Median successful human demo values per family (roboeval/challenge/human_reference.json).
_HUMAN_MEDIAN = {
    "LiftPot": (4.45, 1.170492, 8.407073, 6.540551, 0.0, 0.0, 0.0, 158.945472, 30.919316, 0.564930, 0.022212),
    "LiftTray": (5.975, 1.447828, 9.003898, 6.979649, 0.0, 0.0, 0.0, 98.666818, 17.107033, 0.461224, 0.020700),
    "StackTwoBlocks": (4.0, 0.797610, 3.149262, 2.269547, 0.0, 0.0, 0.0, 77.219581, 18.507532, 0.445839, 0.055357),
    "StackSingleBookShelf": (8.275, 1.973306, 12.480049, 5.915276, 0.0, 1.0, 0.0, 94.548885, 17.180833, 1.019134, 0.177434),
    "CubeHandover": (5.55, 1.092061, 5.069418, 3.298638, 0.0, 0.0, 0.0, 91.616129, 20.497596, 0.357287, 0.037442),
    "PackBox": (7.475, 2.689192, 11.106680, 6.584047, 0.0, 0.0, 0.0, 103.391188, 22.743717, 0.484521, 0.051144),
    "PickSingleBookFromTable": (4.85, 1.131651, 7.725630, 3.646650, 0.0, 0.0, 0.0, 91.718210, 17.220887, 1.037725, 0.230816),
    "RotateValve": (7.45, 0.391134, 2.718493, 2.191176, 0.0, 6.0, 0.0, 17.670777, 2.887993, 0.422342, 0.011709),
}


def togo_scale(family: str) -> np.ndarray:
    """[11] metric units per normalised head unit."""
    ref = _HUMAN_MEDIAN[family]
    out = []
    for i, key in enumerate(TOGO_KEYS):
        if key == "time":
            out.append(BUDGET_SECONDS[family])
        elif key in ("scc", "ecc", "sc"):
            out.append(max(ref[i], 1.0))
        else:
            out.append(max(ref[i], 1e-9))
    return np.asarray(out, np.float64)


def _to_np(x, shape=None, dtype=np.float32, fill=0.0):
    if x is None:
        if shape is None:
            return np.asarray(fill, dtype=dtype)
        return np.full(shape, fill, dtype=dtype)
    arr = np.asarray(x, dtype=dtype)
    if shape is not None and arr.shape != shape:
        arr = arr.reshape(shape)
    return arr


def stage_first_reach(stage_flags: np.ndarray, family: str) -> np.ndarray:
    """[5] index of the first action that sets each stage flag (NOT_AHEAD if never reached)."""
    sf = np.asarray(stage_flags, np.float64)
    J = STAGE_COUNT[family]
    out = np.full(MAX_STAGES, NOT_AHEAD, np.int64)
    for j in range(min(J, sf.shape[-1] if sf.ndim == 2 else 0)):
        hit = np.flatnonzero(sf[:, j] > 0.5)
        if len(hit):
            out[j] = hit[0]
    return out


def stage_frame_targets(first: np.ndarray, t: int, grace: int = STAGE_GRACE) -> np.ndarray:
    return (t <= np.asarray(first, np.int64) + grace).astype(np.float32)


def togo_targets(ep: dict, arrays: dict, start: int, length: int) -> np.ndarray:
    """[length + 1, 11] normalised behaviour-to-go (row `length` is 0), clipped to [0, 5]."""
    family = ep["family"]
    metrics = ep.get("metrics") or {}
    scale = togo_scale(family)
    run = np.asarray(arrays.get("metrics_run"), np.float64) if "metrics_run" in arrays else None
    # metrics_run columns follow TOGO_KEYS (time, cpl, jpl, opl, scc, ecc, sc, mjj, mcj, bavd, bgvd)
    final = np.array([
        float(ep.get("steps", length)) / CONTROL_HZ,
        *[float(metrics.get(k, 0.0)) for k in ("cpl", "jpl", "opl", "scc", "ecc", "sc", "mjj", "mcj", "bavd", "bgvd")],
    ], np.float64)
    out = np.zeros((length + 1, NUM_TOGO), np.float32)
    for t in range(length):
        if run is not None and len(run) >= start + length:
            cur = np.asarray(run[start + t], np.float64)
            cur = np.where(np.isfinite(cur), cur, 0.0)
            rem = np.maximum(final - cur, 0.0)
            rem[0] = max(length - t, 0) / CONTROL_HZ
        else:
            rem = np.maximum(final, 0.0)
            rem[0] = max(length - t, 0) / CONTROL_HZ
        out[t] = np.clip(rem / scale, 0.0, TOGO_CAP)
    return out


def episode_value_summary(ep: dict, arrays: dict, start: int, length: int) -> dict | None:
    """Build the per-episode target summary, or None for BC-only scripted/recovery episodes."""
    if ep.get("source") in ("scripted", "recovery") or ep.get("termination") == "error":
        return None
    family = ep["family"]
    J = STAGE_COUNT[family]
    success = bool(ep.get("success", False))
    if "m_run" in arrays and "ev_acc" in arrays and "stage_flags" in arrays:
        # Exact per-step increments (score_reward) -> togo targets include the fail fine
        # and decomposable jerk/coordination averages.
        from . import score_reward as sr

        sl = {
            k: np.asarray(arrays[k])[start: start + length]
            for k in ("m_run", "stage_flags", "ev_acc", "rb_counts")
            if k in arrays
        }
        meta = dict(ep)
        meta.setdefault("budget_steps", round(BUDGET_SECONDS[family] * CONTROL_HZ))
        meta.setdefault("stage_count", J)
        meta.setdefault("termination", "budget")
        incr = sr.step_increments(sl, meta)
        togo = sr.togo_targets(incr, family)
        first = sr.stage_first_reach(sl["stage_flags"], J, ep.get("stage_flags_reset"))
    else:
        sf = arrays.get("stage_flags")
        if sf is not None:
            stage_flags = np.asarray(sf)[start: start + length]
        else:
            stage_flags = np.zeros((length, MAX_STAGES), np.float32)
        first = stage_first_reach(stage_flags, family)
        togo = togo_targets(ep, arrays, start, length)
    return {
        "success": float(success),
        "stage_first": first,
        "stage_mask": np.arange(MAX_STAGES) < J,
        "togo": togo,
        "completion_T": float(length) if success else 0.0,
        "completion_zero": not success,
    }


def frame_targets(summary: dict | None, t: int, T: int) -> dict:
    """Observation-field targets for frame t of an episode of length T."""
    nan = np.float32(np.nan)
    tf = min(t + FUTURE_HORIZON, T)
    out = {
        "success_target": nan,
        "success_future_target": nan,
        "completion_target": nan,
        "completion_future_target": nan,
        "completion_weight_scale": np.float32(1.0),
        "stage_target": np.zeros(MAX_STAGES, np.float32),
        "stage_mask": np.zeros(MAX_STAGES, bool),
        "togo_target": np.zeros(NUM_TOGO, np.float32),
        "togo_mask": np.zeros(NUM_TOGO, bool),
        "wm_vector_target": np.zeros(WM_VECTOR_DIM, np.float32),
        "wm_vector_mask": np.zeros(WM_VECTOR_DIM, bool),
    }
    v = summary or {}
    if summary is None:
        return out
    succ = v.get("success")
    if succ is not None:
        out["success_target"] = out["success_future_target"] = np.float32(succ)
        out["wm_vector_target"][0] = np.float32(succ)
        out["wm_vector_mask"][0] = True
    cT = float(v.get("completion_T", 0.0))
    if v.get("completion_zero"):
        out["completion_target"] = out["completion_future_target"] = np.float32(0.0)
    elif cT > 0:
        out["completion_target"] = np.float32(min(t / cT, 1.0))
        out["completion_future_target"] = np.float32(min(tf / cT, 1.0))
    first = v.get("stage_first")
    if first is not None:
        stage_t = stage_frame_targets(first, t)
        stage_mask = np.asarray(v["stage_mask"], bool)
        out["stage_target"] = stage_t
        out["stage_mask"] = stage_mask
        out["wm_vector_target"][1: 1 + MAX_STAGES] = stage_t
        out["wm_vector_mask"][1: 1 + MAX_STAGES] = stage_mask
    togo = v.get("togo")
    if togo is not None:
        out["togo_target"] = np.asarray(togo[t], np.float32)
        out["togo_mask"] = np.ones(NUM_TOGO, bool)
        out["wm_vector_target"][1 + MAX_STAGES:] = out["togo_target"]
        out["wm_vector_mask"][1 + MAX_STAGES:] = True
    return out


VALUE_TARGET_KEYS = tuple(frame_targets(None, 0, 1))
