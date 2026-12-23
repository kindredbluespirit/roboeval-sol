"""Apply GAE-λ advantages to recorded rollout stores (numpy only).

Simple version of Ilia Larchenko's advantage pass:
  reward  r_t = O_{t+1} - O_t, where O = 0.7*success + 0.3*subtask_progress
  value   baseline V_t = 0 by default (outcome-delta / Monte-Carlo GAE), because
          the policy's pred_success/pred_stage heads may be untrained in BC-only
          runs (scripted stores carry no value targets, so aux losses were 0).
          Pass ``use_pred_value=True`` to use the collecting policy's recorded
          head predictions instead:
          V_t = 0.7 * P_success_t + 0.3 * mean_j(P_stage_j_t * open_j)
  GAE     A_t = sum_{k>=t} (lambda * gamma)^(k-t) delta_k,
          delta_t = r_t + gamma * V_{t+1} - V_t (gamma = 1, lambda = 0.95)
  normalise per task family across the pool -> subtract pos_threshold -> clip [-2, 2].

Writes arrays/advantage.npy into each rollout store (scripted stores are left untouched).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .store import StoreReader, list_stores, write_array
from .tasks import STAGE_COUNT

log = logging.getLogger(__name__)


def _outcome(ep: dict, arrays: dict, start: int, length: int) -> np.ndarray:
    if "outcome" in arrays:
        o = np.asarray(arrays["outcome"][start: start + length], np.float64)
    else:
        sf = arrays.get("success_flag")
        tp = arrays.get("subtask_progress")
        o = np.zeros(length, np.float64)
        if sf is not None:
            o += 0.7 * np.asarray(sf[start: start + length], np.float64)
        if tp is not None:
            o += 0.3 * np.asarray(tp[start: start + length], np.float64)
    return np.asarray(o, np.float64)


def _value(ep: dict, arrays: dict, start: int, length: int) -> np.ndarray:
    family = ep["family"]
    J = STAGE_COUNT[family]
    if "pred_success" not in arrays:
        return np.zeros(length, np.float64)
    ps = np.nan_to_num(np.asarray(arrays["pred_success"][start: start + length], np.float64))
    V = 0.7 * ps
    if "pred_stage" in arrays:
        pstage = np.nan_to_num(np.asarray(arrays["pred_stage"][start: start + length], np.float64))[:, :J]
        if "stage_flags" in arrays:
            sf = np.asarray(arrays["stage_flags"][start: start + length], np.float64)[:, :J]
            flags_before = np.vstack([np.zeros((1, J)), sf[:-1]])
        else:
            flags_before = np.zeros((length, J))
        open_ = 1.0 - flags_before
        V += 0.3 / J * (pstage * open_).sum(1)
    return V


def _gae(rewards: np.ndarray, values: np.ndarray, lam: float) -> np.ndarray:
    T = len(rewards)
    if T == 0:
        return rewards.astype(np.float64)
    v_next = np.r_[values[1:], 0.0]
    delta = rewards + v_next - values
    out = np.empty(T, np.float64)
    acc = 0.0
    for t in range(T - 1, -1, -1):
        acc = delta[t] + lam * acc
        out[t] = acc
    return out


def compute_advantages(
    paths: Sequence[str | Path] | Iterable[str | Path],
    *,
    lam: float = 0.95,
    pos_threshold: float = 0.0,
    clip: float = 2.0,
    use_pred_value: bool = False,
) -> dict:
    """Compute and write ``advantage.npy`` into every rollout store under `paths`.

    ``use_pred_value=False`` (default) uses a zero value baseline (outcome-delta
    GAE); ``True`` uses the recorded ``pred_success``/``pred_stage`` head outputs.
    """
    roots = list_stores(paths)
    if not roots:
        raise FileNotFoundError(f"No stores found under {list(paths)}")
    readers = []
    parts = []  # (root, reader, per-frame raw advantages, mask of frames to write)
    by_family = defaultdict(list)
    for root in roots:
        r = StoreReader(root)
        if not r.episodes or "actions" not in r.arrays:
            continue
        adv = np.full(len(r), np.nan, np.float64)
        used = np.zeros(len(r), bool)
        for e in r.episodes:
            if e.get("source") in ("scripted", "recovery") or e.get("termination") == "error":
                continue
            st, n = int(e["start"]), int(e["length"])
            if n <= 0:
                continue
            o = _outcome(e, r.arrays, st, n)
            # terminal outcome: stored in metadata; if absent use final frame value
            if "terminal_outcome" in e:
                terminal = float(e["terminal_outcome"])
            else:
                terminal = float(o[-1]) if n else 0.0
            rewards = np.empty(n, np.float64)
            rewards[:-1] = o[1:] - o[:-1]
            rewards[-1] = terminal - o[-1]
            V = _value(e, r.arrays, st, n) if use_pred_value else np.zeros(n, np.float64)
            a = _gae(rewards, V, lam)
            adv[st: st + n] = a
            used[st: st + n] = True
            by_family[e["family"]].append(a)
        parts.append((root, r, adv, used))
        readers.append(r)
    if not any(used.any() for _, _, _, used in parts):
        log.warning("compute_advantages: no usable rollout episodes found")
        return {"stores": 0, "frames": 0}
    # per-family normalisation
    stats = {}
    for fam, chunks in by_family.items():
        vals = np.concatenate(chunks)
        mean = float(vals.mean())
        std = float(vals.std())
        stats[fam] = (mean, std if std > 1e-8 else 1.0)
    total_written = 0
    for root, r, adv, used in parts:
        if not used.any():
            continue
        out = np.full(len(r), np.nan, np.float32)
        ep_index = r.arrays["episode_index"]
        for e in r.episodes:
            st, n = int(e["start"]), int(e["length"])
            if n <= 0 or not used[st: st + n].any():
                continue
            mean, std = stats[e["family"]]
            a = (adv[st: st + n] - mean) / std - pos_threshold
            out[st: st + n] = np.clip(a, -clip, clip).astype(np.float32)
        write_array(root, "advantage", out)
        total_written += int(np.isfinite(out).sum())
        log.info("advantages: %s -> %d frames", root, int(np.isfinite(out).sum()))
    return {"stores": len(roots), "frames": total_written, "families": sorted(stats)}
