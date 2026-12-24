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


def _compute_score_exact_advantages(
    paths: Sequence[str | Path] | Iterable[str | Path],
    *,
    lam: float,
    pos_threshold: float,
    clip: float,
    use_pred_value: bool,
    completion_weight: float,
) -> dict:
    """Score-exact RDS linearised rewards + completion shaping + GAE (Ilia-style)."""
    from . import score_reward as sr
    from .tasks import BUDGET_SECONDS, CONTROL_HZ, STAGE_COUNT

    roots = list_stores(paths)
    if not roots:
        raise FileNotFoundError(f"No stores found under {list(paths)}")
    readers = [StoreReader(r) for r in roots]
    # 1) score weights g_f from successful episodes in this pool
    succ_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
    for r in readers:
        for e in r.episodes:
            if e.get("source") in ("scripted", "recovery") or e.get("termination") == "error":
                continue
            fam = e.get("family")
            if fam:
                succ_vecs.setdefault(fam, [])
            if e.get("success") and e.get("metrics"):
                succ_vecs[fam].append(sr._as_vec(e["metrics"]))
    g = sr.score_weights(succ_vecs)
    log.info(
        "score-exact g: %s",
        {fam: [round(float(x), 3) for x in vec] for fam, vec in g.items()},
    )
    # 2) per-episode rewards / returns / value blocks
    records = []
    for ri, (root, r) in enumerate(zip(roots, readers)):
        if not r.episodes or "actions" not in r.arrays:
            continue
        if not all(k in r.arrays for k in ("m_run", "ev_acc", "stage_flags")):
            log.warning("score_exact: %s lacks m_run/ev_acc/stage_flags; skipping", root)
            continue
        for e in r.episodes:
            if e.get("source") in ("scripted", "recovery") or e.get("termination") == "error":
                continue
            st, n = int(e["start"]), int(e["length"])
            if n <= 0:
                continue
            fam = e["family"]
            if fam not in g:
                continue
            keys = ("m_run", "stage_flags", "ev_acc", "rb_counts", "pred_completion",
                    "pred_success", "pred_stage", "pred_togo")
            sl = {k: np.asarray(r.arrays[k])[st: st + n] for k in keys if k in r.arrays}
            meta = dict(e)
            meta.setdefault("budget_steps", round(BUDGET_SECONDS[fam] * CONTROL_HZ))
            meta.setdefault("stage_count", STAGE_COUNT[fam])
            meta.setdefault("termination", "budget")
            incr = sr.step_increments(sl, meta)
            rew = sr.step_rewards(incr, g[fam])
            if completion_weight > 0 and "pred_completion" in sl:
                C = sr.ema_hold(sl["pred_completion"], 0.2)
                rew = rew + sr.completion_rewards(C, bool(e.get("success", False)), completion_weight)
            G = sr.returns_to_go(rew)
            Vo = Vb = None
            if use_pred_value and all(k in sl for k in ("pred_success", "pred_stage", "pred_togo")):
                preds = {"success": sl["pred_success"], "stage": sl["pred_stage"], "togo": sl["pred_togo"]}
                J = int(meta["stage_count"])
                fb = sr.flags_before(sl["stage_flags"], meta.get("stage_flags_reset"))
                Vo, Vb = sr.value_blocks(preds, fb, g[fam], fam, J, completion_weight)
            records.append({
                "ri": ri, "root": root, "reader": r, "ep": e, "st": st, "n": n,
                "fam": fam, "rew": rew, "G": G, "Vo": Vo, "Vb": Vb,
                "ep_id": f"{ri}:{int(e.get('episode_index', 0))}:{st}",
            })
    if not records:
        log.warning("compute_advantages(score_exact): no usable rollout episodes found")
        return {"stores": 0, "frames": 0}
    # 3) optional damped value baseline (fit alpha per family on this pool)
    alphas: dict[str, float] = {}
    if use_pred_value:
        by_fam = defaultdict(list)
        for i, rec in enumerate(records):
            if rec["Vo"] is not None:
                by_fam[rec["fam"]].append(i)
        for fam, idxs in by_fam.items():
            G = np.concatenate([records[i]["G"] for i in idxs])
            Vo = np.concatenate([records[i]["Vo"] for i in idxs])
            Vb = np.concatenate([records[i]["Vb"] for i in idxs])
            ep_id = np.concatenate([np.full(records[i]["n"], i) for i in idxs])
            a = sr.fit_alpha(G, Vo, Vb, ep_id)
            alphas[fam] = a
            log.info("score_exact baseline alpha[%s]=%.3f", fam, a)
    # 4) GAE + per-family normalisation + write
    adv_per_root = [np.full(len(r), np.nan, np.float64) for r in readers]
    used_per_root = [np.zeros(len(r), bool) for r in readers]
    by_fam_adv = defaultdict(list)
    for rec in records:
        if use_pred_value and rec["Vo"] is not None:
            a = alphas.get(rec["fam"], 0.5)
            V = a * (rec["Vo"] + rec["Vb"])
        else:
            V = np.zeros(rec["n"], np.float64)
        A = sr.gae(rec["rew"], V, lam)
        adv_per_root[rec["ri"]][rec["st"]: rec["st"] + rec["n"]] = A
        used_per_root[rec["ri"]][rec["st"]: rec["st"] + rec["n"]] = True
        by_fam_adv[rec["fam"]].append(A)
    stats = {}
    for fam, chunks in by_fam_adv.items():
        vals = np.concatenate(chunks)
        mean = float(vals.mean())
        std = float(vals.std())
        stats[fam] = (mean, std if std > 1e-8 else 1.0)
    total_written = 0
    for ri, (root, r) in enumerate(zip(roots, readers)):
        if not used_per_root[ri].any():
            continue
        out = np.full(len(r), np.nan, np.float32)
        for e in r.episodes:
            st, n = int(e["start"]), int(e["length"])
            if n <= 0 or not used_per_root[ri][st: st + n].any():
                continue
            mean, std = stats[e["family"]]
            a = (adv_per_root[ri][st: st + n] - mean) / std - pos_threshold
            out[st: st + n] = np.clip(a, -clip, clip).astype(np.float32)
        write_array(root, "advantage", out)
        total_written += int(np.isfinite(out).sum())
        log.info("advantages(score_exact): %s -> %d frames", root, int(np.isfinite(out).sum()))
    return {
        "stores": len(roots), "frames": total_written, "families": sorted(stats),
        "score_exact": True, "alphas": alphas,
    }


def compute_advantages(
    paths: Sequence[str | Path] | Iterable[str | Path],
    *,
    lam: float = 0.95,
    pos_threshold: float = 0.0,
    clip: float = 2.0,
    use_pred_value: bool = False,
    score_exact: bool = False,
    completion_weight: float = 0.3,
) -> dict:
    """Compute and write ``advantage.npy`` into every rollout store under `paths`.

    ``score_exact=False`` (default) uses the legacy outcome-delta GAE;
    ``use_pred_value=False`` uses a zero value baseline, ``True`` the recorded
    head predictions. ``score_exact=True`` uses the linearised official RDS
    reward + completion shaping (+ optional damped predicted-value baseline).
    """
    if score_exact:
        return _compute_score_exact_advantages(
            paths, lam=lam, pos_threshold=pos_threshold, clip=clip,
            use_pred_value=use_pred_value, completion_weight=completion_weight,
        )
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
