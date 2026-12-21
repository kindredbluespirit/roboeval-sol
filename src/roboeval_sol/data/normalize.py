"""MEAN_STD state/action normalisation and norm-stat preparation (numpy only).

Stats are computed from the training stores: state is the 30-D model state;
actions are the cumulative model-representation 30-step chunks.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import action_repr as ar
from .store import StoreReader, list_stores
from .tasks import ACTION_HORIZON, ACTION_DIM, STATE_DIM


@dataclasses.dataclass
class NormStats:
    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    def to_dict(self) -> dict:
        return {
            "state_mean": self.state_mean.astype(np.float32).tolist(),
            "state_std": self.state_std.astype(np.float32).tolist(),
            "action_mean": self.action_mean.astype(np.float32).tolist(),
            "action_std": self.action_std.astype(np.float32).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NormStats":
        return cls(
            state_mean=np.asarray(d["state_mean"], np.float32),
            state_std=np.asarray(d["state_std"], np.float32),
            action_mean=np.asarray(d["action_mean"], np.float32),
            action_std=np.asarray(d["action_std"], np.float32),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1))
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "NormStats":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        return ((state - self.state_mean) / (self.state_std + 1e-6)).astype(np.float32)

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        return ((action - self.action_mean) / (self.action_std + 1e-6)).astype(np.float32)

    def unnormalize_action(self, action: np.ndarray) -> np.ndarray:
        return (action * (self.action_std + 1e-6) + self.action_mean).astype(np.float32)

def _clean_std(std: np.ndarray, floor: float = 1e-4) -> np.ndarray:
    return np.where(std < floor, 1.0, std).astype(np.float32)


def compute_norm_stats(
    paths: Sequence[str | Path] | Iterable[str | Path],
    *,
    action_horizon: int = ACTION_HORIZON,
    max_frames: int = 200_000,
    max_action_chunks: int = 20_000,
    seed: int = 0,
) -> NormStats:
    """Compute global MEAN_STD state/action stats from stores.

    State uses all (or sampled) frames; action chunks are built per anchor, converted to
    the cumulative model representation and padded entries are excluded.
    """
    roots = list_stores(paths)
    if not roots:
        raise FileNotFoundError(f"No stores found under {list(paths)}")
    rng = np.random.default_rng(seed)
    states = []
    actions = []
    per_root_chunks = max(1, max_action_chunks // max(len(roots), 1))
    for root in roots:
        r = StoreReader(root)
        n = len(r)
        if n == 0:
            continue
        if "state" not in r.arrays or "state_gripper" not in r.arrays:
            continue
        st = ar.make_state(r.arrays["state"], r.arrays["state_gripper"])
        stride = max(1, n // max(1, max_frames // max(len(roots), 1)))
        idxs = np.arange(0, n, stride)
        states.append(st[idxs])
        # sample anchors for action chunks
        ep_start = np.array([e["start"] for e in r.episodes], np.int64)
        ep_len = np.array([e["length"] for e in r.episodes], np.int64)
        a_stride = max(1, n // per_root_chunks)
        a_idxs = np.arange(0, n, a_stride)
        ep_idx = np.searchsorted(ep_start, a_idxs, side="right") - 1
        ep_idx = np.clip(ep_idx, 0, len(r.episodes) - 1)
        for fi, ei in zip(a_idxs, ep_idx):
            start, length = int(ep_start[ei]), int(ep_len[ei])
            end = start + length
            a0 = int(fi)
            hi = min(a0 + action_horizon, end)
            raw = np.zeros((action_horizon, ACTION_DIM), np.float32)
            raw[: hi - a0] = r.arrays["actions"][a0:hi]
            pad = np.zeros(action_horizon, bool)
            if hi - a0 < action_horizon:
                pad[hi - a0:] = True
                if hi > start:
                    raw[hi - a0:, ar.GRIP] = r.arrays["actions"][hi - 1, ar.GRIP]
            chunk = ar.to_model(raw)
            actions.append(chunk[~pad, :])
    if not states:
        raise ValueError("Stores contain no usable state/action frames.")
    all_states = np.concatenate(states, 0)
    all_actions = np.concatenate(actions, 0)
    state_mean = all_states.mean(0).astype(np.float32)
    state_std = _clean_std(all_states.std(0).astype(np.float32))
    action_mean = all_actions.mean(0).astype(np.float32)
    action_std = _clean_std(all_actions.std(0).astype(np.float32))
    assert state_mean.shape == (STATE_DIM,) and action_mean.shape == (ACTION_DIM,)
    return NormStats(state_mean, state_std, action_mean, action_std)
