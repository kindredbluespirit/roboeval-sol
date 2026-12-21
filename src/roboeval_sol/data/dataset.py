"""Training dataset over rbe stores (scripted generations + policy rollouts), numpy-only.

Items are dicts with numpy arrays in the layout consumed by the training script's
collate function:

    observation.images.<model_key>  uint8 [3, H, W] per camera_map entry
    observation.state               float32 [30] (normalised if norm_stats given)
    action                          float32 [30, 14] cumulative model repr, normalised
    action_is_pad                   bool [30]
    task_id                         int32
    episode_step                    float32
    is_scripted                     float32
    advantage                       float32 (continuous, normalised)
    success/completion/stage/togo/wm targets + masks (masked when unavailable)

Sampling weights are per frame: source share x task balance x (prioritised)
``exp(clip(advantage))``. Scripted sources use a fixed advantage (default +1.0)
and are BC-only (no value targets).
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import action_repr as ar
from . import targets as vt
from .normalize import NormStats
from .store import StoreReader, list_stores
from .tasks import ACTION_DIM, ACTION_HORIZON, MAX_STAGES, NUM_TOGO, TASK_TO_ID, WM_VECTOR_DIM

logger = logging.getLogger(__name__)

DEFAULT_CAMERA_MAP = (
    ("head_rgb", "head"),
    ("front_rgb", "front"),
    ("external_rgb", "external"),
    ("left_rgb", "left_wrist"),
    ("right_rgb", "right_wrist"),
)


@dataclasses.dataclass(frozen=True)
class StoreSource:
    paths: tuple[str, ...]
    name: str = ""
    share: float = 1.0
    success_only: bool = False
    default_advantage: float | None = None
    fixed_advantage: float | None = None
    prioritized: bool = False
    weight_scale: float = 1.0
    # Constant-advantage sources (scripted BC anchors) can disable the training-time
    # neutral-token masking so the advantage token is always active/predictable.
    force_advantage_active: bool = False


@dataclasses.dataclass(frozen=True)
class SamplingConfig:
    task_balance_power: float = 0.5
    advantage_clip: tuple[float, float] = (-2.0, 2.0)


class RoboEvalDataset:
    def __init__(
        self,
        sources: Sequence[StoreSource],
        action_horizon: int = ACTION_HORIZON,
        camera_map: Sequence[tuple[str, str]] = DEFAULT_CAMERA_MAP,
        norm_stats: NormStats | None = None,
        sampling: SamplingConfig = SamplingConfig(),
        use_value_targets: bool = True,
    ):
        self.action_horizon = action_horizon
        self.norm_stats = norm_stats
        self.camera_map = tuple(camera_map)
        self.sampling = sampling
        self.use_value_targets = use_value_targets
        self.sources = list(sources)
        self.readers: List[StoreReader] = []
        self.reader_source: List[int] = []
        for si, src in enumerate(self.sources):
            roots = list_stores(src.paths)
            if not roots:
                raise FileNotFoundError(f"source {src.name or si}: no stores under {src.paths}")
            for root in roots:
                reader = StoreReader(root)
                if len(reader) == 0:
                    continue
                self.readers.append(reader)
                self.reader_source.append(si)
        if not self.readers:
            raise ValueError("RoboEvalDataset: no non-empty stores in any source.")
        # camera keys common to every store
        common = set(self.readers[0].cameras)
        for r in self.readers[1:]:
            common &= set(r.cameras)
        self.camera_map = tuple((mk, ck) for mk, ck in self.camera_map if ck in common)
        if not self.camera_map:
            raise ValueError(
                f"No camera common to all stores (found {[r.cameras for r in self.readers]}). "
                "Use the same --cameras when generating scripted data and collecting rollouts."
            )
        sizes = np.array([len(r) for r in self.readers], np.int64)
        self._offsets = np.concatenate([[0], np.cumsum(sizes)])
        self._total = int(self._offsets[-1])
        self._ep_start = [np.array([e["start"] for e in r.episodes], np.int64) for r in self.readers]
        self._ep_len = [np.array([e["length"] for e in r.episodes], np.int64) for r in self.readers]
        self._summaries: List[List[dict | None]] = []
        for r in self.readers:
            if self.use_value_targets:
                self._summaries.append([
                    vt.episode_value_summary(e, r.arrays, int(e["start"]), int(e["length"]))
                    for e in r.episodes
                ])
            else:
                self._summaries.append([None] * len(r.episodes))
        self.weights = self._compute_weights(sampling)
        logger.info(
            "RoboEvalDataset: %d stores, %d frames, %d episodes, cameras=%s",
            len(self.readers), self._total, sum(len(r.episodes) for r in self.readers),
            [ck for _, ck in self.camera_map],
        )

    def __len__(self) -> int:
        return self._total

    def _compute_weights(self, cfg: SamplingConfig) -> np.ndarray:
        w = np.zeros(self._total, np.float64)
        for si, src in enumerate(self.sources):
            ridx = [i for i, s in enumerate(self.reader_source) if s == si]
            if not ridx:
                continue
            parts = []
            fam_frames: Dict[str, float] = {}
            for i in ridx:
                r = self.readers[i]
                fw = np.zeros(len(r), np.float64)
                for e in r.episodes:
                    if src.success_only and not e.get("success", False):
                        continue
                    st, n = int(e["start"]), int(e["length"])
                    fw[st: st + n] = 1.0
                if src.prioritized:
                    if "advantage" in r.arrays:
                        adv = r.arrays["advantage"].astype(np.float64)
                        bad = ~np.isfinite(adv)
                        fw[bad] = 0.0
                        fw *= np.exp(np.clip(np.where(bad, 0.0, adv), *cfg.advantage_clip))
                    else:
                        logger.warning("source %s: prioritized but no advantage array; weight 0", src.name or si)
                        fw[:] = 0.0
                for e in r.episodes:
                    if src.success_only and not e.get("success", False):
                        continue
                    st, n = int(e["start"]), int(e["length"])
                    fam = e.get("family", "")
                    fam_frames[fam] = fam_frames.get(fam, 0.0) + float(fw[st: st + n].sum())
                parts.append((i, fw, r))
            for i, fw, r in parts:
                for e in r.episodes:
                    if src.success_only and not e.get("success", False):
                        continue
                    m = fam_frames.get(e.get("family", ""), 0.0)
                    if m > 0:
                        st, n = int(e["start"]), int(e["length"])
                        fw[st: st + n] *= m ** (-cfg.task_balance_power)
            total = sum(fw.sum() for _, fw, _ in parts)
            for i, fw, _ in parts:
                if total > 0:
                    w[self._offsets[i]: self._offsets[i + 1]] = fw / total * src.share * src.weight_scale
        if w.sum() <= 0:
            raise ValueError("RoboEvalDataset: all sampling weights are zero.")
        return w / w.sum()

    def __getstate__(self):
        d = dict(self.__dict__)
        # keep only the arrays needed by __getitem__ in worker copies
        keep = {"state", "state_gripper", "actions", "episode_index", "advantage"}
        d["readers"] = [r.with_arrays(keep) for r in self.readers]
        d["weights"] = None
        return d

    def locate(self, index: int) -> tuple[int, int, int]:
        ri = int(np.searchsorted(self._offsets, index, side="right") - 1)
        fi = int(index - self._offsets[ri])
        ei = int(self.readers[ri].arrays["episode_index"][fi])
        return ri, fi, ei

    def action_chunk(self, ri: int, fi: int, ei: int) -> tuple[np.ndarray, np.ndarray]:
        r = self.readers[ri]
        start, length = int(self._ep_start[ri][ei]), int(self._ep_len[ri][ei])
        end = start + length
        H = self.action_horizon
        a0 = min(fi, end)
        hi = min(a0 + H, end)
        raw = np.zeros((H, ACTION_DIM), np.float32)
        raw[: hi - a0] = r.arrays["actions"][a0:hi]
        pad = np.zeros(H, bool)
        if hi - a0 < H:
            pad[hi - a0:] = True
            if hi > start:
                raw[hi - a0:, ar.GRIP] = r.arrays["actions"][hi - 1, ar.GRIP]
        action = ar.to_model(raw)
        if self.norm_stats is not None:
            action = self.norm_stats.normalize_action(action)
        return action.astype(np.float32), pad

    def state(self, ri: int, fi: int) -> np.ndarray:
        r = self.readers[ri]
        state = ar.make_state(r.arrays["state"][fi], r.arrays["state_gripper"][fi])
        if self.norm_stats is not None:
            state = self.norm_stats.normalize_state(state)
        return state.astype(np.float32)

    def __getitem__(self, index: int) -> dict:
        index = int(index)
        ri, fi, ei = self.locate(index)
        r = self.readers[ri]
        src = self.sources[self.reader_source[ri]]
        ep = r.episodes[ei]
        st, n = int(ep["start"]), int(ep["length"])
        action, pad = self.action_chunk(ri, fi, ei)
        item: Dict[str, object] = {
            "observation.state": self.state(ri, fi),
            "action": action,
            "action_is_pad": pad,
            "task_id": np.int32(TASK_TO_ID[ep["family"]]),
            "episode_step": np.float32(fi - st),
            "is_scripted": np.float32(ep.get("source") == "scripted"),
            "is_demo": np.float32(ep.get("source") == "demo"),
            "advantage_always_active": np.float32(src.force_advantage_active),
        }
        for model_key, cam in self.camera_map:
            img = r.image(cam, fi)  # HWC uint8
            item[f"observation.images.{model_key}"] = np.ascontiguousarray(np.transpose(img, (2, 0, 1)))
        item.update(vt.frame_targets(self._summaries[ri][ei], fi - st, n))
        if src.fixed_advantage is not None:
            adv = float(src.fixed_advantage)
        elif "advantage" in r.arrays:
            adv = float(r.arrays["advantage"][fi])
        elif src.default_advantage is not None:
            adv = float(src.default_advantage)
        else:
            adv = 0.0
        item["advantage"] = np.float32(adv if np.isfinite(adv) else 0.0)
        return item

    def iter_chunks(self, n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        idx = rng.choice(self._total, size=min(n, self._total), replace=False, p=self.weights)
        for index in idx:
            ri, fi, ei = self.locate(int(index))
            yield self.state(ri, fi), self.action_chunk(ri, fi, ei)
