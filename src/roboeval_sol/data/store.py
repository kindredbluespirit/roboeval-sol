"""Flat episode store: numpy arrays + append-only encoded-image blobs.

Adapted from Ilia Larchenko's RoboEvalSolution (Apache-2.0, rbe_store_v1).

Layout of one store directory::

    meta.json                 format, fps, cameras, num_frames, array specs, free-form info
    episodes.json             one dict per episode: start, length, family, variation, success, ...
    arrays/<name>.npy         per-frame arrays, first axis = frame
    images/<cam>.bin          concatenated encoded images (JPEG/PNG), frame order
    images/<cam>.offsets.npy  int64 [num_frames + 1] byte offsets into <cam>.bin

Only numpy (+ optional cv2 for decoding) is imported so both the training venv
and the simulator venv can use this module.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

FORMAT = "rbe_store_v1"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


class StoreWriter:
    """Append episodes to a store (an existing one in `root` is overwritten)."""

    def __init__(
        self,
        root: str | Path,
        cameras: Sequence[str],
        fps: int = 20,
        info: Optional[Dict[str, Any]] = None,
    ):
        self.root = Path(root)
        (self.root / "arrays").mkdir(parents=True, exist_ok=True)
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        self.cameras = list(cameras)
        self.fps = fps
        self.info = dict(info or {})
        self._arrays: Dict[str, List[np.ndarray]] = {}
        self._episodes: List[Dict[str, Any]] = []
        self._num_frames = 0
        self._bins = {c: open(self.root / "images" / f"{c}.bin", "wb") for c in self.cameras}
        self._offsets = {c: [0] for c in self.cameras}

    @property
    def num_frames(self) -> int:
        return self._num_frames

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    def add_episode(
        self,
        arrays: Dict[str, np.ndarray],
        images: Dict[str, Sequence[bytes]],
        episode_info: Dict[str, Any],
    ) -> int:
        """Add one episode. ``arrays[name]`` has the frame axis first; ``images[cam]`` is a
        list of encoded images (one per frame). Returns the episode index within this store."""
        lengths = {k: len(v) for k, v in arrays.items()} | {c: len(images[c]) for c in self.cameras}
        n = next(iter(lengths.values()))
        if any(v != n for v in lengths.values()):
            raise ValueError(f"inconsistent episode lengths: {lengths}")
        if self._episodes and set(arrays) | {"episode_index", "frame_index"} != set(self._arrays):
            raise ValueError(f"array keys changed: {sorted(arrays)} vs {sorted(self._arrays)}")
        ep_idx = len(self._episodes)
        for k, v in arrays.items():
            self._arrays.setdefault(k, []).append(np.asarray(v))
        self._arrays.setdefault("episode_index", []).append(np.full(n, ep_idx, np.int32))
        self._arrays.setdefault("frame_index", []).append(np.arange(n, dtype=np.int32))
        for c in self.cameras:
            f, offs = self._bins[c], self._offsets[c]
            for b in images[c]:
                f.write(b)
                offs.append(offs[-1] + len(b))
        info = dict(episode_info)
        info.update(episode_index=ep_idx, start=self._num_frames, length=n)
        self._episodes.append(info)
        self._num_frames += n
        return ep_idx

    def flush(self) -> None:
        """Make all episodes added so far visible to readers."""
        for f in self._bins.values():
            f.flush()
        for c in self.cameras:
            _atomic_save_npy(self.root / "images" / f"{c}.offsets.npy", np.asarray(self._offsets[c], np.int64))
        specs = {}
        for k, parts in self._arrays.items():
            arr = np.concatenate(parts) if parts else np.zeros((0,))
            self._arrays[k] = [arr]
            _atomic_save_npy(self.root / "arrays" / f"{k}.npy", arr)
            specs[k] = {"shape": list(arr.shape[1:]), "dtype": str(arr.dtype)}
        _atomic_write_text(self.root / "episodes.json", json.dumps(self._episodes, default=_json_default))
        meta = {
            "format": FORMAT,
            "fps": self.fps,
            "cameras": self.cameras,
            "num_frames": self._num_frames,
            "num_episodes": len(self._episodes),
            "arrays": specs,
            "info": self.info,
        }
        _atomic_write_text(self.root / "meta.json", json.dumps(meta, indent=1, default=_json_default))

    def close(self) -> None:
        self.flush()
        for f in self._bins.values():
            f.close()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


class StoreReader:
    """Read-only view of a store. Picklable; memmaps are opened lazily per process."""

    def __init__(self, root: str | Path, load_arrays: bool = True):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"{self.root}: not a {FORMAT} store")
        self.episodes: List[Dict[str, Any]] = json.loads((self.root / "episodes.json").read_text())
        self.num_frames = int(self.meta["num_frames"])
        self.cameras = list(self.meta["cameras"])
        self.arrays: Dict[str, np.ndarray] = {}
        if load_arrays:
            for k in self.meta["arrays"]:
                self.arrays[k] = np.load(self.root / "arrays" / f"{k}.npy")[: self.num_frames]
        self._mm: Dict[str, np.memmap] = {}
        self._offsets: Dict[str, np.ndarray] = {}

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_mm"], d["_offsets"] = {}, {}
        return d

    def __len__(self) -> int:
        return self.num_frames

    def with_arrays(self, keys: Iterable[str]) -> "StoreReader":
        keys = set(keys)
        r = copy.copy(self)
        r.arrays = {k: v for k, v in self.arrays.items() if k in keys}
        r._mm, r._offsets = {}, {}
        return r

    def _open(self, cam: str):
        if cam not in self._mm:
            self._offsets[cam] = np.load(self.root / "images" / f"{cam}.offsets.npy")
            self._mm[cam] = np.memmap(self.root / "images" / f"{cam}.bin", dtype=np.uint8, mode="r")
        return self._mm[cam], self._offsets[cam]

    def image_bytes(self, cam: str, frame: int) -> np.ndarray:
        mm, offs = self._open(cam)
        return mm[offs[frame]: offs[frame + 1]]

    def image(self, cam: str, frame: int) -> np.ndarray:
        """Decoded RGB uint8 [H, W, 3]."""
        import cv2

        buf = np.asarray(self.image_bytes(cam, frame))
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot decode {self.root}/{cam}[{frame}]")
        return img[..., ::-1]


def write_array(root: str | Path, name: str, arr: np.ndarray) -> None:
    """Add or replace a per-frame array of an existing (closed) store, e.g. 'advantage'."""
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text())
    arr = np.asarray(arr)
    if len(arr) != meta["num_frames"]:
        raise ValueError(f"{name}: {len(arr)} rows, store has {meta['num_frames']} frames")
    _atomic_save_npy(root / "arrays" / f"{name}.npy", arr)
    meta["arrays"][name] = {"shape": list(arr.shape[1:]), "dtype": str(arr.dtype)}
    _atomic_write_text(root / "meta.json", json.dumps(meta, indent=1, default=_json_default))


def encode_jpeg(rgb: np.ndarray, quality: int = 95) -> bytes:
    """Encode an RGB uint8 [H, W, 3] (or CHW) image as JPEG bytes."""
    import cv2

    if rgb.ndim == 3 and rgb.shape[0] == 3 and rgb.shape[-1] != 3:
        rgb = np.transpose(rgb, (1, 2, 0))
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("jpeg encode failed")
    return buf.tobytes()


def list_stores(paths: Iterable[str | Path]) -> List[Path]:
    """Expand directories into store roots (a dir with meta.json, or its children that have one)."""
    out = []
    for p in paths:
        p = Path(p)
        if (p / "meta.json").exists():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(q.parent for q in p.glob("*/meta.json")))
    return out


def merge_stores(
    shard_roots: Sequence[str | Path],
    out_root: str | Path,
    *,
    info: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
) -> Path:
    """Merge shard stores into a single store at ``out_root`` (atomic via temp dir rename).

    All shards must share fps, cameras, array keys/shapes/dtypes and be readable.
    Episode metadata is preserved; ``episode_index``/``frame_index`` are regenerated.
    """
    shard_roots = [Path(p) for p in shard_roots]
    if not shard_roots:
        raise ValueError("merge_stores: no shard stores")
    out_root = Path(out_root)
    if out_root.exists() and not overwrite:
        raise ValueError(f"merge_stores: {out_root} exists")
    readers = [StoreReader(r, load_arrays=True) for r in shard_roots]
    base = readers[0]
    cameras = list(base.cameras)
    fps = int(base.meta["fps"])
    array_specs = {
        k: v for k, v in base.meta["arrays"].items() if k not in ("episode_index", "frame_index")
    }
    for r in readers[1:]:
        if list(r.cameras) != cameras:
            raise ValueError(f"merge_stores: camera mismatch {r.cameras} vs {cameras}")
        if int(r.meta["fps"]) != fps:
            raise ValueError(f"merge_stores: fps mismatch {r.meta['fps']} vs {fps}")
        specs = {k: v for k, v in r.meta["arrays"].items() if k not in ("episode_index", "frame_index")}
        if specs != array_specs:
            raise ValueError(f"merge_stores: array schema mismatch in {r.root}")
    merged_info = dict(base.meta.get("info", {}))
    if info:
        merged_info.update(info)

    tmp = out_root.with_name(out_root.name + ".merging")
    if tmp.exists():
        shutil_rmtree(tmp)
    writer = StoreWriter(tmp, cameras=cameras, fps=fps, info=merged_info)
    try:
        for r in readers:
            for ep in r.episodes:
                start, length = int(ep["start"]), int(ep["length"])
                arrays = {
                    k: r.arrays[k][start : start + length] for k in array_specs
                }
                images = {
                    c: [bytes(r.image_bytes(c, f)) for f in range(start, start + length)]
                    for c in cameras
                }
                ep_info = {
                    k: v for k, v in ep.items()
                    if k not in ("episode_index", "start", "length")
                }
                writer.add_episode(arrays, images, ep_info)
        writer.close()
    except BaseException:
        try:
            writer.close()
        except Exception:
            pass
        shutil_rmtree(tmp)
        raise
    if out_root.exists():
        shutil_rmtree(out_root)
    os.replace(tmp, out_root)
    return out_root


def shutil_rmtree(path: Path) -> None:
    import shutil

    if path.exists():
        shutil.rmtree(path)


def validate_store(root: str | Path) -> List[str]:
    """Return a list of validation errors for a store (empty list means valid)."""
    root = Path(root)
    errors: List[str] = []
    meta_path = root / "meta.json"
    if not meta_path.exists():
        return [f"{root}: missing meta.json"]
    try:
        meta = json.loads(meta_path.read_text())
    except Exception as e:  # noqa: BLE001
        return [f"{root}: unreadable meta.json: {e}"]
    if meta.get("format") != FORMAT:
        errors.append(f"{root}: unexpected format {meta.get('format')!r}")
    num_frames = int(meta.get("num_frames", -1))
    num_episodes = int(meta.get("num_episodes", -1))
    if num_frames < 0:
        errors.append(f"{root}: negative num_frames")
    cameras = list(meta.get("cameras", []))
    for k, spec in meta.get("arrays", {}).items():
        p = root / "arrays" / f"{k}.npy"
        if not p.exists():
            errors.append(f"{root}: missing array {k}")
            continue
        try:
            arr = np.load(p, mmap_mode="r")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{root}: unreadable array {k}: {e}")
            continue
        if len(arr) != num_frames:
            errors.append(f"{root}: array {k} has {len(arr)} rows, expected {num_frames}")
        if list(arr.shape[1:]) != list(spec.get("shape", [])):
            errors.append(f"{root}: array {k} shape {arr.shape[1:]} != {spec.get('shape')}")
        if str(arr.dtype) != str(spec.get("dtype")):
            errors.append(f"{root}: array {k} dtype {arr.dtype} != {spec.get('dtype')}")
    for c in cameras:
        bin_p = root / "images" / f"{c}.bin"
        off_p = root / "images" / f"{c}.offsets.npy"
        if not bin_p.exists() or not off_p.exists():
            errors.append(f"{root}: missing image files for camera {c}")
            continue
        try:
            offs = np.load(off_p)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{root}: unreadable offsets for {c}: {e}")
            continue
        if len(offs) != num_frames + 1:
            errors.append(f"{root}: {c} offsets length {len(offs)} != {num_frames + 1}")
        elif num_frames >= 0:
            if int(offs[0]) != 0:
                errors.append(f"{root}: {c} offsets[0] != 0")
            if np.any(np.diff(offs) < 0):
                errors.append(f"{root}: {c} offsets not monotonic")
            size = bin_p.stat().st_size
            if int(offs[-1]) > size:
                errors.append(f"{root}: {c} last offset {int(offs[-1])} > bin size {size}")
    eps_path = root / "episodes.json"
    if not eps_path.exists():
        errors.append(f"{root}: missing episodes.json")
        return errors
    try:
        episodes = json.loads(eps_path.read_text())
    except Exception as e:  # noqa: BLE001
        errors.append(f"{root}: unreadable episodes.json: {e}")
        return errors
    if len(episodes) != num_episodes:
        errors.append(f"{root}: episodes.json has {len(episodes)} entries, meta says {num_episodes}")
    cursor = 0
    for i, ep in enumerate(episodes):
        start, length = int(ep.get("start", -1)), int(ep.get("length", -1))
        if start != cursor:
            errors.append(f"{root}: episode {i} starts at {start}, expected {cursor}")
        if length <= 0:
            errors.append(f"{root}: episode {i} non-positive length {length}")
        if ep.get("episode_index") != i:
            errors.append(f"{root}: episode {i} episode_index {ep.get('episode_index')}")
        cursor = start + max(length, 0)
    if cursor != num_frames:
        errors.append(f"{root}: episodes cover {cursor} frames, meta says {num_frames}")
    return errors
