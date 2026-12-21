"""Batch collation and policy config/checkpoint helpers for the training scripts."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from roboeval_sol.data.normalize import NormStats
from roboeval_sol.data.store import list_stores
from roboeval_sol.data.tasks import ACTION_DIM, STATE_DIM
from roboeval_sol.policies.smolvla_roboeval import SmolVLARoboEvalConfig, SmolVLARoboEvalPolicy


def collate_items(items: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Stack numpy items into a batched tensor dict."""
    batch: dict[str, torch.Tensor] = {}
    keys = items[0].keys()
    for key in keys:
        vals = [np.asarray(item[key]) for item in items]
        arr = np.stack(vals, axis=0)
        if arr.dtype == np.uint8:
            batch[key] = torch.from_numpy(arr)
        elif arr.dtype == np.bool_:
            batch[key] = torch.from_numpy(arr)
        elif key == "task_id":
            batch[key] = torch.from_numpy(arr.astype(np.int64))
        else:
            batch[key] = torch.from_numpy(arr.astype(np.float32))
    return batch


def image_hw_from_stores(paths: Sequence[str | Path]) -> tuple[int, int]:
    roots = list_stores(paths)
    if not roots:
        raise FileNotFoundError(f"No stores found under {list(paths)}")
    from roboeval_sol.data.store import StoreReader

    r = StoreReader(roots[0], load_arrays=False)
    if not r.cameras:
        raise ValueError(f"Store {roots[0]} has no cameras")
    img = r.image(r.cameras[0], 0)
    return int(img.shape[0]), int(img.shape[1])


def make_policy_config(
    model_keys: Sequence[str],
    image_hw: tuple[int, int],
    *,
    device: str = "cpu",
    load_vlm_weights: bool = True,
    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    extra: dict[str, Any] | None = None,
) -> SmolVLARoboEvalConfig:
    h, w = image_hw
    input_features = {
        f"{OBS_IMAGES}.{key}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, h, w))
        for key in model_keys
    }
    input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,))
    output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))}
    kwargs: dict[str, Any] = dict(
        input_features=input_features,
        output_features=output_features,
        image_keys=tuple(model_keys),
        resize_imgs_with_padding=(h, w),
        load_vlm_weights=load_vlm_weights,
        vlm_model_name=vlm_model_name,
        device=device,
    )
    if extra:
        kwargs.update(extra)
    return SmolVLARoboEvalConfig(**kwargs)


def save_checkpoint(
    policy: SmolVLARoboEvalPolicy,
    norm_stats: NormStats,
    ckpt_dir: str | Path,
    *,
    step: int,
) -> Path:
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        policy.save_pretrained(tmp)
        norm_stats.save(tmp / "norm_stats.json")
        (tmp / "STEP").write_text(f"{int(step)}\n")
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        os.replace(tmp, ckpt_dir)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    return ckpt_dir


def publish_latest(run_dir: str | Path, ckpt_dir: str | Path) -> None:
    run_dir = Path(run_dir)
    pdir = run_dir / "policies"
    pdir.mkdir(parents=True, exist_ok=True)
    tmp = pdir / "LATEST.tmp"
    tmp.write_text(Path(ckpt_dir).name + "\n")
    tmp.replace(pdir / "LATEST")


def latest_checkpoint(run_dir: str | Path) -> Path | None:
    pdir = Path(run_dir) / "policies"
    latest = pdir / "LATEST"
    if latest.exists():
        name = latest.read_text().strip()
        c = pdir / name
        if c.is_dir() and (c / "config.json").exists():
            return c
    cands = sorted(
        (p for p in pdir.glob("step_*") if p.is_dir() and (p / "config.json").exists()),
        key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1,
    )
    return cands[-1] if cands else None


def load_policy_and_stats(checkpoint_dir: str | Path, device: str = "cpu"):
    ckpt = Path(checkpoint_dir)
    policy = SmolVLARoboEvalPolicy.from_pretrained(ckpt)
    policy = policy.to(device)
    stats_path = ckpt / "norm_stats.json"
    norm_stats = NormStats.load(stats_path) if stats_path.exists() else None
    return policy, norm_stats
