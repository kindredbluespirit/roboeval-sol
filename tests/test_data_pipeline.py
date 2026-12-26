"""CPU tests for the data layer: action repr, stores, targets, normalization, dataset, advantages."""

from __future__ import annotations

import numpy as np
import pytest

from roboeval_sol.data import action_repr as ar
from roboeval_sol.data.advantages import compute_advantages
from roboeval_sol.data.dataset import RoboEvalDataset, StoreSource
from roboeval_sol.data.normalize import NormStats, compute_norm_stats
from roboeval_sol.data.store import (
    StoreReader,
    StoreWriter,
    encode_jpeg,
    list_stores,
    merge_stores,
    validate_store,
    write_array,
)
from roboeval_sol.data.targets import frame_targets, episode_value_summary, togo_targets
from roboeval_sol.data.tasks import STAGE_COUNT


def _actions(T: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.zeros((T, 14), np.float32)
    a[:, 0:6] = rng.normal(0, 0.01, (T, 6))
    a[:, 6:12] = rng.normal(0, 0.01, (T, 6))
    a[:, 12:14] = rng.integers(0, 2, (T, 2))
    return a


def test_action_repr_roundtrip_and_state():
    a = _actions(30, seed=1)
    c = ar.to_model(a)
    b = ar.to_env(c)
    assert c.shape == a.shape and b.shape == a.shape
    np.testing.assert_allclose(b, a, atol=1e-5)
    # batched chunks
    batch = np.stack([a, _actions(30, seed=2)], 0)
    np.testing.assert_allclose(ar.to_env(ar.to_model(batch)), batch, atol=1e-5)
    # large rotations
    big = _actions(10, seed=3)
    big[:, 3:6] *= 30.0
    np.testing.assert_allclose(ar.to_env(ar.to_model(big)), big, atol=1e-4)
    proprio = np.arange(36, dtype=np.float32)
    grippers = np.array([0.2, 0.8], np.float32)
    st = ar.make_state(proprio, grippers)
    assert st.shape == (30,)
    np.testing.assert_allclose(st[:14], proprio[np.r_[0:7, 9:16]])
    np.testing.assert_allclose(st[14:16], grippers)


def _write_store(
    root,
    *,
    cameras=("head",),
    T=12,
    source="rollout",
    success=True,
    seed=0,
    family="LiftPot",
    advantage=None,
):
    rng = np.random.default_rng(seed)
    h = w = 8
    if source == "scripted":
        arrays = {
            "state": rng.normal(size=(T, 36)).astype(np.float32),
            "state_gripper": rng.uniform(0, 1, size=(T, 2)).astype(np.float32),
            "actions": _actions(T, seed),
        }
    else:
        arrays = {
            "state": rng.normal(size=(T, 36)).astype(np.float32),
            "state_gripper": rng.uniform(0, 1, size=(T, 2)).astype(np.float32),
            "actions": _actions(T, seed),
            "outcome": np.linspace(0.0, 0.7 if success else 0.2, T).astype(np.float32),
            "stage_flags": np.zeros((T, 5), np.float32),
            "metrics_run": np.zeros((T, 11), np.float32),
            "pred_success": np.linspace(0.1, 0.9, T).astype(np.float32),
            "pred_completion": np.linspace(0.0, 1.0, T).astype(np.float32),
            "pred_stage": np.full((T, 5), 0.5, np.float32),
            "pred_togo": np.zeros((T, 11), np.float32),
        }
        arrays["stage_flags"][T // 2:, 0] = 1.0
    if advantage is not None:
        arrays["advantage"] = np.asarray(advantage, np.float32)
    images = {
        c: [encode_jpeg(np.full((h, w, 3), (i * 17) % 255, np.uint8)) for i in range(T)]
        for c in cameras
    }
    ep = {
        "family": family,
        "variation": "PositionAndOrientation",
        "source": source,
        "success": bool(success),
        "termination": "success" if success else "budget",
        "steps": T,
        "terminal_outcome": 0.7 if success else 0.2,
        "metrics": {
            "success": float(success), "tp": 1.0 if success else 0.0,
            "cpl": 1.0, "jpl": 5.0, "opl": 2.0, "scc": 0.0, "ecc": 0.0, "sc": 0.0,
            "mjj": 100.0, "mcj": 20.0, "bavd": 0.5, "bgvd": 0.02, "ct": T / 20.0,
            "tl": float(T),
        },
    }
    w = StoreWriter(root, cameras=cameras, fps=20)
    w.add_episode(arrays, images, ep)
    w.close()
    return root


def test_store_roundtrip_and_write_array(tmp_path):
    root = _write_store(tmp_path / "store", advantage=np.linspace(-1, 1, 12))
    roots = list_stores([tmp_path])
    assert roots == [root]
    r = StoreReader(root)
    assert len(r) == 12 and len(r.episodes) == 1
    assert r.arrays["actions"].shape == (12, 14)
    np.testing.assert_allclose(r.arrays["advantage"], np.linspace(-1, 1, 12))
    img = r.image("head", 3)
    assert img.shape == (8, 8, 3) and img.dtype == np.uint8
    write_array(root, "advantage", np.zeros(12, np.float32))
    assert np.all(StoreReader(root).arrays["advantage"] == 0)
    with pytest.raises(ValueError):
        write_array(root, "advantage", np.zeros(3))


def test_merge_stores_and_validate(tmp_path):
    s0 = _write_store(tmp_path / "s0", T=12, seed=0, success=True)
    s1 = _write_store(tmp_path / "s1", T=7, seed=1, success=False)
    assert validate_store(s0) == [] and validate_store(s1) == []
    out = merge_stores([s0, s1], tmp_path / "merged", info={"workers": 2})
    assert validate_store(out) == []
    r = StoreReader(out)
    assert len(r.episodes) == 2
    assert [int(e["length"]) for e in r.episodes] == [12, 7]
    assert [bool(e["success"]) for e in r.episodes] == [True, False]
    assert len(r) == 19
    assert r.meta["info"]["workers"] == 2
    np.testing.assert_allclose(r.arrays["actions"][:12], StoreReader(s0).arrays["actions"])
    assert r.image("head", 0).shape == (8, 8, 3)
    # schema mismatch is rejected
    s2 = _write_store(tmp_path / "s2", T=5, cameras=("head", "front"), seed=2)
    with pytest.raises(ValueError):
        merge_stores([s0, s2], tmp_path / "bad")
    # validation reports a corrupted store
    bad = tmp_path / "badcopy"
    import shutil as _sh

    _sh.copytree(s0, bad)
    meta = bad / "meta.json"
    meta.write_text(meta.read_text().replace('"num_frames": 12', '"num_frames": 99'))
    assert validate_store(bad)


def test_targets_and_masks():
    T = 12
    arrays = {
        "metrics_run": np.tile(np.arange(11, dtype=np.float32), (T, 1)),
        "stage_flags": np.zeros((T, 5), np.float32),
    }
    arrays["stage_flags"][6:, 0] = 1.0
    ep = {
        "family": "LiftPot", "source": "rollout", "success": True, "termination": "success",
        "steps": T, "metrics": {k: 2.0 for k in ("cpl", "jpl", "opl", "scc", "ecc", "sc", "mjj", "mcj", "bavd", "bgvd")},
    }
    summary = episode_value_summary(ep, arrays, 0, T)
    assert summary is not None
    assert summary["stage_mask"].tolist() == [True, True, True, True, False]
    assert summary["togo"].shape == (T + 1, 11)
    assert np.all(summary["togo"] >= 0) and np.all(summary["togo"] <= 5.0)
    assert np.all(summary["togo"][-1] == 0)
    t0 = frame_targets(summary, 0, T)
    assert t0["success_target"] == 1.0
    assert t0["completion_target"] == 0.0
    assert t0["wm_vector_mask"].sum() == 1 + STAGE_COUNT["LiftPot"] + 11
    assert t0["togo_mask"].all()
    # scripted episodes are BC-only: all value targets masked
    scripted = episode_value_summary({**ep, "source": "scripted"}, arrays, 0, T)
    assert scripted is None
    assert np.isnan(frame_targets(None, 0, T)["success_target"])
    # failed episode has zero completion
    failed = episode_value_summary({**ep, "success": False, "termination": "budget"}, arrays, 0, T)
    ft = frame_targets(failed, 0, T)
    assert ft["success_target"] == 0.0 and ft["completion_target"] == 0.0


def test_normalize_stats_roundtrip(tmp_path):
    store = _write_store(tmp_path / "store", seed=1)
    stats = compute_norm_stats([store], max_frames=100, max_action_chunks=10)
    assert stats.state_mean.shape == (30,)
    assert stats.action_mean.shape == (14,)
    assert np.all(np.isfinite(stats.state_mean)) and np.all(stats.action_std > 0)
    p = tmp_path / "stats.json"
    stats.save(p)
    loaded = NormStats.load(p)
    np.testing.assert_allclose(loaded.state_mean, stats.state_mean)
    a = _actions(5, seed=4)
    c = ar.to_model(a)
    np.testing.assert_allclose(stats.unnormalize_action(stats.normalize_action(c)), c, atol=1e-4)


def test_dataset_items_masks_and_prioritized_weights(tmp_path):
    scripted = _write_store(tmp_path / "scripted", T=10, source="scripted", seed=1)
    adv = np.linspace(-1.0, 1.0, 12, dtype=np.float32)
    rollout = _write_store(tmp_path / "rollout", T=12, source="rollout", seed=2, advantage=adv)
    stats = compute_norm_stats([scripted, rollout], max_frames=100, max_action_chunks=10)
    sources = [
        StoreSource(paths=(str(scripted),), name="scripted", fixed_advantage=1.0, weight_scale=10.0,
                    force_advantage_active=True),
        StoreSource(paths=(str(rollout),), name="rollouts", prioritized=True, weight_scale=12.0),
    ]
    ds = RoboEvalDataset(sources, norm_stats=stats, use_value_targets=True)
    assert len(ds) == 22
    assert ds.camera_map == (("head_rgb", "head"),)
    assert ds.weights.shape == (22,) and ds.weights.sum() == pytest.approx(1.0)
    # positive advantages get more sampling weight than negative ones
    assert ds.weights[10 + 11] > ds.weights[10 + 0]
    s_item = ds[0]
    assert s_item["observation.images.head_rgb"].shape == (3, 8, 8)
    assert s_item["action"].shape == (30, 14)
    assert s_item["action_is_pad"].sum() > 0  # chunk runs past the episode end
    assert s_item["task_id"] == 0
    assert s_item["advantage"] == pytest.approx(1.0)
    assert s_item["advantage_always_active"] == pytest.approx(1.0)
    assert np.isnan(s_item["success_target"])
    assert not s_item["stage_mask"].any() and not s_item["wm_vector_mask"].any()
    r_item = ds[12]  # rollout episode, frame 2
    assert r_item["advantage"] == pytest.approx(adv[2])
    assert r_item["advantage_always_active"] == pytest.approx(0.0)
    assert r_item["success_target"] == pytest.approx(1.0)
    assert r_item["wm_vector_mask"].any()
    assert r_item["stage_mask"][:4].all() and not r_item["stage_mask"][4]
    assert r_item["observation.state"].shape == (30,)


def test_compute_advantages_writes_normalized_array(tmp_path):
    rollout = _write_store(tmp_path / "rollout", T=12, source="rollout", seed=3)
    scripted = _write_store(tmp_path / "scripted", T=8, source="scripted", seed=4)
    result = compute_advantages([rollout, scripted], pos_threshold=0.0, clip=2.0)
    assert result["frames"] == 12
    r = StoreReader(rollout)
    assert "advantage" in r.arrays
    a = r.arrays["advantage"]
    assert a.shape == (12,) and np.isfinite(a).all() and np.abs(a).max() <= 2.0
    assert "advantage" not in StoreReader(scripted).arrays


def test_compute_advantages_default_zero_baseline_separates_success(tmp_path):
    good = _write_store(tmp_path / "good", T=12, success=True, seed=1)
    bad = _write_store(tmp_path / "bad", T=12, success=False, seed=2)
    compute_advantages([good, bad])  # default: zero value baseline
    a_good = StoreReader(good).arrays["advantage"]
    a_bad = StoreReader(bad).arrays["advantage"]
    assert a_good.mean() > a_bad.mean()
    # explicit pred-value baseline uses recorded heads and gives a different result
    compute_advantages([good, bad], use_pred_value=True)
    assert not np.allclose(StoreReader(good).arrays["advantage"], a_good)


def test_dataset_rollout_success_only_zeroes_failed_episode_weights(tmp_path):
    scripted = _write_store(tmp_path / "scripted", T=6, source="scripted", seed=10)
    failed = _write_store(tmp_path / "failed", T=12, source="rollout", seed=11, success=False,
                          advantage=np.zeros(12, np.float32))
    ok = _write_store(tmp_path / "ok", T=8, source="rollout", seed=12, success=True,
                      advantage=np.zeros(8, np.float32))
    stats = compute_norm_stats([scripted], max_frames=100, max_action_chunks=10)
    ds = RoboEvalDataset(
        sources=[
            StoreSource(paths=(str(scripted),), name="scripted", fixed_advantage=1.0, weight_scale=6.0),
            StoreSource(paths=(str(failed), str(ok)), name="rollouts", prioritized=True,
                        success_only=True, weight_scale=8.0),
        ],
        norm_stats=stats,
        use_value_targets=True,
    )
    # scripted 6 + failed 12 + ok 8; failed frames have zero sampling weight
    assert len(ds) == 26
    assert np.all(ds.weights[6:18] == 0.0)
    assert np.all(ds.weights[18:26] > 0.0)
    assert ds.weights.sum() == pytest.approx(1.0)


def test_score_reward_gradient_at_human_reference():
    from roboeval_sol.data import score_reward as sr

    ref = sr.HUMAN_REFERENCE["LiftPot"]
    mbar = [1.0, 1.0] + [ref[k] for k in sr.BEHAVIOUR]
    s, g = sr.task_score_and_grad("LiftPot", mbar)
    assert s == pytest.approx(1.0)
    assert g[sr.MI["success"]] == pytest.approx(0.7)
    assert g[sr.MI["tp"]] == pytest.approx(0.3)
    for k in sr.BEHAVIOUR:
        assert g[sr.MI[k]] == pytest.approx(0.0, abs=1e-9)


def test_score_exact_advantages_and_increment_reconcile(tmp_path):
    from roboeval_sol.data import score_reward as sr

    root = tmp_path / "rollout_exact"
    T = 5
    m_run = np.zeros((T, 13), np.float32)
    m_run[:, sr.MI["ct"]] = np.arange(1, T + 1) / 20.0
    m_run[:, sr.MI["success"]] = [0, 0, 0, 0, 1]
    m_run[:, sr.MI["cpl"]] = np.linspace(0.1, 0.5, T)
    m_run[:, sr.MI["jpl"]] = np.linspace(0.2, 1.0, T)
    m_run[:, sr.MI["opl"]] = np.linspace(0.1, 0.5, T)
    stage_flags = np.zeros((T, 5), np.float32)
    stage_flags[2:, 0] = 1.0  # one of 4 stages
    arrays = {
        "state": np.zeros((T, 36), np.float32),
        "state_gripper": np.zeros((T, 2), np.float32),
        "actions": _actions(T, 4),
        "outcome": np.zeros(T, np.float32),
        "stage_flags": stage_flags,
        "metrics_run": np.zeros((T, 11), np.float32),
        "m_run": m_run,
        "rb_counts": np.zeros((T, 3), np.float32),
        "ev_acc": np.zeros((T, 8), np.float64),
        "pred_success": np.linspace(0.1, 0.9, T).astype(np.float32),
        "pred_completion": np.linspace(0.0, 1.0, T).astype(np.float32),
        "pred_stage": np.full((T, 5), 0.5, np.float32),
        "pred_togo": np.zeros((T, 11), np.float32),
    }
    metrics = {
        "success": 1.0, "tp": 0.25, "cpl": 0.5, "jpl": 1.0, "opl": 0.5, "ct": T / 20.0,
        "scc": 0.0, "ecc": 0.0, "sc": 0.0, "mjj": 0.0, "mcj": 0.0, "bavd": 0.0, "bgvd": 0.0,
    }
    incr = sr.step_increments(arrays, {"family": "LiftPot", "termination": "success",
                                      "budget_steps": 200, "stage_count": 4,
                                      "stage_flags_reset": [0] * 5, "t0": 0})
    np.testing.assert_allclose(incr.sum(0), sr._as_vec(metrics), atol=1e-6)
    images = {"head": [encode_jpeg(np.zeros((8, 8, 3), np.uint8), 90) for _ in range(T)]}
    w = StoreWriter(root, cameras=["head"])
    w.add_episode(arrays, images, {
        "family": "LiftPot", "variation": "PositionAndOrientation", "source": "rollout",
        "seed": 1, "rollout": 0, "success": True, "termination": "success",
        "steps": T, "max_steps": 200, "budget_steps": 200, "stage_count": 4,
        "stage_flags_reset": [0] * 5, "t0": 0, "metrics": metrics,
    })
    w.close()
    res = compute_advantages([root], score_exact=True, completion_weight=0.3)
    assert res["score_exact"] and res["frames"] == T
    a = StoreReader(root).arrays["advantage"]
    assert a.shape == (T,) and np.isfinite(a).all()
    assert np.std(a) > 0
