"""Action/state representations shared by data generation, training and inference.

Adapted from Ilia Larchenko's RoboEvalSolution (Apache-2.0). Implemented in
numpy only (no scipy) so the training and simulator environments share it.

Env action (ee-delta mode, 14-D):
    [L dpos(3), L drotvec(3), R dpos(3), R drotvec(3), L grip, R grip]
The env composes each step's delta onto FK(ctrl) (the commanded joint targets):
    pos' = pos + dpos ;  R' = R(drotvec) * R      (world-frame left multiplication)
Gripper commands are absolute: 0 = open, 1 = close.

Model action representation ("cumulative"): pose of step k relative to the
commanded pose at chunk start, i.e. the composition of deltas 0..k.
"""

from __future__ import annotations

import numpy as np

ACTION_DIM = 14
POSE_SLICES = ((0, 3, 3, 6), (6, 9, 9, 12))  # (pos_lo, pos_hi, rot_lo, rot_hi) per arm
GRIP = slice(12, 14)


def _skew(v: np.ndarray) -> np.ndarray:
    """[..., 3] -> [..., 3, 3]."""
    z = np.zeros(v.shape[:-1])
    return np.stack([
        np.stack([z, -v[..., 2], v[..., 1]], axis=-1),
        np.stack([v[..., 2], z, -v[..., 0]], axis=-1),
        np.stack([-v[..., 1], v[..., 0], z], axis=-1),
    ], axis=-2)


def _rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    rv = np.asarray(rv, np.float64)
    theta = np.linalg.norm(rv, axis=-1)
    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)
    k = rv / safe_theta[..., None]
    K = _skew(k)
    eye = np.broadcast_to(np.eye(3), rv.shape[:-1] + (3, 3)).copy()
    R = eye + np.sin(theta)[..., None, None] * K + (1.0 - np.cos(theta))[..., None, None] * (K @ K)
    Ks = _skew(rv)
    R_small = eye + Ks + 0.5 * (Ks @ Ks)
    return np.where(small[..., None, None], R_small, R)


def _near_pi_rotvec(m: np.ndarray, theta: float) -> np.ndarray:
    diag = np.maximum((np.diag(m) + 1.0) / 2.0, 0.0)
    i = int(np.argmax(diag))
    axis = np.zeros(3)
    axis[i] = np.sqrt(max(diag[i], 0.0))
    if axis[i] < 1e-8:
        return np.zeros(3)
    for j in range(3):
        if j == i:
            continue
        val = (m[i, j] + m[j, i]) / (4.0 * axis[i])
        axis[j] = val
    n = np.linalg.norm(axis)
    if n > 1e-8:
        axis /= n
    return axis * theta


def _matrix_to_rotvec(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, np.float64)
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    theta = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    v = 0.5 * np.stack([
        m[..., 2, 1] - m[..., 1, 2],
        m[..., 0, 2] - m[..., 2, 0],
        m[..., 1, 0] - m[..., 0, 1],
    ], axis=-1)
    small = theta < 1e-5
    sin_th = np.sin(theta)
    general = v * (theta / np.where(small, 1.0, sin_th))[..., None]
    small_rv = v * (1.0 + theta ** 2 / 6.0)[..., None]
    out = np.where(small[..., None], small_rv, general)
    near_pi = theta > np.pi - 1e-4
    if np.any(near_pi):
        idxs = np.argwhere(near_pi)
        for idx in idxs:
            idx = tuple(idx)
            out[idx] = _near_pi_rotvec(m[idx], float(theta[idx]))
    return out


def delta_to_cumulative(a: np.ndarray) -> np.ndarray:
    """[..., H, 14] per-step deltas -> [..., H, 14] cumulative relative poses."""
    a = np.asarray(a, dtype=np.float64)
    orig = a.shape
    flat = a.reshape(-1, orig[-2], ACTION_DIM)
    outs = []
    for x in flat:
        H = len(x)
        out = x.copy()
        rv = np.stack([x[:, r0:r1] for _, _, r0, r1 in POSE_SLICES], axis=1)  # [H, 2, 3]
        mats = _rotvec_to_matrix(rv.reshape(-1, 3)).reshape(H, 2, 3, 3)
        cum = np.empty_like(mats)
        acc = np.broadcast_to(np.eye(3), (2, 3, 3)).copy()
        for k in range(H):
            acc = mats[k] @ acc
            cum[k] = acc
        cum_rv = _matrix_to_rotvec(cum.reshape(-1, 3, 3)).reshape(H, 2, 3)
        for i, (p0, p1, r0, r1) in enumerate(POSE_SLICES):
            out[:, p0:p1] = np.cumsum(x[:, p0:p1], axis=0)
            out[:, r0:r1] = cum_rv[:, i]
        outs.append(out)
    return np.stack(outs).reshape(orig).astype(np.float32)


def cumulative_to_delta(c: np.ndarray) -> np.ndarray:
    """Inverse of :func:`delta_to_cumulative`."""
    c = np.asarray(c, dtype=np.float64)
    orig = c.shape
    flat = c.reshape(-1, orig[-2], ACTION_DIM)
    outs = []
    for x in flat:
        out = x.copy()
        for p0, p1, r0, r1 in POSE_SLICES:
            out[:, p0:p1] = np.diff(x[:, p0:p1], axis=0, prepend=np.zeros((1, 3)))
            mats = _rotvec_to_matrix(x[:, r0:r1])
            prev = np.concatenate([np.eye(3)[None], mats[:-1]], axis=0)
            rel = mats @ np.transpose(prev, (0, 2, 1))
            out[:, r0:r1] = _matrix_to_rotvec(rel)
        outs.append(out)
    return np.stack(outs).reshape(orig).astype(np.float32)


def to_model(raw: np.ndarray) -> np.ndarray:
    return delta_to_cumulative(raw)


def to_env(model_actions: np.ndarray) -> np.ndarray:
    return cumulative_to_delta(model_actions)


# proprioception (36) = qpos(18) + qvel(18); per arm: 7 arm joints + 2 finger joints.
# Order: [L arm 7, L fingers 2, R arm 7, R fingers 2].
_ARM_QPOS = np.r_[0:7, 9:16]
_ARM_QVEL = 18 + _ARM_QPOS


def make_state(proprio: np.ndarray, grippers: np.ndarray) -> np.ndarray:
    """Model state vector from env proprioception (..., 36) and gripper state (..., 2):
    14 arm joints + 2 gripper openings + 14 arm joint velocities = 30."""
    proprio = np.asarray(proprio, np.float32)
    grippers = np.asarray(grippers, np.float32)
    return np.concatenate([proprio[..., _ARM_QPOS], grippers, proprio[..., _ARM_QVEL]], axis=-1)
