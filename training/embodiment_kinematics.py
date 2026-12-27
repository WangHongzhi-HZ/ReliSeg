"""Embodiment-agnostic end-effector and gripper kinematic representations.

This module converts raw end-effector 6D poses and gripper states from any
single-arm or dual-arm robot into coordinate-frame-invariant, DoF-invariant
kinematic representations for:
  1. Stage-1 discrete FAST tokenization (14-dim relative pose + gripper).
  2. Stage-2 continuous 30 Hz specialist refiners (30-dim physical invariants).

Raw datasets are never modified; AgiBot HDF5 files are read strictly in
read-only mode and cached into a separate workspace directory.
"""

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import h5py
import numpy as np


EEF_TOKEN_DIM = 14
EEF_KINEMATIC_DIM = 30

_EPS = 1e-6
_MIN_GRIPPER_SPAN = 1e-2
_ACTIVE_PATH_THRESH = 0.02
_ACTIVE_GRIPPER_SPAN = 2.0
_PAUSE_SPEED_SCALE = 0.03
_FAST_POS_SCALE = 4.0
_FAST_GRIP_SCALE = 0.20


def _normalize_quaternions(quats: np.ndarray) -> np.ndarray:
    """Normalize quaternions to unit length with sign continuity over time.

    Args:
        quats: Quaternion array of shape (T, 4).

    Returns:
        Sign-continuous unit quaternions of shape (T, 4), float32.
    """
    q = np.asarray(quats, dtype=np.float64)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(norms > _EPS, norms, 1.0)
    q = q / safe
    # Fallback for zero-norm frames (e.g., padded inactive arm).
    zero_mask = (norms.squeeze(-1) <= _EPS)
    if np.any(zero_mask):
        q[zero_mask] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if len(q) > 1:
        dots = np.sum(q[1:] * q[:-1], axis=-1)
        flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
        q[1:] = q[1:] * flips[:, None]
    return q.astype(np.float32)


def _quat_geodesic_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Compute geodesic rotation angle (radians) between unit quaternions."""
    dots = np.abs(np.sum(q1 * q2, axis=-1))
    dots = np.clip(dots, 0.0, 1.0)
    return 2.0 * np.arccos(dots)


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply quaternions in (x, y, z, w) convention."""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def _quat_conj_xyzw(q: np.ndarray) -> np.ndarray:
    """Return conjugate of (x, y, z, w) unit quaternion."""
    out = q.copy()
    out[..., :3] = -out[..., :3]
    return out


def _quat_to_rotvec_xyzw(q: np.ndarray) -> np.ndarray:
    """Convert unit (x, y, z, w) quaternions to axis-angle vectors (rad)."""
    q_arr = np.asarray(q, dtype=np.float64)
    # Ensure w >= 0 for shortest-arc rotation vector.
    sign = np.where(q_arr[..., 3:4] < 0.0, -1.0, 1.0)
    q_arr = q_arr * sign
    v = q_arr[..., :3]
    w = np.clip(q_arr[..., 3], -1.0, 1.0)
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(v_norm, w[..., None])
    scale = np.where(v_norm > _EPS, angle / np.maximum(v_norm, _EPS), 2.0)
    return (v * scale).astype(np.float32)


def _normalize_gripper(
    gripper: np.ndarray,
    span_floor: float = _MIN_GRIPPER_SPAN,
) -> Tuple[np.ndarray, float]:
    """Robustly normalize gripper opening to [0, 1] per trajectory.

    Scale-invariant across mm (e.g., AgiBot 35..120), radians, or [0, 1]
    normalized grippers. Returns (normalized_series, raw_span).
    """
    g = np.asarray(gripper, dtype=np.float32)
    if len(g) == 0:
        return g, 0.0
    lo = float(np.percentile(g, 1.0))
    hi = float(np.percentile(g, 99.0))
    span = hi - lo
    if span < span_floor:
        return np.zeros_like(g, dtype=np.float32), span
    g_norm = np.clip((g - lo) / span, 0.0, 1.0)
    return g_norm.astype(np.float32), span


def detect_active_arms(
    end_pos: np.ndarray,
    gripper_pos: np.ndarray,
) -> np.ndarray:
    """Infer which arms are active in a (T, 2, 3) / (T, 2) trajectory.

    Returns:
        Float32 mask of shape (2,) with values in {0.0, 1.0}.
    """
    active = np.zeros(2, dtype=np.float32)
    for arm_idx in range(2):
        pos = np.asarray(end_pos[:, arm_idx, :], dtype=np.float32)
        path_len = (
            float(np.linalg.norm(np.diff(pos, axis=0), axis=-1).sum())
            if len(pos) > 1
            else 0.0
        )
        grip = np.asarray(gripper_pos[:, arm_idx], dtype=np.float32)
        g_span = float(np.ptp(grip)) if len(grip) > 0 else 0.0
        if path_len >= _ACTIVE_PATH_THRESH or g_span >= _ACTIVE_GRIPPER_SPAN:
            active[arm_idx] = 1.0
    if active.sum() == 0.0:
        active[0] = 1.0
    return active


def canonicalize_dominant_single_arm(
    end_pos: np.ndarray,
    end_ori: np.ndarray,
    gripper_pos: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project a dual-arm trajectory onto a single-arm canonical format.

    Selects the arm with larger total end-effector motion (plus gripper
    activity), places it in slot 0, and zeros slot 1 with ``arm_mask=[1, 0]``.
    Used to evaluate cross-embodiment single-arm transfer (e.g., Franka/WidowX).
    """
    pos = np.asarray(end_pos, dtype=np.float32)
    ori = np.asarray(end_ori, dtype=np.float32)
    grip = np.asarray(gripper_pos, dtype=np.float32)
    scores = []
    for arm_idx in range(2):
        p = pos[:, arm_idx, :]
        path = (
            float(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum())
            if len(p) > 1
            else 0.0
        )
        _, g_span = _normalize_gripper(grip[:, arm_idx])
        scores.append(path + 0.01 * g_span)
    dom = 0 if scores[0] >= scores[1] else 1

    pos_out = np.zeros_like(pos, dtype=np.float32)
    ori_out = np.zeros_like(ori, dtype=np.float32)
    ori_out[:, :, 3] = 1.0
    grip_out = np.zeros_like(grip, dtype=np.float32)
    pos_out[:, 0, :] = pos[:, dom, :]
    ori_out[:, 0, :] = ori[:, dom, :]
    grip_out[:, 0] = grip[:, dom]
    return pos_out, ori_out, grip_out, np.array([1.0, 0.0], dtype=np.float32)


def compute_eef_token_state(
    end_pos: np.ndarray,
    end_ori: np.ndarray,
    gripper_pos: np.ndarray,
    arm_mask: Optional[np.ndarray] = None,
    scale_for_fast: bool = True,
) -> np.ndarray:
    """Build 14-dim embodiment-agnostic pose+gripper trajectory for FAST.

    For each arm k in {0, 1} (7 dims per arm):
      - Relative translation from initial EEF pose (3 dims, meters).
      - Cumulative geodesic rotation vector (3 dims, radians), so finite
        differences yield angular velocity free of quaternion sign flips.
      - Normalized gripper opening in [0, 1] (1 dim).

    Single-arm robots fill arm 0 and zero arm 1 via ``arm_mask=[1, 0]``.

    Args:
        end_pos: End-effector positions, shape (T, 2, 3).
        end_ori: End-effector quaternions, shape (T, 2, 4).
        gripper_pos: Gripper openings, shape (T, 2).
        arm_mask: Optional binary active-arm mask of shape (2,).
        scale_for_fast: Whether to apply universal physical unit balancing
            (meters x 4, radians x 1, 3-frame smoothed gripper x 0.2) so FAST
            DCT quantization avoids gripper-impulse truncation.

    Returns:
        State array of shape (T, 14), float32.
    """
    pos = np.asarray(end_pos, dtype=np.float32)
    ori = np.asarray(end_ori, dtype=np.float32)
    grip = np.asarray(gripper_pos, dtype=np.float32)
    num_frames = len(pos)
    if arm_mask is None:
        mask = np.ones(2, dtype=np.float32)
    else:
        mask = np.asarray(arm_mask, dtype=np.float32).reshape(2)

    arm_blocks = []
    for arm_idx in range(2):
        if mask[arm_idx] <= 0.0 or num_frames == 0:
            arm_blocks.append(np.zeros((num_frames, 7), dtype=np.float32))
            continue
        p = pos[:, arm_idx, :]
        p_rel = p - p[0:1]

        q = _normalize_quaternions(ori[:, arm_idx, :])
        rot_cum = np.zeros((num_frames, 3), dtype=np.float32)
        if num_frames > 1:
            dq = _quat_mul_xyzw(_quat_conj_xyzw(q[:-1]), q[1:])
            drot = _quat_to_rotvec_xyzw(dq)
            rot_cum[1:] = np.cumsum(drot, axis=0)

        g_norm, _ = _normalize_gripper(grip[:, arm_idx])
        if scale_for_fast:
            p_rel = p_rel * _FAST_POS_SCALE
            if num_frames >= 3:
                kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
                padded = np.pad(g_norm, 1, mode='edge')
                g_norm = np.convolve(padded, kernel, mode='valid').astype(
                    np.float32
                )
            g_norm = g_norm * _FAST_GRIP_SCALE
        arm_blocks.append(
            np.concatenate([p_rel, rot_cum, g_norm[:, None]], axis=1)
        )

    out = np.concatenate(arm_blocks, axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32
    )


def compute_eef_kinematics(
    end_pos: np.ndarray,
    end_ori: np.ndarray,
    gripper_pos: np.ndarray,
    dt: float = 1.0 / 30.0,
    arm_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute 30-channel coordinate-invariant 30 Hz kinematic features.

    Per arm (13 channels x 2 = 26 channels):
      0. Linear speed norm ||v_t||
      1. Log-compressed speed log1p(10 * ||v_t||)
      2. Tangential acceleration d||v_t||/dt
      3. Vector acceleration norm ||dv_t/dt||
      4. Jerk norm ||da_t/dt||
      5. Angular speed norm ||omega_t|| (geodesic rad/s)
      6. Angular acceleration |d||omega_t||/dt|
      7. Displacement norm from trajectory start ||p_t - p_0||
      8. Smooth pause indicator exp(-||v_t|| / 0.03)
      9. Normalized gripper opening g_t in [0, 1]
     10. Signed gripper velocity dg_t/dt
     11. Gripper event magnitude |dg_t/dt|
     12. Active-arm indicator in {0, 1}

    Global / bimanual coordination (4 channels):
     26. max(v_L, v_R)
     27. max(|dg_L/dt|, |dg_R/dt|)
     28. |v_L - v_R|
     29. Inter-EEF distance rate d||p_L - p_R||/dt (0 if single-arm)

    Args:
        end_pos: End-effector positions, shape (T, 2, 3).
        end_ori: End-effector quaternions, shape (T, 2, 4).
        gripper_pos: Gripper openings, shape (T, 2).
        dt: Sampling interval in seconds.
        arm_mask: Optional explicit binary mask of shape (2,). If None,
            active arms are inferred from motion/gripper range.

    Returns:
        Kinematic feature array of shape (T, 30), float32.
    """
    pos = np.asarray(end_pos, dtype=np.float32)
    ori = np.asarray(end_ori, dtype=np.float32)
    grip = np.asarray(gripper_pos, dtype=np.float32)
    num_frames = len(pos)
    safe_dt = max(float(dt), 1e-4)

    if arm_mask is None:
        mask = detect_active_arms(pos, grip)
    else:
        mask = np.asarray(arm_mask, dtype=np.float32).reshape(2)

    per_arm_feats = []
    arm_speeds = []
    arm_grip_events = []

    for arm_idx in range(2):
        if mask[arm_idx] <= 0.0 or num_frames == 0:
            zeros = np.zeros((num_frames, 13), dtype=np.float32)
            per_arm_feats.append(zeros)
            arm_speeds.append(np.zeros(num_frames, dtype=np.float32))
            arm_grip_events.append(np.zeros(num_frames, dtype=np.float32))
            continue

        p = pos[:, arm_idx, :]
        vel = np.zeros_like(p, dtype=np.float32)
        if num_frames > 1:
            vel[1:] = (p[1:] - p[:-1]) / safe_dt
            vel[0] = vel[1]
        v_norm = np.linalg.norm(vel, axis=-1)
        v_log = np.log1p(10.0 * v_norm)

        a_tang = np.zeros(num_frames, dtype=np.float32)
        acc = np.zeros_like(p, dtype=np.float32)
        if num_frames > 1:
            a_tang[1:] = (v_norm[1:] - v_norm[:-1]) / safe_dt
            a_tang[0] = a_tang[1]
            acc[1:] = (vel[1:] - vel[:-1]) / safe_dt
            acc[0] = acc[1]
        a_norm = np.linalg.norm(acc, axis=-1)

        jerk = np.zeros_like(p, dtype=np.float32)
        if num_frames > 1:
            jerk[1:] = (acc[1:] - acc[:-1]) / safe_dt
            jerk[0] = jerk[1]
        jerk_norm = np.linalg.norm(jerk, axis=-1)

        q = _normalize_quaternions(ori[:, arm_idx, :])
        omega = np.zeros(num_frames, dtype=np.float32)
        if num_frames > 1:
            omega[1:] = _quat_geodesic_angle(q[1:], q[:-1]) / safe_dt
            omega[0] = omega[1]
        alpha = np.zeros(num_frames, dtype=np.float32)
        if num_frames > 1:
            alpha[1:] = np.abs(omega[1:] - omega[:-1]) / safe_dt
            alpha[0] = alpha[1]

        disp = np.linalg.norm(p - p[0:1], axis=-1)
        pause = np.exp(-v_norm / _PAUSE_SPEED_SCALE)

        g_norm, _ = _normalize_gripper(grip[:, arm_idx])
        g_vel = np.zeros(num_frames, dtype=np.float32)
        if num_frames > 1:
            g_vel[1:] = (g_norm[1:] - g_norm[:-1]) / safe_dt
            g_vel[0] = g_vel[1]
        g_event = np.abs(g_vel)

        active_col = np.full(num_frames, mask[arm_idx], dtype=np.float32)
        arm_feat = np.stack(
            [
                v_norm,
                v_log,
                a_tang,
                a_norm,
                jerk_norm,
                omega,
                alpha,
                disp,
                pause,
                g_norm,
                g_vel,
                g_event,
                active_col,
            ],
            axis=1,
        )
        per_arm_feats.append(arm_feat)
        arm_speeds.append(v_norm)
        arm_grip_events.append(g_event)

    max_v = np.maximum(arm_speeds[0], arm_speeds[1])
    max_g = np.maximum(arm_grip_events[0], arm_grip_events[1])
    asym_v = np.abs(arm_speeds[0] - arm_speeds[1])
    inter_rate = np.zeros(num_frames, dtype=np.float32)
    if mask[0] > 0.0 and mask[1] > 0.0 and num_frames > 1:
        inter_dist = np.linalg.norm(pos[:, 0, :] - pos[:, 1, :], axis=-1)
        inter_rate[1:] = (inter_dist[1:] - inter_dist[:-1]) / safe_dt
        inter_rate[0] = inter_rate[1]

    global_feats = np.stack([max_v, max_g, asym_v, inter_rate], axis=1)
    feats = np.concatenate(per_arm_feats + [global_feats], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32
    )


def extract_agibot_eef_cache(
    raw_proprio_root: str,
    cache_dir: str,
    task_episode_pairs: Iterable[Tuple[int, int]],
) -> int:
    """Read-only extract EEF pose and gripper streams into per-task NPZ cache.

    Args:
        raw_proprio_root: Path to ``AgiBotWorld-Beta-selected/proprio_stats``.
        cache_dir: Output directory for cached ``task_<id>.npz`` files.
        task_episode_pairs: Iterable of ``(task_id, episode_id)`` tuples.

    Returns:
        Total number of trajectories cached.
    """
    raw_root = Path(raw_proprio_root)
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_task: Dict[int, list] = {}
    for tid, eid in task_episode_pairs:
        by_task.setdefault(int(tid), []).append(int(eid))

    total = 0
    for tid, ep_ids in sorted(by_task.items()):
        unique_eps = sorted(set(ep_ids))
        out_path = out_dir / f'task_{tid}.npz'
        existing: Dict[str, np.ndarray] = {}
        if out_path.exists():
            with np.load(out_path) as data:
                existing = {k: data[k] for k in data.files}

        updated = False
        for eid in unique_eps:
            key_pos = f'{eid}_pos'
            if key_pos in existing:
                total += 1
                continue
            h5_path = raw_root / str(tid) / str(eid) / 'proprio_stats.h5'
            if not h5_path.exists():
                raise FileNotFoundError(f'Missing raw H5 file: {h5_path}')
            with h5py.File(h5_path, 'r') as h5f:
                end_pos = np.asarray(
                    h5f['state/end/position'][:], dtype=np.float32
                )
                end_ori = np.asarray(
                    h5f['state/end/orientation'][:], dtype=np.float32
                )
                eff_pos = np.asarray(
                    h5f['state/effector/position'][:], dtype=np.float32
                )
            existing[f'{eid}_pos'] = end_pos
            existing[f'{eid}_ori'] = end_ori
            existing[f'{eid}_grip'] = eff_pos
            updated = True
            total += 1

        if updated or not out_path.exists():
            np.savez_compressed(out_path, **existing)
    return total


class EefCacheLoader:
    """Lightweight cached reader for per-task EEF pose + gripper streams."""

    def __init__(self, cache_dir: str):
        """Initialize cache loader rooted at ``cache_dir``."""
        self.cache_dir = Path(cache_dir)
        self._loaded: Dict[int, Dict[str, np.ndarray]] = {}

    def get(
        self,
        task_id: int,
        episode_id: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(end_pos, end_ori, gripper_pos)`` for a trajectory."""
        tid = int(task_id)
        eid = int(episode_id)
        if tid not in self._loaded:
            npz_path = self.cache_dir / f'task_{tid}.npz'
            if not npz_path.exists():
                raise FileNotFoundError(
                    f'EEF cache missing for task {tid}: {npz_path}'
                )
            with np.load(npz_path) as data:
                self._loaded[tid] = {k: data[k] for k in data.files}
        bucket = self._loaded[tid]
        return (
            bucket[f'{eid}_pos'],
            bucket[f'{eid}_ori'],
            bucket[f'{eid}_grip'],
        )
