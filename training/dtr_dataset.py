"""Preloaded dataset with heterogeneous inputs for Diagnose-then-Repair.

This module provides an in-memory dataset whose Stage-1 coarse inputs
(9-frame 1 Hz DINOv3 features and discrete FAST tokens) and ground-truth
boundary targets match ``LazyBoundaryDataset`` and ``collate_detr_batch``
identically, while also exposing high-resolution signals for Stage-2
lightweight specialist refiners:
  - Full 2 Hz (18-frame) DINOv3 visual sequence per window.
  - Full 30 Hz continuous 46-channel kinematic stream per window.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from features.droid_extractor import DroidTokenEmbedder, FastTokenizerConfig
from training.detr_utils import dense_labels_to_set_targets
from training.embodiment_kinematics import (
    EEF_KINEMATIC_DIM,
    EefCacheLoader,
    canonicalize_dominant_single_arm,
    compute_eef_kinematics,
    compute_eef_token_state,
)
from training.label_smoothing import create_smoother
from training.training_dataset import TrainingDatasetConfig, Window


KINEMATIC_FEATURE_DIM = 46


@dataclass
class KinematicStats:
    """Per-channel standardization statistics for 30 Hz continuous kinematics.

    Attributes:
        mean: Per-channel mean computed on the training split, shape (46,).
        std: Per-channel std computed on the training split, shape (46,).
    """

    mean: np.ndarray
    std: np.ndarray

    def to_dict(self) -> Dict[str, List[float]]:
        """Serialize statistics to JSON/checkpoint-friendly dictionary."""
        return {
            'mean': self.mean.astype(float).tolist(),
            'std': self.std.astype(float).tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'KinematicStats':
        """Deserialize statistics from a dictionary."""
        return cls(
            mean=np.asarray(data['mean'], dtype=np.float32),
            std=np.asarray(data['std'], dtype=np.float32),
        )


def compute_continuous_kinematics(
    joint_positions: np.ndarray,
    dt: float = 1.0 / 30.0,
) -> np.ndarray:
    """Compute 46-channel continuous 30 Hz kinematic features.

    Channels:
      - Joint positions q: 14 dims
      - Joint velocities dq/dt: 14 dims
      - Joint accelerations d2q/dt2: 14 dims
      - Left/right arm speed norms ||dq_L||, ||dq_R||: 2 dims
      - Left/right arm accel norms ||ddq_L||, ||ddq_R||: 2 dims

    Args:
        joint_positions: Raw joint position array of shape (T, 14).
        dt: Time step between consecutive samples in seconds.

    Returns:
        Continuous kinematic feature array of shape (T, 46), float32.
    """
    pos = np.asarray(joint_positions, dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 14:
        raise ValueError(
            f'Expected joint_positions shape (T, 14), got {pos.shape}'
        )

    vel = np.zeros_like(pos, dtype=np.float32)
    if len(pos) > 1:
        vel[1:] = (pos[1:] - pos[:-1]) / max(dt, 1e-4)
        vel[0] = vel[1]

    acc = np.zeros_like(pos, dtype=np.float32)
    if len(pos) > 1:
        acc[1:] = (vel[1:] - vel[:-1]) / max(dt, 1e-4)
        acc[0] = acc[1]

    left_speed = np.linalg.norm(vel[:, :7], axis=1, keepdims=True)
    right_speed = np.linalg.norm(vel[:, 7:], axis=1, keepdims=True)
    left_accel = np.linalg.norm(acc[:, :7], axis=1, keepdims=True)
    right_accel = np.linalg.norm(acc[:, 7:], axis=1, keepdims=True)

    features = np.concatenate(
        [pos, vel, acc, left_speed, right_speed, left_accel, right_accel],
        axis=1,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32
    )


def _normalize_timestamps_to_seconds(timestamps: np.ndarray) -> np.ndarray:
    """Convert raw timestamps (ns, us, ms, or s) into seconds."""
    ts = np.asarray(timestamps, dtype=np.float64)
    if len(ts) == 0:
        return ts
    if ts[0] > 1e12:
        return ts / 1e9
    if ts[0] > 1e9:
        return ts / 1e6
    if ts[0] > 1e6:
        return ts / 1e3
    return ts


class PreloadedDTRDataset(Dataset):
    """Fast in-memory dataset for Diagnose-then-Repair training and evaluation.

    Precomputes FAST tokens and ground-truth set targets once per trajectory
    while storing trajectory-level dense DINO and 30 Hz continuous kinematics
    without window duplication.
    """

    def __init__(
        self,
        trajectories: List[Any],
        config: TrainingDatasetConfig,
        kinematic_stats: Optional[KinematicStats] = None,
        num_tokenize_workers: int = 8,
        proprio_mode: str = 'joint',
        eef_cache_dir: Optional[str] = None,
        single_arm_mode: Optional[str] = None,
    ):
        """Initialize and preload trajectory features and window indices.

        Args:
            trajectories: List of ParquetTrajectory objects.
            config: Shared ``TrainingDatasetConfig`` matching baseline setup.
            kinematic_stats: Optional precomputed stats from training split.
                If None, stats are computed from ``trajectories``.
            num_tokenize_workers: Threads for parallel FAST tokenization.
            proprio_mode: ``'joint'`` (legacy 14D joint / 46D kin) or ``'eef'``
                (embodiment-agnostic 14D EEF+gripper / 30D physical invariants).
            eef_cache_dir: Path to cached EEF pose+gripper NPZ files when
                ``proprio_mode == 'eef'``.
            single_arm_mode: Optional ``'dominant'`` to simulate single-arm
                embodiment by retaining only the primary arm in slot 0.
        """
        self.trajectories = trajectories
        self.config = config
        self.window_fps = config.fps
        self.proprio_mode = proprio_mode
        self.eef_cache_dir = eef_cache_dir
        self.single_arm_mode = single_arm_mode
        self.kinematic_dim = (
            EEF_KINEMATIC_DIM
            if proprio_mode == 'eef'
            else KINEMATIC_FEATURE_DIM
        )
        if proprio_mode == 'eef' and not eef_cache_dir:
            raise ValueError(
                "eef_cache_dir must be provided when proprio_mode='eef'."
            )
        self._eef_loader = (
            EefCacheLoader(eef_cache_dir) if proprio_mode == 'eef' else None
        )

        if len(trajectories) > 0:
            ts0 = _normalize_timestamps_to_seconds(
                trajectories[0].proprio.timestamps
            )
            dt = np.diff(ts0)
            median_dt = float(np.median(dt)) if len(dt) > 0 else (1.0 / 30.0)
            self.proprio_fps = (
                1.0 / median_dt if median_dt > 0 else 30.0
            )
        else:
            self.proprio_fps = 30.0

        if (
            config.proprio_subsample_rate is not None
            and config.proprio_subsample_rate <= self.proprio_fps
        ):
            self.target_proprio_fps = config.proprio_subsample_rate
            self.proprio_subsample_stride = int(
                round(self.proprio_fps / self.target_proprio_fps)
            )
        else:
            self.target_proprio_fps = self.proprio_fps
            self.proprio_subsample_stride = 1

        self.freq_multiplier = int(
            round(self.target_proprio_fps / self.window_fps)
        )
        time_window_s = config.window_size / self.window_fps
        tokenizer_frame_freq = int(round(self.target_proprio_fps))
        self.proprio_window_size = int(time_window_s * tokenizer_frame_freq)
        if self.proprio_window_size % tokenizer_frame_freq != 0:
            self.proprio_window_size = (
                self.proprio_window_size // tokenizer_frame_freq
            ) * tokenizer_frame_freq

        self.proprio_embedder = DroidTokenEmbedder(
            config=FastTokenizerConfig(
                time_s=time_window_s,
                frame_frequency=tokenizer_frame_freq,
                action_dim=config.action_dim,
                vocab_size=config.vocab_size,
            )
        )
        self.label_smoother = create_smoother(
            config.label_smoother_type,
            sigma=config.label_smoother_sigma,
            peak_value=config.label_smoother_peak_value,
        )

        self.traj_dino: List[np.ndarray] = []
        self.traj_kin: List[np.ndarray] = []
        self.traj_meta: List[Tuple[int, int]] = []
        self.traj_window_indices: List[List[int]] = []
        self.index: List[Tuple[int, Window]] = []
        self.tokens: List[np.ndarray] = []
        self.dense_labels: List[np.ndarray] = []
        self.set_targets: List[Dict[str, torch.Tensor]] = []
        self.include_highres: bool = True

        self._preload(kinematic_stats, num_tokenize_workers)

    def _preload(
        self,
        kinematic_stats: Optional[KinematicStats],
        num_tokenize_workers: int,
    ) -> None:
        """Preload trajectory arrays, kinematic stats, tokens, and targets."""
        raw_kin_list: List[np.ndarray] = []
        per_traj_windows: List[List[Window]] = []
        per_traj_joints: List[np.ndarray] = []

        dt = 1.0 / max(self.target_proprio_fps, 1.0)
        for traj in self.trajectories:
            dino_arr = traj.dino_features
            if dino_arr.dtype == object:
                dino_stacked = np.stack(dino_arr).astype(np.float32)
            else:
                dino_stacked = np.asarray(dino_arr, dtype=np.float32)

            tid = int(getattr(traj, 'task_id', 0))
            eid = int(getattr(traj, 'episode_id', 0))
            if self.proprio_mode == 'eef':
                assert self._eef_loader is not None
                end_pos, end_ori, grip_pos = self._eef_loader.get(tid, eid)
                if self.proprio_subsample_stride > 1:
                    end_pos = end_pos[:: self.proprio_subsample_stride]
                    end_ori = end_ori[:: self.proprio_subsample_stride]
                    grip_pos = grip_pos[:: self.proprio_subsample_stride]
                arm_mask = None
                if self.single_arm_mode == 'dominant':
                    end_pos, end_ori, grip_pos, arm_mask = (
                        canonicalize_dominant_single_arm(
                            end_pos, end_ori, grip_pos
                        )
                    )
                token_state = compute_eef_token_state(
                    end_pos, end_ori, grip_pos, arm_mask=arm_mask
                )
                kin_feats = compute_eef_kinematics(
                    end_pos, end_ori, grip_pos, dt=dt, arm_mask=arm_mask
                )
            else:
                token_state = np.asarray(
                    traj.proprio.joint_position, dtype=np.float32
                )
                if self.proprio_subsample_stride > 1:
                    token_state = token_state[:: self.proprio_subsample_stride]
                kin_feats = compute_continuous_kinematics(token_state, dt=dt)
            raw_kin_list.append(kin_feats)
            self.traj_dino.append(dino_stacked)
            per_traj_joints.append(token_state)
            self.traj_meta.append((tid, eid))

            windows: List[Window] = []
            num_dino = len(dino_stacked)
            for begin in range(
                0, num_dino - self.config.window_size, self.config.stride
            ):
                windows.append(
                    Window(
                        begin_frame=begin,
                        middle_frame=begin + self.config.window_size // 2,
                        end_frame=begin + self.config.window_size,
                    )
                )
            per_traj_windows.append(windows)

        if kinematic_stats is None:
            if raw_kin_list:
                concat_kin = np.concatenate(raw_kin_list, axis=0)
                mean = concat_kin.mean(axis=0).astype(np.float32)
                std = concat_kin.std(axis=0).astype(np.float32)
                std = np.where(std < 1e-4, 1.0, std).astype(np.float32)
            else:
                mean = np.zeros(self.kinematic_dim, dtype=np.float32)
                std = np.ones(self.kinematic_dim, dtype=np.float32)
            self.kinematic_stats = KinematicStats(mean=mean, std=std)
        else:
            self.kinematic_stats = kinematic_stats

        for kin in raw_kin_list:
            normed = (kin - self.kinematic_stats.mean) / self.kinematic_stats.std
            normed = np.clip(normed, -10.0, 10.0).astype(np.float32)
            if (
                self.proprio_mode == 'eef'
                and self.single_arm_mode == 'dominant'
                and normed.shape[-1] == 30
            ):
                normed[:, 13:26] = 0.0
                normed[:, 29] = 0.0
            self.traj_kin.append(normed)

        def _tokenize_one(traj_idx: int) -> Dict[int, np.ndarray]:
            windows = per_traj_windows[traj_idx]
            if not windows:
                return {}
            begins = [w.begin_frame * self.freq_multiplier for w in windows]
            return self.proprio_embedder.embed_frames(
                per_traj_joints[traj_idx],
                begins,
                self.proprio_window_size,
            )

        if num_tokenize_workers > 1 and len(self.trajectories) > 1:
            with ThreadPoolExecutor(max_workers=num_tokenize_workers) as pool:
                tokenized_per_traj = list(
                    pool.map(_tokenize_one, range(len(self.trajectories)))
                )
        else:
            tokenized_per_traj = [
                _tokenize_one(i) for i in range(len(self.trajectories))
            ]

        for traj_idx, traj in enumerate(self.trajectories):
            windows = per_traj_windows[traj_idx]
            traj_win_idxs: List[int] = []
            self.traj_window_indices.append(traj_win_idxs)
            if not windows:
                continue

            intervals = getattr(traj, 'intervals', [])
            timestamps = _normalize_timestamps_to_seconds(
                traj.proprio.timestamps
            )
            if self.proprio_subsample_stride > 1:
                timestamps = timestamps[:: self.proprio_subsample_stride]

            transition_indices = [
                interval.start_frame for interval in intervals[1:]
            ]
            if self.proprio_subsample_stride > 1:
                transition_indices = [
                    idx // self.proprio_subsample_stride
                    for idx in transition_indices
                ]

            if len(transition_indices) > 0:
                smoothed = self.label_smoother.smooth(
                    timestamps, transition_indices
                )
            else:
                smoothed = None

            tok_map = tokenized_per_traj[traj_idx]
            for window in windows:
                begin_prop = window.begin_frame * self.freq_multiplier
                end_prop = begin_prop + self.proprio_window_size
                if smoothed is None:
                    labels = np.zeros(
                        self.config.window_size, dtype=np.float32
                    )
                else:
                    if end_prop <= len(smoothed):
                        labels_prop = smoothed[begin_prop:end_prop]
                    else:
                        avail = smoothed[begin_prop:]
                        labels_prop = np.zeros(
                            self.proprio_window_size, dtype=np.float32
                        )
                        labels_prop[: len(avail)] = avail
                    labels_win = labels_prop[:: self.freq_multiplier]
                    if len(labels_win) < self.config.window_size:
                        labels = np.zeros(
                            self.config.window_size, dtype=np.float32
                        )
                        labels[: len(labels_win)] = labels_win
                    else:
                        labels = labels_win[: self.config.window_size].astype(
                            np.float32
                        )

                set_target = dense_labels_to_set_targets(
                    labels,
                    window_size=self.config.window_size,
                    threshold=0.5,
                    min_distance=1,
                )

                self.index.append((traj_idx, window))
                traj_win_idxs.append(len(self.index) - 1)
                self.tokens.append(
                    np.asarray(tok_map[begin_prop], dtype=np.int64)
                )
                self.dense_labels.append(labels)
                self.set_targets.append(set_target)

                if (
                    self.config.max_samples
                    and len(self.index) >= self.config.max_samples
                ):
                    return

    def __len__(self) -> int:
        """Return total number of sliding windows."""
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return Stage-1 coarse inputs, Stage-2 high-res inputs, and target."""
        traj_idx, window = self.index[idx]
        dino_stacked = self.traj_dino[traj_idx]
        kin_stacked = self.traj_kin[traj_idx]
        task_id, episode_id = self.traj_meta[traj_idx]

        coarse_indices = np.linspace(
            window.begin_frame,
            window.end_frame - 1,
            self.config.num_dino_frames,
            dtype=int,
        )
        dino_dim = dino_stacked.shape[1]
        coarse_dino = np.zeros(
            (self.config.num_dino_frames, dino_dim), dtype=np.float32
        )
        for out_i, frame_idx in enumerate(coarse_indices):
            if frame_idx < len(dino_stacked):
                coarse_dino[out_i] = dino_stacked[frame_idx]

        sample = {
            'dino_features': torch.from_numpy(coarse_dino.reshape(-1)),
            'tokenized_actions': torch.from_numpy(self.tokens[idx]),
            'target': self.set_targets[idx],
            'dense_label': torch.from_numpy(self.dense_labels[idx]),
            'task_id': task_id,
            'episode_id': episode_id,
            'window_begin': window.begin_frame,
        }
        if self.include_highres:
            dense_dino = np.zeros(
                (self.config.window_size, dino_dim), dtype=np.float32
            )
            dense_end = min(window.end_frame, len(dino_stacked))
            valid_len = max(0, dense_end - window.begin_frame)
            if valid_len > 0:
                dense_dino[:valid_len] = dino_stacked[
                    window.begin_frame : dense_end
                ]
                if valid_len < self.config.window_size:
                    dense_dino[valid_len:] = dense_dino[valid_len - 1]

            begin_prop = window.begin_frame * self.freq_multiplier
            end_prop = begin_prop + self.proprio_window_size
            kin_window = np.zeros(
                (self.proprio_window_size, self.kinematic_dim),
                dtype=np.float32,
            )
            avail_end = min(end_prop, len(kin_stacked))
            avail_len = max(0, avail_end - begin_prop)
            if avail_len > 0:
                kin_window[:avail_len] = kin_stacked[begin_prop:avail_end]
                if avail_len < self.proprio_window_size:
                    kin_window[avail_len:] = kin_window[avail_len - 1]

            sample['dino_dense'] = torch.from_numpy(dense_dino)
            sample['proprio_30hz'] = torch.from_numpy(kin_window)
        return sample


def collate_dtr_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate heterogeneous samples into a batched dictionary."""
    out = {
        'dino_features': torch.stack([s['dino_features'] for s in batch]),
        'tokenized_actions': torch.stack(
            [s['tokenized_actions'] for s in batch]
        ),
        'targets': [s['target'] for s in batch],
        'dense_labels': torch.stack([s['dense_label'] for s in batch]),
        'task_ids': [s['task_id'] for s in batch],
        'episode_ids': [s['episode_id'] for s in batch],
        'window_begins': [s['window_begin'] for s in batch],
    }
    if 'dino_dense' in batch[0]:
        out['dino_dense'] = torch.stack([s['dino_dense'] for s in batch])
    if 'proprio_30hz' in batch[0]:
        out['proprio_30hz'] = torch.stack([s['proprio_30hz'] for s in batch])
    return out
