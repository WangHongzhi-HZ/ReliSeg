#!/usr/bin/env python3
"""0-Shot / Few-Shot / Self-Training + Active Fallback Data Efficiency Benchmark.

Evaluates cross-task adaptation on unseen OOD tasks strictly aligned with
RoboSegNet's paper metrics (per-task averaged F1@1/2/4/6, mAP, Seg-F1@50, Edit)
across target-domain annotation budgets K in {0, 5, 10, 20, 50, Full}:
  1. RoboSegNet-EEF (From Scratch): BoundaryDETR trained from random init on K.
  2. RoboSegNet-EEF (Pretrain + Finetune): 72-task pretrained BoundaryDETR
     fine-tuned on K trajectories.
  3. DTR v3 (Random K-Shot): Frozen 56.3M Stage-1 backbone; fine-tune only the
     1.82M lightweight specialists on K random trajectories + recalibrate taus.
  4. DTR v3 (Self-Train + Active Fallback): Zero-shot 4D diagnosis partitions
     unlabeled pool U into high-reliability pseudo-labels (Top 30%) and hardest
     K trajectories (lowest 4D reliability) for active labeling, then tunes
     only the 1.82M specialists + recalibrates routing thresholds.

Also generates a publication-grade SVG vector figure of the Data Efficiency
curve at ``docs/data_efficiency_curve.svg``.
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data import load_multi_task_split
from models import BoundaryDETR, BoundaryDETRConfig
from models.detr_loss import SetCriterion
from models.fact_baseline import (
    FACTBoundarySegmenter,
    FACTConfig,
    FACTCriterion,
)
from models.diagnose_repair import (
    DiagnoseRepairConfig,
    DiagnoseRepairCriterion,
    DiagnoseThenRepairNet,
    SPECIALIST_NAMES,
)
from models.temporal_disentangle import apply_synchronized_time_warp
from scripts.train_diagnose_repair import calibrate_routing_thresholds
from training.detr_utils import compute_detr_metrics
from training.dtr_dataset import (
    KinematicStats,
    PreloadedDTRDataset,
    collate_dtr_batch,
)
from training.training_dataset import TrainingDatasetConfig
from utils.reproducibility import set_all_seeds


SUMMARY_KEYS = (
    'f1@1.0',
    'f1@2.0',
    'f1@4.0',
    'f1@6.0',
    'map',
    'seg_f1@50',
    'edit_distance',
    'precision@2.0',
    'recall@2.0',
)


def _move_targets(
    targets: List[Dict[str, Any]], device: torch.device
) -> List[Dict[str, Any]]:
    """Move tensor entries in DETR target dicts to device."""
    return [
        {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in t.items()
        }
        for t in targets
    ]


def _mean_metrics(per_task: Dict[int, Dict[str, float]]) -> Dict[str, float]:
    """Average metrics equally across tasks (RoboSegNet paper protocol)."""
    keys = [
        k
        for k, v in next(iter(per_task.values())).items()
        if isinstance(v, (int, float))
    ]
    return {
        k: float(statistics.mean(m[k] for m in per_task.values())) for k in keys
    }


def _brief(metrics: Dict[str, float]) -> Dict[str, float]:
    """Extract concise summary metric subset."""
    return {k: round(float(metrics[k]), 4) for k in SUMMARY_KEYS if k in metrics}


@torch.no_grad()
def _eval_baseline(
    model: BoundaryDETR,
    task_loaders: Dict[int, DataLoader],
    device: torch.device,
    window_size: int,
    tolerances: List[float],
    conf_thresh: float = 0.5,
) -> Dict[str, float]:
    """Evaluate BoundaryDETR averaged across tasks."""
    model.eval()
    per_task: Dict[int, Dict[str, float]] = {}
    for tid, loader in task_loaders.items():
        all_pos, all_conf, all_tgt = [], [], []
        for batch in loader:
            toks = batch['tokenized_actions'].to(device, non_blocking=True)
            dino = batch['dino_features'].to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                out = model(toks, None, dino)
            all_pos.append(out['pred_positions'].float().cpu())
            all_conf.append(out['pred_confidences'].float().cpu())
            all_tgt.extend(batch['targets'])
        per_task[tid] = compute_detr_metrics(
            {
                'pred_positions': torch.cat(all_pos, dim=0),
                'pred_confidences': torch.cat(all_conf, dim=0),
            },
            all_tgt,
            window_size=window_size,
            confidence_threshold=conf_thresh,
            tolerances=tolerances,
            confidence_thresholds_for_map=[0.3, 0.4, 0.5],
            compute_map=True,
        )
    return _mean_metrics(per_task)


@torch.no_grad()
def _eval_fact(
    model: FACTBoundarySegmenter,
    task_loaders: Dict[int, DataLoader],
    device: torch.device,
    window_size: int,
    tolerances: List[float],
    conf_thresh: float = 0.5,
) -> Dict[str, float]:
    """Evaluate FACTBoundarySegmenter averaged across tasks."""
    model.eval()
    per_task: Dict[int, Dict[str, float]] = {}
    for tid, loader in task_loaders.items():
        all_pos, all_conf, all_tgt = [], [], []
        for batch in loader:
            dino_d = batch['dino_dense'].to(device, non_blocking=True)
            prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                raw = model(dino_d, prop30)
            decoded = model.decode_boundaries(raw)
            all_pos.append(decoded['pred_positions'].float().cpu())
            all_conf.append(decoded['pred_confidences'].float().cpu())
            all_tgt.extend(batch['targets'])
        per_task[tid] = compute_detr_metrics(
            {
                'pred_positions': torch.cat(all_pos, dim=0),
                'pred_confidences': torch.cat(all_conf, dim=0),
            },
            all_tgt,
            window_size=window_size,
            confidence_threshold=conf_thresh,
            tolerances=tolerances,
            confidence_thresholds_for_map=[0.3, 0.4, 0.5],
            compute_map=True,
        )
    return _mean_metrics(per_task)


def _train_fact_fewshot(
    fact_cfg: FACTConfig,
    init_state: Dict[str, torch.Tensor],
    pool_ds: PreloadedDTRDataset,
    train_traj_ids: Sequence[int],
    val_loader: DataLoader,
    train_cfg: Dict[str, Any],
    device: torch.device,
) -> FACTBoundarySegmenter:
    """Fine-tune pretrained FACTBoundarySegmenter on K OOD trajectories."""
    model = FACTBoundarySegmenter(fact_cfg).to(device)
    model.load_state_dict(copy.deepcopy(init_state))
    win_ids = _window_indices_for_trajs(pool_ds, train_traj_ids)
    if not win_ids:
        return model
    pool_ds.include_highres = True
    loader = DataLoader(
        Subset(pool_ds, win_ids),
        batch_size=min(256, max(32, len(win_ids))),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_dtr_batch,
    )
    criterion = FACTCriterion(
        num_action_queries=fact_cfg.num_action_queries,
        window_size=fact_cfg.window_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    window_size = int(pool_ds.config.window_size)
    tolerances = list(train_cfg['metric_tolerances'])
    best_state = copy.deepcopy(model.state_dict())
    init_m = _eval_fact(model, {0: val_loader}, device, window_size, tolerances)
    best_score = 0.5 * (init_m['f1@2.0'] + init_m['seg_f1@50'])

    for ep in range(12):
        model.train()
        for batch in loader:
            dino_d = batch['dino_dense'].to(device, non_blocking=True)
            prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
            targets = _move_targets(batch['targets'], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                out = model(dino_d, prop30)
            loss = criterion(out, targets)['total_loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if (ep + 1) % 2 == 0 or ep == 11:
            m = _eval_fact(
                model, {0: val_loader}, device, window_size, tolerances
            )
            sc = 0.5 * (m['f1@2.0'] + m['seg_f1@50'])
            if sc > best_score:
                best_score = sc
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def _eval_dtr(
    model: DiagnoseThenRepairNet,
    task_loaders: Dict[int, DataLoader],
    device: torch.device,
    window_size: int,
    tolerances: List[float],
    always_on: bool = False,
    mode: str = 'repair_eval',
) -> Dict[str, float]:
    """Evaluate DTR model averaged across tasks."""
    model.eval()
    per_task: Dict[int, Dict[str, float]] = {}
    for tid, loader in task_loaders.items():
        all_pos, all_conf, all_tgt = [], [], []
        for batch in loader:
            toks = batch['tokenized_actions'].to(device, non_blocking=True)
            dino = batch['dino_features'].to(device, non_blocking=True)
            dino_d = batch['dino_dense'].to(device, non_blocking=True)
            prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                out = model(
                    toks,
                    dino,
                    dino_dense=dino_d,
                    proprio_30hz=prop30,
                    mode=mode,
                    always_on=always_on,
                )
            all_pos.append(out['pred_positions'].float().cpu())
            all_conf.append(out['pred_confidences'].float().cpu())
            all_tgt.extend(batch['targets'])
        per_task[tid] = compute_detr_metrics(
            {
                'pred_positions': torch.cat(all_pos, dim=0),
                'pred_confidences': torch.cat(all_conf, dim=0),
            },
            all_tgt,
            window_size=window_size,
            confidence_threshold=0.5,
            tolerances=tolerances,
            confidence_thresholds_for_map=[0.3, 0.4, 0.5],
            compute_map=True,
        )
    return _mean_metrics(per_task)


def _sample_random_trajs(
    pool_ds: PreloadedDTRDataset, k: int, seed: int
) -> List[int]:
    """Sample K trajectories uniformly across the pool (task-stratified)."""
    num_trajs = len(pool_ds.trajectories)
    if k >= num_trajs:
        return list(range(num_trajs))
    rng = np.random.default_rng(seed)
    by_task: Dict[int, List[int]] = {}
    for idx, (tid, _) in enumerate(pool_ds.traj_meta):
        by_task.setdefault(tid, []).append(idx)
    for indices in by_task.values():
        rng.shuffle(indices)
    tids = sorted(by_task.keys())
    rng.shuffle(tids)
    selected: List[int] = []
    ptr = 0
    while len(selected) < k:
        added = False
        for tid in tids:
            if ptr < len(by_task[tid]) and len(selected) < k:
                selected.append(by_task[tid][ptr])
                added = True
        if not added:
            break
        ptr += 1
    return sorted(selected)


def _window_indices_for_trajs(
    pool_ds: PreloadedDTRDataset, traj_ids: Sequence[int]
) -> List[int]:
    """Flatten all window indices belonging to selected trajectory indices."""
    out: List[int] = []
    for ti in traj_ids:
        out.extend(pool_ds.traj_window_indices[ti])
    return out


@torch.no_grad()
def _diagnose_unlabeled_pool(
    model: DiagnoseThenRepairNet,
    pool_ds: PreloadedDTRDataset,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[
    np.ndarray, np.ndarray, Dict[int, Dict[str, torch.Tensor]], List[int]
]:
    """Run zero-shot 4D diagnosis and consensus pseudo-labeling over pool U.

    Computes per-trajectory mean 4D reliability scores, L2-normalized visual
    trajectory embeddings (task-ID-free for diversity-aware active sampling),
    and high-purity two-stage consensus pseudo-labels for the top-20% most
    reliable windows.

    Args:
        model: Zero-shot pretrained DTR model.
        pool_ds: Target-domain unlabeled window dataset.
        device: Compute device.
        batch_size: Inference batch size.

    Returns:
        Tuple of ``(traj_scores, traj_embeds, pseudo_targets, pseudo_win_ids)``:
        - ``traj_scores``: Mean 4D reliability per trajectory ``(N_traj,)``.
        - ``traj_embeds``: Unit-norm visual mean per trajectory ``(N_traj, D)``.
        - ``pseudo_targets``: Map ``window_idx -> target dict`` for consensus
          pseudo-labeled windows.
        - ``pseudo_win_ids``: Sorted list of window indices with pseudo-labels.
    """
    model.eval()
    pool_ds.include_highres = True
    loader = DataLoader(
        pool_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_dtr_batch,
    )
    win_rel_scores: List[float] = []
    win_dino_means: List[torch.Tensor] = []
    win_s1_pos: List[torch.Tensor] = []
    win_s1_conf: List[torch.Tensor] = []
    win_preds_pos: List[torch.Tensor] = []
    win_preds_conf: List[torch.Tensor] = []

    for batch in loader:
        toks = batch['tokenized_actions'].to(device, non_blocking=True)
        dino = batch['dino_features'].to(device, non_blocking=True)
        dino_d = batch['dino_dense'].to(device, non_blocking=True)
        prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model(
                toks,
                dino,
                dino_dense=dino_d,
                proprio_30hz=prop30,
                mode='repair_eval',
                always_on=False,
            )
        rel = torch.stack(
            [out[f'r_{n}'].float() for n in SPECIALIST_NAMES], dim=-1
        )  # (B, Q, 4)
        # Window reliability = mean across active candidates (or all queries).
        conf1 = out['stage1_confidences'].float()
        cand = conf1 > 0.05
        min_rel = rel.min(dim=-1).values  # Bottleneck dimension per query
        mean_rel = rel.mean(dim=-1)
        q_score = 0.5 * (min_rel + mean_rel)
        for b_i in range(len(toks)):
            if cand[b_i].any():
                sc = float(q_score[b_i, cand[b_i]].mean().item())
            else:
                sc = float(q_score[b_i].mean().item())
            win_rel_scores.append(sc)
        win_dino_means.append(dino_d.float().mean(dim=1).cpu())
        win_s1_pos.append(out['stage1_positions'].float().cpu())
        win_s1_conf.append(conf1.cpu())
        win_preds_pos.append(out['pred_positions'].float().cpu())
        win_preds_conf.append(out['pred_confidences'].float().cpu())

    win_scores = np.asarray(win_rel_scores, dtype=np.float32)
    all_dino_means = torch.cat(win_dino_means, dim=0)
    all_s1_pos = torch.cat(win_s1_pos, dim=0)
    all_s1_conf = torch.cat(win_s1_conf, dim=0)
    all_pos = torch.cat(win_preds_pos, dim=0)
    all_conf = torch.cat(win_preds_conf, dim=0)
    window_size = int(pool_ds.config.window_size)
    tol_norm = 2.0 / float(max(window_size, 1))

    # Per-trajectory reliability and unsupervised unit-norm visual embedding.
    num_trajs = len(pool_ds.trajectories)
    dino_dim = int(all_dino_means.shape[-1])
    traj_scores = np.zeros(num_trajs, dtype=np.float32)
    traj_embeds = np.zeros((num_trajs, dino_dim), dtype=np.float32)
    for ti, w_ids in enumerate(pool_ds.traj_window_indices):
        if w_ids:
            traj_scores[ti] = float(win_scores[w_ids].mean())
            emb = all_dino_means[w_ids].mean(dim=0)
            emb = emb / emb.norm().clamp(min=1e-6)
            traj_embeds[ti] = emb.numpy()
        else:
            traj_scores[ti] = 1.0

    # Top-20% highest-reliability windows with strict Stage-1/Stage-2 consensus.
    thresh = float(np.percentile(win_scores, 80.0))
    pseudo_targets: Dict[int, Dict[str, torch.Tensor]] = {}
    pseudo_window_ids: List[int] = []
    for wi, sc in enumerate(win_scores):
        if sc < thresh:
            continue
        pos = all_pos[wi]
        conf = all_conf[wi]
        pos1 = all_s1_pos[wi]
        conf1 = all_s1_conf[wi]
        # Reject windows containing ambiguous Stage-2 boundary candidates.
        if ((conf >= 0.35) & (conf < 0.80)).any():
            continue
        keep = conf >= 0.80
        p_kept = pos[keep]
        if len(p_kept) > 0:
            s1_active = pos1[conf1 >= 0.55]
            if len(s1_active) == 0:
                continue
            consensus_ok = True
            for p_val in p_kept:
                if float(torch.abs(s1_active - p_val).min().item()) > tol_norm:
                    consensus_ok = False
                    break
            if not consensus_ok:
                continue
        else:
            # Both stages must agree the window has no boundary.
            if (conf1 >= 0.35).any():
                continue

        # Light 1D NMS within 1.0s (2 / window_size) to avoid duplicates.
        if len(p_kept) > 1:
            c_kept = conf[keep]
            order = torch.argsort(c_kept, descending=True)
            chosen: List[float] = []
            for idx in order.tolist():
                p_val = float(p_kept[idx].item())
                if all(abs(p_val - c) > tol_norm for c in chosen):
                    chosen.append(p_val)
            chosen.sort()
            p_final = torch.tensor(chosen, dtype=torch.float32)
        else:
            p_final = p_kept.float()
        pseudo_targets[wi] = {
            'positions': p_final,
            'labels': torch.ones(len(p_final), dtype=torch.long),
            'num_boundaries': len(p_final),
        }
        pseudo_window_ids.append(wi)
    return traj_scores, traj_embeds, pseudo_targets, pseudo_window_ids


def _select_diverse_uncertain_trajs(
    traj_scores: np.ndarray,
    traj_embeds: np.ndarray,
    k: int,
) -> List[int]:
    """Select K trajectories via unsupervised diversity x 4D unreliability.

    Performs greedy farthest-point sampling in L2-normalized visual feature
    space weighted by ``(1 + 0.5 * normalized_unreliability)``, requiring zero
    task IDs or domain labels.

    Args:
        traj_scores: Per-trajectory mean 4D reliability scores ``(N_traj,)``.
        traj_embeds: Unit-norm visual embeddings ``(N_traj, D)``.
        k: Number of trajectories to select.

    Returns:
        Sorted list of selected trajectory indices.
    """
    num_trajs = len(traj_scores)
    if k <= 0:
        return []
    if k >= num_trajs:
        return list(range(num_trajs))

    unrel = 1.0 - np.clip(traj_scores.astype(np.float32), 0.0, 1.0)
    span = max(float(unrel.max() - unrel.min()), 1e-6)
    unrel_norm = (unrel - unrel.min()) / span
    weight = 1.0 + 0.5 * unrel_norm

    first = int(np.argmax(unrel))
    selected: List[int] = [first]
    chosen_mask = np.zeros(num_trajs, dtype=bool)
    chosen_mask[first] = True

    sim = traj_embeds @ traj_embeds[first]
    min_dist = np.clip(1.0 - sim, 0.0, 2.0)

    while len(selected) < k:
        scores = min_dist * weight
        scores[chosen_mask] = -1.0
        nxt = int(np.argmax(scores))
        selected.append(nxt)
        chosen_mask[nxt] = True
        dist_nxt = np.clip(1.0 - (traj_embeds @ traj_embeds[nxt]), 0.0, 2.0)
        min_dist = np.minimum(min_dist, dist_nxt)
    return sorted(selected)


def _train_baseline_fewshot(
    backbone_cfg: BoundaryDETRConfig,
    init_state: Optional[Dict[str, torch.Tensor]],
    pool_ds: PreloadedDTRDataset,
    train_traj_ids: Sequence[int],
    val_loader: DataLoader,
    train_cfg: Dict[str, Any],
    device: torch.device,
    from_scratch: bool,
) -> BoundaryDETR:
    """Train or fine-tune BoundaryDETR on K target-domain trajectories."""
    model = BoundaryDETR(backbone_cfg, device=str(device)).to(device)
    if init_state is not None and not from_scratch:
        model.load_state_dict(copy.deepcopy(init_state))
    criterion = SetCriterion(
        num_queries=int(backbone_cfg.num_boundary_queries),
        position_weight=float(train_cfg['loss_position_weight']),
        confidence_weight=float(train_cfg['loss_confidence_weight']),
        eos_coef=float(train_cfg['loss_eos_coef_stage1']),
        matcher_cost_position=float(train_cfg['matcher_cost_position']),
        matcher_cost_confidence=float(train_cfg['matcher_cost_confidence']),
    ).to(device)

    win_ids = _window_indices_for_trajs(pool_ds, train_traj_ids)
    if not win_ids:
        return model
    pool_ds.include_highres = False
    sub_ds = Subset(pool_ds, win_ids)
    bsz = min(256, max(32, len(win_ids)))
    loader = DataLoader(
        sub_ds,
        batch_size=bsz,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_dtr_batch,
    )

    lr = 4e-4 if from_scratch else 8e-5
    epochs = 25 if from_scratch else 12
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    best_state = copy.deepcopy(model.state_dict())
    best_score = -1.0
    window_size = int(pool_ds.config.window_size)
    tolerances = list(train_cfg['metric_tolerances'])

    for ep in range(epochs):
        model.train()
        for batch in loader:
            toks = batch['tokenized_actions'].to(device, non_blocking=True)
            dino = batch['dino_features'].to(device, non_blocking=True)
            targets = _move_targets(batch['targets'], device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                out = model(toks, None, dino)
            out_fp32 = {
                k: (v.float() if torch.is_tensor(v) else v)
                for k, v in out.items()
            }
            loss = criterion(out_fp32, targets)['loss_total']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
            optimizer.step()
        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            m = _eval_baseline(
                model, {0: val_loader}, device, window_size, tolerances
            )
            sc = 0.5 * (m['f1@2.0'] + m['seg_f1@50'])
            if sc > best_score:
                best_score = sc
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


class _PseudoOverlayDataset(torch.utils.data.Dataset):
    """Overlay pseudo-targets on selected unlabeled windows."""

    def __init__(
        self,
        base_ds: PreloadedDTRDataset,
        window_ids: List[int],
        pseudo_targets: Dict[int, Dict[str, torch.Tensor]],
    ):
        self.base_ds = base_ds
        self.window_ids = window_ids
        self.pseudo_targets = pseudo_targets

    def __len__(self) -> int:
        return len(self.window_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        wi = self.window_ids[idx]
        sample = dict(self.base_ds[wi])
        sample['target'] = self.pseudo_targets[wi]
        return sample


def _adapt_dtr_specialists(
    base_ckpt: Dict[str, Any],
    pool_ds: PreloadedDTRDataset,
    labeled_traj_ids: Sequence[int],
    val_loader: DataLoader,
    device: torch.device,
    pseudo_targets: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    pseudo_window_ids: Optional[List[int]] = None,
    pseudo_weight: float = 0.35,
) -> DiagnoseThenRepairNet:
    """Adapt lightweight Stage-2 specialists while preserving Stage-1 diagnosis.

    Keeps Stage-1 frozen so its 4D reliability heads remain calibrated and
    Stage-2 observes realistic target-domain Stage-1 errors. Fine-tunes only
    the 1.82M specialists with balanced background weighting (``eos_coef=0.5``)
    and budget-decayed two-stage consensus pseudo-labels (disabled at K=0 to
    prevent confirmation bias and at K>=50 to avoid diluting GT), followed by
    full-buffer validation-gated routing threshold recalibration.
    """
    train_cfg = base_ckpt['training_config']
    model_cfg = DiagnoseRepairConfig(**base_ckpt['model_config'])
    model = DiagnoseThenRepairNet(model_cfg).to(device)
    model.load_state_dict(copy.deepcopy(base_ckpt['model_state_dict']))
    model.freeze_stage1()
    model.stage1.eval()

    pool_ds.include_highres = True
    labeled_win_ids = _window_indices_for_trajs(pool_ds, labeled_traj_ids)
    labeled_set = set(labeled_win_ids)
    num_labeled_trajs = len(labeled_traj_ids)

    # Budget-adaptive pseudo-label weighting: 0 at K=0 (zero-shot) & K>=50.
    if num_labeled_trajs == 0 or num_labeled_trajs >= 50:
        eff_pseudo_weight = 0.0
    else:
        eff_pseudo_weight = float(pseudo_weight) / (
            1.0 + float(num_labeled_trajs) / 10.0
        )

    use_pseudo = (
        eff_pseudo_weight > 0.0
        and pseudo_targets is not None
        and pseudo_window_ids is not None
        and len(pseudo_window_ids) > 0
    )
    if use_pseudo:
        filtered_pseudo = [w for w in pseudo_window_ids if w not in labeled_set]
    else:
        filtered_pseudo = []

    if not labeled_win_ids and not filtered_pseudo:
        return model

    window_size = int(pool_ds.config.window_size)
    tolerances = list(train_cfg['metric_tolerances'])

    labeled_loader = (
        DataLoader(
            Subset(pool_ds, labeled_win_ids),
            batch_size=min(256, max(32, len(labeled_win_ids))),
            shuffle=True,
            num_workers=0,
            collate_fn=collate_dtr_batch,
        )
        if labeled_win_ids
        else None
    )
    pseudo_loader = (
        DataLoader(
            _PseudoOverlayDataset(pool_ds, filtered_pseudo, pseudo_targets),
            batch_size=256,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_dtr_batch,
        )
        if filtered_pseudo and pseudo_targets is not None
        else None
    )

    criterion = DiagnoseRepairCriterion(
        position_weight=float(train_cfg['loss_position_weight']),
        confidence_weight=float(train_cfg['loss_confidence_weight']),
        eos_coef_stage1=float(train_cfg['loss_eos_coef_stage1']),
        eos_coef_stage2=max(0.50, float(train_cfg['loss_eos_coef_stage2'])),
        matcher_cost_position=float(train_cfg['matcher_cost_position']),
        matcher_cost_confidence=float(train_cfg['matcher_cost_confidence']),
        specialist_aux_weight=float(train_cfg['specialist_aux_weight']),
        proprio_standalone_weight=float(
            train_cfg.get('proprio_standalone_weight', 0.50)
        ),
        delta_reg_weight=float(train_cfg['delta_reg_weight']),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.specialist_parameters(), lr=2.5e-4, weight_decay=0.01
    )
    epochs = 16 if num_labeled_trajs >= 50 else 12
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=2.5e-5
    )

    best_state = copy.deepcopy(model.state_dict())
    init_m = _eval_dtr(
        model, {0: val_loader}, device, window_size, tolerances, always_on=False
    )
    best_score = 0.5 * (init_m['f1@2.0'] + init_m['seg_f1@50'])

    for ep in range(epochs):
        model.train()
        model.stage1.eval()
        if labeled_loader is not None:
            for batch in labeled_loader:
                toks = batch['tokenized_actions'].to(device, non_blocking=True)
                dino = batch['dino_features'].to(device, non_blocking=True)
                dino_d = batch['dino_dense'].to(device, non_blocking=True)
                prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
                targets = _move_targets(batch['targets'], device)
                optimizer.zero_grad(set_to_none=True)
                prop_in = prop30
                dino_d_in = dino_d
                targets_in = targets
                s1_override = None
                if bool(model.config.temporal_disentangle):
                    with torch.no_grad():
                        with torch.amp.autocast(
                            device_type=device.type, dtype=torch.bfloat16
                        ):
                            if model.config.stage1_backbone == 'fact':
                                s1_raw = model.stage1(dino_d, prop30)
                            else:
                                s1_raw = model.stage1(toks, dino)
                    prop_in, dino_d_in, pos_w, targets_in = (
                        apply_synchronized_time_warp(
                            prop30,
                            dino_d,
                            s1_raw['pred_positions'].float(),
                            targets,
                            prob=float(model.config.time_warp_prob),
                        )
                    )
                    s1_override = dict(s1_raw)
                    s1_override['pred_positions'] = pos_w.to(
                        s1_raw['pred_positions'].dtype
                    )
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16
                ):
                    out = model(
                        toks,
                        dino,
                        dino_dense=dino_d_in,
                        proprio_30hz=prop_in,
                        mode='repair_train',
                        specialist_dropout=0.20,
                        stage1_out_override=s1_override,
                    )
                out_fp32 = {
                    k: (
                        v.float()
                        if isinstance(v, torch.Tensor)
                        else (
                            {
                                sn: {sk: sv.float() for sk, sv in sd.items()}
                                for sn, sd in v.items()
                            }
                            if k == 'specialist_preds'
                            else (
                                {sk: sv.float() for sk, sv in v.items()}
                                if k == 'proprio_standalone'
                                else v
                            )
                        )
                    )
                    for k, v in out.items()
                }
                loss = criterion.compute_stage2_loss(out_fp32, targets_in)[
                    'loss_total'
                ]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.specialist_parameters(), 0.25
                )
                optimizer.step()

        if pseudo_loader is not None:
            for p_idx, batch in enumerate(pseudo_loader):
                if labeled_loader is not None and p_idx >= max(
                    2, len(labeled_loader)
                ):
                    break
                toks = batch['tokenized_actions'].to(device, non_blocking=True)
                dino = batch['dino_features'].to(device, non_blocking=True)
                dino_d = batch['dino_dense'].to(device, non_blocking=True)
                prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
                targets = _move_targets(batch['targets'], device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16
                ):
                    out = model(
                        toks,
                        dino,
                        dino_dense=dino_d,
                        proprio_30hz=prop30,
                        mode='repair_train',
                        specialist_dropout=0.20,
                    )
                out_fp32 = {
                    k: (
                        v.float()
                        if isinstance(v, torch.Tensor)
                        else (
                            {
                                sn: {sk: sv.float() for sk, sv in sd.items()}
                                for sn, sd in v.items()
                            }
                            if k == 'specialist_preds'
                            else (
                                {sk: sv.float() for sk, sv in v.items()}
                                if k == 'proprio_standalone'
                                else v
                            )
                        )
                    )
                    for k, v in out.items()
                }
                loss = (
                    eff_pseudo_weight
                    * criterion.compute_stage2_loss(out_fp32, targets)[
                        'loss_total'
                    ]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.specialist_parameters(), 0.25
                )
                optimizer.step()

        scheduler.step()
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            m = _eval_dtr(
                model,
                {0: val_loader},
                device,
                window_size,
                tolerances,
                always_on=False,
            )
            sc = 0.5 * (m['f1@2.0'] + m['seg_f1@50'])
            if sc > best_score:
                best_score = sc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    if labeled_loader is not None:
        pre_cal_taus = model.routing_thresholds.detach().clone()
        pre_cal_vis_fb = model.vis_fallback_threshold.detach().clone()
        pre_cal_kin_fb = model.kin_fallback_threshold.detach().clone()
        pre_cal_m = _eval_dtr(
            model,
            {0: val_loader},
            device,
            window_size,
            tolerances,
            always_on=False,
        )
        pre_cal_score = 0.5 * (pre_cal_m['f1@2.0'] + pre_cal_m['seg_f1@50'])
        calibrate_routing_thresholds(
            model,
            val_loader,
            device,
            window_size=window_size,
            tolerances=tolerances,
            confidence_threshold=0.5,
        )
        # Preserve legacy checkpoint behavior when kin fallback was disabled.
        if float(pre_cal_kin_fb.item()) <= 0.0:
            model.kin_fallback_threshold.copy_(pre_cal_kin_fb)
        post_cal_m = _eval_dtr(
            model,
            {0: val_loader},
            device,
            window_size,
            tolerances,
            always_on=False,
        )
        post_cal_score = 0.5 * (post_cal_m['f1@2.0'] + post_cal_m['seg_f1@50'])
        if post_cal_score < pre_cal_score:
            model.routing_thresholds.copy_(pre_cal_taus)
            model.vis_fallback_threshold.copy_(pre_cal_vis_fb)
            model.kin_fallback_threshold.copy_(pre_cal_kin_fb)
    return model


def _save_svg_curve(
    report: Dict[str, Any], svg_path: Path
) -> None:
    """Render publication-grade SVG Data Efficiency curve (F1@2 & Seg-F1@50)."""
    budgets: List[int] = report['budgets']
    tag = str(report.get('method_tag', 'DTR v3'))
    curves = report['curves']
    series_spec = [
        (
            'robosegnet_scratch',
            'RoboSegNet-EEF (56M, 从零训练)',
            '#94A3B8',
            '6 4',
            'square',
        ),
        (
            'robosegnet_finetune',
            'RoboSegNet-EEF (56M, 预训练微调)',
            '#2563EB',
            '',
            'triangle',
        ),
    ]
    if curves.get('fact_finetune'):
        series_spec.append(
            (
                'fact_finetune',
                'FACT (10.6M, CVPR\'24 预训练微调)',
                '#0D9488',
                '',
                'square',
            )
        )
    if curves.get('dtr_v4_random_kshot'):
        series_spec.append(
            (
                'dtr_v4_random_kshot',
                'DTR-DETR v4 (58.2M, 随机 K-Shot 专科微调)',
                '#7C3AED',
                '5 3',
                'circle',
            )
        )
    series_spec.extend(
        [
            (
                'dtr_v3_random_kshot',
                f'{tag} (随机 K-Shot 专科微调对照)',
                '#EA580C',
                '6 3',
                'circle',
            ),
            (
                'dtr_v3_selftrain_active',
                f'{tag} (统一闭环：多样主动+共识自训练) [本文最优]',
                '#DC2626',
                '',
                'diamond',
            ),
        ]
    )

    num_legend_rows = (len(series_spec) + 1) // 2
    w = 1120
    h = 468 + num_legend_rows * 26
    panels = [
        ('f1@2.0', '边界定位 F1@2（1 秒容差）', 82, 520),
        ('seg_f1@50', '片段级 Seg-F1@50（论文标准协议）', 618, 1056),
    ]
    top, bot = 88, 378
    n_b = len(budgets)
    x_labels = [
        '0\n(0-Shot)' if k == 0 else (f'{k}\n(Full)' if k == budgets[-1] else str(k))
        for k in budgets
    ]

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '  <defs><style>',
        '    .f { font-family: "Noto Sans CJK SC", "Helvetica Neue", Arial, sans-serif; }',
        '    .t { font-size: 18px; font-weight: 700; fill: #0F172A; }',
        '    .sub { font-size: 12px; fill: #475569; }',
        '    .pt { font-size: 13.5px; font-weight: 700; fill: #1E293B; }',
        '    .ax { font-size: 11px; fill: #475569; }',
        '    .val { font-size: 10px; font-weight: 700; }',
        '    .leg { font-size: 11.5px; font-weight: 600; fill: #1E293B; }',
        '  </style></defs>',
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        '  <text x="36" y="34" class="f t">15 个未见 OOD 任务的数据效率曲线（72 任务 EEF 预训练 → 目标新域）</text>',
        '  <text x="36" y="54" class="f sub">横轴：目标新域人工标注轨迹数量 K（0 = 开箱即用） · 纵轴：严格对齐 RoboSegNet 论文按任务平均指标</text>',
    ]

    for metric_key, title, x0, x1 in panels:
        vals = []
        for sk, _, _, _, _ in series_spec:
            for k in budgets:
                v = report['curves'][sk].get(str(k), {}).get(metric_key)
                if v is not None:
                    vals.append(float(v))
        y_min = max(0.0, math.floor((min(vals) - 0.04) * 20) / 20.0) if vals else 0.0
        y_max = min(1.0, math.ceil((max(vals) + 0.06) * 20) / 20.0) if vals else 1.0
        if y_max - y_min < 0.15:
            y_max = min(1.0, y_min + 0.2)

        lines.append(f'  <rect x="{x0}" y="{top}" width="{x1 - x0}" height="{bot - top}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>')
        lines.append(f'  <text x="{(x0 + x1) / 2:.1f}" y="{top - 12}" text-anchor="middle" class="f pt">{title}</text>')

        # Horizontal grid
        for gi in range(5):
            frac = gi / 4.0
            yv = y_min + frac * (y_max - y_min)
            yp = bot - frac * (bot - top)
            lines.append(f'  <line x1="{x0}" y1="{yp:.1f}" x2="{x1}" y2="{yp:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
            lines.append(f'  <text x="{x0 - 8}" y="{yp + 4:.1f}" text-anchor="end" class="f ax">{yv:.2f}</text>')

        # X grid & ticks
        xs = [x0 + 26 + i * ((x1 - x0 - 52) / max(1, n_b - 1)) for i in range(n_b)]
        for i, xp in enumerate(xs):
            lines.append(f'  <line x1="{xp:.1f}" y1="{top}" x2="{xp:.1f}" y2="{bot}" stroke="#F1F5F9" stroke-width="1"/>')
            parts = x_labels[i].split('\n')
            lines.append(f'  <text x="{xp:.1f}" y="{bot + 16}" text-anchor="middle" class="f ax">{parts[0]}</text>')
            if len(parts) > 1:
                lines.append(f'  <text x="{xp:.1f}" y="{bot + 29}" text-anchor="middle" class="f ax">{parts[1]}</text>')
        lines.append(f'  <text x="{(x0 + x1) / 2:.1f}" y="{bot + 46}" text-anchor="middle" class="f ax" font-weight="700">目标新域人工标注轨迹数 K</text>')

        # Plot curves
        placed_labels: List[Tuple[float, float]] = []
        pending_labels: List[Tuple[int, float, float, float, str]] = []
        for sk, _, color, dash, marker in series_spec:
            pts = []
            for i, k in enumerate(budgets):
                v = curves[sk].get(str(k), {}).get(metric_key)
                if v is None:
                    continue
                yp = bot - ((float(v) - y_min) / max(1e-6, y_max - y_min)) * (
                    bot - top
                )
                pts.append((xs[i], yp, float(v)))
            if len(pts) >= 2:
                d_str = ' '.join(
                    f'{"M" if j == 0 else "L"} {px:.1f} {py:.1f}'
                    for j, (px, py, _) in enumerate(pts)
                )
                dash_attr = f' stroke-dasharray="{dash}"' if dash else ''
                sw = (
                    '3.0'
                    if sk == 'dtr_v3_selftrain_active'
                    else '2.2'
                    if sk == 'dtr_v3_random_kshot'
                    else '2.0'
                )
                lines.append(
                    f'  <path d="{d_str}" fill="none" stroke="{color}" '
                    f'stroke-width="{sw}"{dash_attr}/>'
                )
            for j, (px, py, val) in enumerate(pts):
                if marker == 'circle':
                    lines.append(
                        f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.3" '
                        f'fill="{color}" stroke="#FFFFFF" stroke-width="1.2"/>'
                    )
                elif marker == 'diamond':
                    lines.append(
                        f'  <polygon points="{px:.1f},{py-5.2:.1f} '
                        f'{px+5.2:.1f},{py:.1f} {px:.1f},{py+5.2:.1f} '
                        f'{px-5.2:.1f},{py:.1f}" fill="{color}" '
                        f'stroke="#FFFFFF" stroke-width="1.2"/>'
                    )
                elif marker == 'square':
                    lines.append(
                        f'  <rect x="{px-3.8:.1f}" y="{py-3.8:.1f}" '
                        f'width="7.6" height="7.6" fill="{color}" '
                        f'stroke="#FFFFFF" stroke-width="1.2"/>'
                    )
                else:
                    lines.append(
                        f'  <polygon points="{px:.1f},{py-4.8:.1f} '
                        f'{px+4.8:.1f},{py+3.8:.1f} {px-4.8:.1f},{py+3.8:.1f}" '
                        f'fill="{color}" stroke="#FFFFFF" stroke-width="1.2"/>'
                    )
                should_label = (
                    (
                        sk == 'dtr_v3_selftrain_active'
                        and j in (0, 2, len(pts) - 1)
                    )
                    or (sk == 'fact_finetune' and j in (0, len(pts) - 1))
                    or (sk == 'robosegnet_finetune' and j in (0, len(pts) - 1))
                    or (sk == 'dtr_v4_random_kshot' and j in (0, len(pts) - 1))
                )
                if should_label:
                    prio = 0 if sk == 'dtr_v3_selftrain_active' else 1
                    pending_labels.append((prio, px, py, val, color))

        # Place labels highest-priority (primary curve) first, then highest value.
        pending_labels.sort(key=lambda item: (item[0], -item[3]))
        for _, px, py, val, color in pending_labels:
            cand_pos = [
                (px, py - 10),
                (px, py + 15),
                (px, py - 22),
                (px, py + 28),
                (px + 22, py - 8),
                (px - 22, py - 8),
                (px + 22, py + 14),
                (px - 22, py + 14),
                (px, py + 41),
            ]
            lx_use, ly_use = cand_pos[0]
            for cx, cy in cand_pos:
                if (
                    (x0 + 18) <= cx <= (x1 - 18)
                    and (top + 11) <= cy <= (bot - 4)
                    and all(
                        abs(cx - lx0) > 34 or abs(cy - ly0) > 12
                        for lx0, ly0 in placed_labels
                    )
                ):
                    lx_use, ly_use = cx, cy
                    break
            placed_labels.append((lx_use, ly_use))
            lines.append(
                f'  <text x="{lx_use:.1f}" y="{ly_use:.1f}" '
                f'text-anchor="middle" class="f val" '
                f'fill="{color}">{val:.3f}</text>'
            )

    # Legend in 2-column grid at bottom for generous spacing
    for idx, (_, label, color, dash, _) in enumerate(series_spec):
        col = idx % 2
        row = idx // 2
        bx = 120 + col * 480
        ly = 456 + row * 26
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ''
        lines.append(f'  <line x1="{bx}" y1="{ly - 4}" x2="{bx + 24}" y2="{ly - 4}" stroke="{color}" stroke-width="2.6"{dash_attr}/>')
        lines.append(f'  <text x="{bx + 30}" y="{ly}" class="f leg">{label}</text>')

    lines.append('</svg>')
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    """Run full 0-Shot -> Few-Shot Data Efficiency benchmark on unseen OOD."""
    parser = argparse.ArgumentParser(
        description='Run 0-Shot / Few-Shot Data Efficiency Benchmark.'
    )
    parser.add_argument(
        '--dtr-checkpoint',
        type=str,
        default='checkpoints/diagnose_repair_v3_eef/best_model.pt',
    )
    parser.add_argument(
        '--baseline-checkpoint',
        type=str,
        default='checkpoints/multi_task_detr_eef_expanded/best_model.pt',
    )
    parser.add_argument(
        '--fact-checkpoint',
        type=str,
        default='',
        help='Optional FACT baseline checkpoint for few-shot fine-tuning curve.',
    )
    parser.add_argument(
        '--reuse-report',
        type=str,
        default='',
        help='Optional prior data_efficiency_report.json to reuse baseline & v4.',
    )
    parser.add_argument(
        '--method-tag',
        type=str,
        default='',
        help='Optional display label override for the primary DTR curve.',
    )
    parser.add_argument(
        '--budgets',
        type=int,
        nargs='+',
        default=[0, 5, 10, 20, 50, 240],
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='evaluation_results/data_efficiency_v3',
    )
    parser.add_argument(
        '--svg-out',
        type=str,
        default='docs/data_efficiency_curve.svg',
    )
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dtr_ckpt = torch.load(
        args.dtr_checkpoint, map_location=device, weights_only=False
    )
    reuse_curves: Dict[str, Any] = {}
    if args.reuse_report and Path(args.reuse_report).exists():
        with Path(args.reuse_report).open('r', encoding='utf-8') as handle:
            reuse_data = json.load(handle)
        reuse_curves = reuse_data.get('curves', {})
        print(f'Reusing baseline curves from {args.reuse_report}')

    need_base = not (
        reuse_curves.get('robosegnet_scratch')
        and reuse_curves.get('robosegnet_finetune')
    )
    base_ckpt = (
        torch.load(
            args.baseline_checkpoint, map_location=device, weights_only=False
        )
        if need_base
        else None
    )
    fact_ckpt = (
        torch.load(
            args.fact_checkpoint, map_location=device, weights_only=False
        )
        if args.fact_checkpoint and Path(args.fact_checkpoint).exists()
        else None
    )
    data_cfg = dtr_ckpt['data_config']
    train_cfg = dtr_ckpt['training_config']
    kin_stats = KinematicStats.from_dict(dtr_ckpt['kinematic_stats'])
    window_size = int(data_cfg['window_size'])
    tolerances = list(train_cfg['metric_tolerances'])

    # Select all OOD tasks that have train + val + test splits (15 tasks, 240 trajs)
    ood_all = list(data_cfg['ood_task_ids'])
    ood_adapt_tasks = [
        tid
        for tid in ood_all
        if Path(
            data_cfg['meta_dir'],
            f'task_{tid}_processed',
            'train_processed.parquet',
        ).exists()
    ]
    print(
        f'OOD adaptation tasks ({len(ood_adapt_tasks)}): {ood_adapt_tasks}'
    )

    ds_cfg = TrainingDatasetConfig(
        window_size=window_size,
        stride=int(data_cfg['stride']),
        vocab_size=int(data_cfg['vocab_size']),
        action_dim=int(data_cfg['action_dim']),
        fps=float(data_cfg['fps']),
        num_dino_frames=int(data_cfg['num_dino_frames']),
        label_smoother_type=str(data_cfg['label_smoother_type']),
        label_smoother_sigma=float(data_cfg['label_smoother_sigma']),
        label_smoother_peak_value=float(data_cfg['label_smoother_peak_value']),
    )
    proprio_mode = str(data_cfg.get('proprio_mode', 'eef'))
    eef_cache_dir = data_cfg.get('eef_cache_dir', './eef_cache')

    t0 = time.time()
    pool_trajs = load_multi_task_split(
        'train', task_ids=ood_adapt_tasks, meta_dir=data_cfg['meta_dir']
    )
    val_trajs = load_multi_task_split(
        'val', task_ids=ood_adapt_tasks, meta_dir=data_cfg['meta_dir']
    )
    pool_ds = PreloadedDTRDataset(
        pool_trajs,
        ds_cfg,
        kinematic_stats=kin_stats,
        proprio_mode=proprio_mode,
        eef_cache_dir=eef_cache_dir,
    )
    val_ds = PreloadedDTRDataset(
        val_trajs,
        ds_cfg,
        kinematic_stats=kin_stats,
        proprio_mode=proprio_mode,
        eef_cache_dir=eef_cache_dir,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_dtr_batch,
    )

    test_loaders: Dict[int, DataLoader] = {}
    for tid in ood_adapt_tasks:
        te_trajs = load_multi_task_split(
            'test', task_ids=[tid], meta_dir=data_cfg['meta_dir']
        )
        te_ds = PreloadedDTRDataset(
            te_trajs,
            ds_cfg,
            kinematic_stats=kin_stats,
            proprio_mode=proprio_mode,
            eef_cache_dir=eef_cache_dir,
        )
        test_loaders[tid] = DataLoader(
            te_ds,
            batch_size=256,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_dtr_batch,
        )
    print(
        f'Preloaded OOD pool={len(pool_ds.trajectories)} trajs '
        f'({len(pool_ds)} wins), val={len(val_ds)} wins in {time.time()-t0:.1f}s'
    )

    backbone_cfg = (
        BoundaryDETRConfig(**base_ckpt['config']['model'])
        if base_ckpt is not None
        else None
    )
    base_init_state = (
        base_ckpt['model_state_dict'] if base_ckpt is not None else None
    )
    fact_cfg = (
        FACTConfig(**fact_ckpt['fact_config'])
        if fact_ckpt is not None
        else None
    )
    fact_init_state = (
        fact_ckpt['model_state_dict'] if fact_ckpt is not None else None
    )

    # Zero-shot diagnosis over unlabeled pool U for Active Fallback + Self-Train.
    dtr_zero = DiagnoseThenRepairNet(
        DiagnoseRepairConfig(**dtr_ckpt['model_config'])
    ).to(device)
    dtr_zero.load_state_dict(dtr_ckpt['model_state_dict'])
    (
        traj_scores,
        traj_embeds,
        pseudo_targets,
        pseudo_win_ids,
    ) = _diagnose_unlabeled_pool(dtr_zero, pool_ds, device)
    print(
        f'Zero-shot pool diagnosis: traj reliability min={traj_scores.min():.3f} '
        f'median={np.median(traj_scores):.3f} max={traj_scores.max():.3f}, '
        f'pseudo_windows={len(pseudo_win_ids)}/{len(pool_ds)}'
    )

    budgets = [min(int(k), len(pool_ds.trajectories)) for k in args.budgets]
    budgets = sorted(set(budgets))

    if args.method_tag:
        method_tag = args.method_tag
    elif dtr_ckpt['model_config'].get('stage1_backbone') == 'fact':
        if bool(dtr_ckpt['model_config'].get('fact_shared_bimanual', False)):
            method_tag = 'DTR-FACT v5.1 (12.4M)'
        else:
            method_tag = 'DTR-FACT v5 (12.7M)'
    elif bool(dtr_ckpt['model_config'].get('temporal_disentangle', False)):
        method_tag = 'DTR-DETR v4 (58.2M)'
    else:
        method_tag = 'DTR v3'
    report: Dict[str, Any] = {
        'method_tag': method_tag,
        'ood_adapt_tasks': ood_adapt_tasks,
        'num_pool_trajectories': len(pool_ds.trajectories),
        'budgets': budgets,
        'curves': {
            'robosegnet_scratch': {},
            'robosegnet_finetune': {},
            'fact_finetune': {},
            'dtr_v4_random_kshot': {},
            'dtr_v3_random_kshot': {},
            'dtr_v3_selftrain_active': {},
        },
    }
    if reuse_curves.get('robosegnet_scratch'):
        report['curves']['robosegnet_scratch'] = reuse_curves[
            'robosegnet_scratch'
        ]
    if reuse_curves.get('robosegnet_finetune'):
        report['curves']['robosegnet_finetune'] = reuse_curves[
            'robosegnet_finetune'
        ]
    if reuse_curves.get('fact_finetune'):
        report['curves']['fact_finetune'] = reuse_curves['fact_finetune']
    if reuse_curves.get('dtr_v4_random_kshot'):
        report['curves']['dtr_v4_random_kshot'] = reuse_curves[
            'dtr_v4_random_kshot'
        ]
    elif (
        dtr_ckpt['model_config'].get('stage1_backbone') == 'fact'
        and reuse_curves.get('dtr_v3_random_kshot')
    ):
        report['curves']['dtr_v4_random_kshot'] = reuse_curves[
            'dtr_v3_random_kshot'
        ]

    for k in budgets:
        print(f'\n================ Budget K = {k} ================')
        k_str = str(k)
        rand_trajs = _sample_random_trajs(pool_ds, k, seed=args.seed + k)
        active_trajs = _select_diverse_uncertain_trajs(
            traj_scores, traj_embeds, k
        )

        if k == 0:
            m_scr = report['curves']['robosegnet_scratch'].get(k_str)
            m_ft = report['curves']['robosegnet_finetune'].get(k_str)
            if m_scr is None and backbone_cfg is not None:
                m_scr = _eval_baseline(
                    BoundaryDETR(backbone_cfg, device=str(device)).to(device),
                    test_loaders,
                    device,
                    window_size,
                    tolerances,
                )
                report['curves']['robosegnet_scratch'][k_str] = _brief(m_scr)
            if (
                m_ft is None
                and backbone_cfg is not None
                and base_init_state is not None
            ):
                b_zero = BoundaryDETR(backbone_cfg, device=str(device)).to(
                    device
                )
                b_zero.load_state_dict(base_init_state)
                m_ft = _eval_baseline(
                    b_zero, test_loaders, device, window_size, tolerances
                )
                report['curves']['robosegnet_finetune'][k_str] = _brief(m_ft)
            m_fact = report['curves']['fact_finetune'].get(k_str)
            if (
                m_fact is None
                and fact_cfg is not None
                and fact_init_state is not None
            ):
                f_zero = FACTBoundarySegmenter(fact_cfg).to(device)
                f_zero.load_state_dict(fact_init_state)
                m_fact = _eval_fact(
                    f_zero, test_loaders, device, window_size, tolerances
                )
                report['curves']['fact_finetune'][k_str] = _brief(m_fact)
            # Zero-shot DTR (out-of-the-box)
            m_dtr_rand = _eval_dtr(
                dtr_zero, test_loaders, device, window_size, tolerances
            )
            # At K=0, unified closed-loop uses pure zero-shot (no blind drift).
            m_dtr_act = dict(m_dtr_rand)
        else:
            m_scr = report['curves']['robosegnet_scratch'].get(k_str)
            if m_scr is None and backbone_cfg is not None:
                set_all_seeds(args.seed + k)
                b_scr = _train_baseline_fewshot(
                    backbone_cfg,
                    None,
                    pool_ds,
                    rand_trajs,
                    val_loader,
                    train_cfg,
                    device,
                    from_scratch=True,
                )
                m_scr = _eval_baseline(
                    b_scr, test_loaders, device, window_size, tolerances
                )
                report['curves']['robosegnet_scratch'][k_str] = _brief(m_scr)

            m_ft = report['curves']['robosegnet_finetune'].get(k_str)
            if m_ft is None and backbone_cfg is not None:
                set_all_seeds(args.seed + k)
                b_ft = _train_baseline_fewshot(
                    backbone_cfg,
                    base_init_state,
                    pool_ds,
                    rand_trajs,
                    val_loader,
                    train_cfg,
                    device,
                    from_scratch=False,
                )
                m_ft = _eval_baseline(
                    b_ft, test_loaders, device, window_size, tolerances
                )
                report['curves']['robosegnet_finetune'][k_str] = _brief(m_ft)

            m_fact = report['curves']['fact_finetune'].get(k_str)
            if (
                m_fact is None
                and fact_cfg is not None
                and fact_init_state is not None
            ):
                set_all_seeds(args.seed + k)
                f_ft = _train_fact_fewshot(
                    fact_cfg,
                    fact_init_state,
                    pool_ds,
                    rand_trajs,
                    val_loader,
                    train_cfg,
                    device,
                )
                m_fact = _eval_fact(
                    f_ft, test_loaders, device, window_size, tolerances
                )
                report['curves']['fact_finetune'][k_str] = _brief(m_fact)

            set_all_seeds(args.seed + k)
            dtr_rand = _adapt_dtr_specialists(
                dtr_ckpt,
                pool_ds,
                labeled_traj_ids=rand_trajs,
                val_loader=val_loader,
                device=device,
            )
            m_dtr_rand = _eval_dtr(
                dtr_rand, test_loaders, device, window_size, tolerances
            )

            if active_trajs == rand_trajs and k >= 50:
                m_dtr_act = dict(m_dtr_rand)
            else:
                set_all_seeds(args.seed + k)
                dtr_act = _adapt_dtr_specialists(
                    dtr_ckpt,
                    pool_ds,
                    labeled_traj_ids=active_trajs,
                    val_loader=val_loader,
                    device=device,
                    pseudo_targets=pseudo_targets,
                    pseudo_window_ids=pseudo_win_ids,
                )
                m_dtr_act = _eval_dtr(
                    dtr_act, test_loaders, device, window_size, tolerances
                )

        report['curves']['dtr_v3_random_kshot'][k_str] = _brief(m_dtr_rand)
        report['curves']['dtr_v3_selftrain_active'][k_str] = _brief(m_dtr_act)

        rows = [
            ('RoboSegNet-EEF Scratch ', m_scr),
            ('RoboSegNet-EEF Finetune', m_ft),
            ('FACT Finetune          ', m_fact),
            (f'{method_tag} Random ', m_dtr_rand),
            (f'{method_tag} Active ', m_dtr_act),
        ]
        for label, m in rows:
            if m is None:
                continue
            print(
                f'  {label}: F1@1={m["f1@1.0"]:.4f} F1@2={m["f1@2.0"]:.4f} '
                f'F1@4={m["f1@4.0"]:.4f} mAP={m["map"]:.4f} '
                f'Seg50={m["seg_f1@50"]:.4f} Edit={m["edit_distance"]:.3f}'
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / 'data_efficiency_report.json'
    with out_json.open('w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    _save_svg_curve(report, Path(args.svg_out))
    print(f'\nSaved report to {out_json} and SVG figure to {args.svg_out}')


if __name__ == '__main__':
    main()
