#!/usr/bin/env python3
"""Train Diagnose-then-Repair (DTR-RoboSegNet) on the RoboSegNet dataset.

Two-stage training pipeline:
  1. Stage 1 trains DiagnoseBoundaryDETR from scratch on the 18 ID tasks with
     heteroscedastic Laplace uncertainty and synthetic visual/kinematic
     degradation self-supervision for 4D reliability scoring.
  2. Stage 2 freezes Stage 1 and trains four lightweight heterogeneous
     specialist refiners (~1.44M params total), followed by validation-only
     calibration of conditional routing thresholds.
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from data import load_multi_task_split
from models.diagnose_fact import DiagnoseFACTCriterion, corrupt_proprio_30hz
from models.diagnose_repair import (
    DiagnoseRepairConfig,
    DiagnoseRepairCriterion,
    DiagnoseThenRepairNet,
    SPECIALIST_NAMES,
    corrupt_kinematic_tokens,
    corrupt_visual_features,
    corrupt_visual_pair,
)
from models.temporal_disentangle import (
    apply_synchronized_time_warp,
    build_counterfactual_kinematic_stitch_batch,
)
from training.detr_utils import compute_detr_metrics
from training.dtr_dataset import PreloadedDTRDataset, collate_dtr_batch
from training.training_dataset import TrainingDatasetConfig
from utils.reproducibility import set_all_seeds


def _move_targets(
    targets: List[Dict[str, torch.Tensor]],
    device: torch.device,
) -> List[Dict[str, torch.Tensor]]:
    """Move target dictionaries onto the active compute device."""
    return [
        {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in target.items()
        }
        for target in targets
    ]


def _cosine_lr(
    epoch: int,
    total_epochs: int,
    warmup_epochs: int,
    base_lr: float,
    min_lr: float = 1e-6,
) -> float:
    """Compute linear-warmup cosine-annealing learning rate."""
    if epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(
        max(1, total_epochs - warmup_epochs)
    )
    decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * decay


@torch.no_grad()
def evaluate_loader(
    model: DiagnoseThenRepairNet,
    loader: DataLoader,
    device: torch.device,
    window_size: int,
    tolerances: List[float],
    mode: str = 'diagnose_only',
    always_on: bool = False,
    confidence_threshold: float = 0.5,
    compute_map: bool = False,
) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
    """Run inference over a loader and compute DETR metrics + diagnostics."""
    model.eval()
    all_pos: List[torch.Tensor] = []
    all_conf: List[torch.Tensor] = []
    all_targets: List[Dict[str, torch.Tensor]] = []
    all_rel: Dict[str, List[torch.Tensor]] = {
        name: [] for name in SPECIALIST_NAMES
    }
    all_cand: List[torch.Tensor] = []
    all_trig: List[torch.Tensor] = []
    all_prop_pos: List[torch.Tensor] = []
    all_prop_conf: List[torch.Tensor] = []

    for batch in loader:
        toks = batch['tokenized_actions'].to(device, non_blocking=True)
        dino = batch['dino_features'].to(device, non_blocking=True)
        dino_dense = (
            batch['dino_dense'].to(device, non_blocking=True)
            if 'dino_dense' in batch
            else None
        )
        prop30 = (
            batch['proprio_30hz'].to(device, non_blocking=True)
            if 'proprio_30hz' in batch
            else None
        )

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model(
                toks,
                dino,
                dino_dense=dino_dense,
                proprio_30hz=prop30,
                mode=mode,
                always_on=always_on,
            )

        all_pos.append(out['pred_positions'].float().cpu())
        all_conf.append(out['pred_confidences'].float().cpu())
        all_targets.extend(batch['targets'])
        for name in SPECIALIST_NAMES:
            all_rel[name].append(out[f'r_{name}'].float().cpu())
        if 'candidate_mask' in out:
            all_cand.append(out['candidate_mask'].cpu())
        if 'trigger_masks' in out:
            all_trig.append(out['trigger_masks'].cpu())
        if 'proprio_standalone' in out:
            all_prop_pos.append(
                out['proprio_standalone']['pred_positions'].float().cpu()
            )
            all_prop_conf.append(
                out['proprio_standalone']['pred_confidences'].float().cpu()
            )

    preds = {
        'pred_positions': torch.cat(all_pos, dim=0),
        'pred_confidences': torch.cat(all_conf, dim=0),
    }
    metrics = compute_detr_metrics(
        predictions=preds,
        targets=all_targets,
        window_size=window_size,
        confidence_threshold=confidence_threshold,
        tolerances=tolerances,
        confidence_thresholds_for_map=[0.3, 0.4, 0.5] if compute_map else [confidence_threshold],
        compute_map=True,
    )
    extras = {f'r_{name}': torch.cat(all_rel[name], dim=0) for name in SPECIALIST_NAMES}
    if all_cand:
        extras['candidate_mask'] = torch.cat(all_cand, dim=0)
    if all_trig:
        extras['trigger_masks'] = torch.cat(all_trig, dim=0)
    if all_prop_pos:
        prop_metrics = compute_detr_metrics(
            predictions={
                'pred_positions': torch.cat(all_prop_pos, dim=0),
                'pred_confidences': torch.cat(all_prop_conf, dim=0),
            },
            targets=all_targets,
            window_size=window_size,
            confidence_threshold=confidence_threshold,
            tolerances=tolerances,
            confidence_thresholds_for_map=[confidence_threshold],
            compute_map=True,
        )
        metrics['prop_f1@2.0'] = prop_metrics['f1@2.0']
        metrics['prop_seg_f1@50'] = prop_metrics['seg_f1@50']
    return metrics, extras


def calibrate_fact_kin_head(
    model: DiagnoseThenRepairNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 6,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
) -> Dict[str, float]:
    """Fine-tune only FACT ``kin_rel_head`` with frozen backbone on ID splits.

    Preserves Stage-1 boundary predictions, ``R_temp``, ``R_vis``, ``R_sem``,
    and all Stage-2 parameters while bringing the lightweight kinematic
    reliability head to convergence with visual-shift and single-arm
    embodiment invariance.

    Args:
        model: Full ``DiagnoseThenRepairNet`` with ``fact`` Stage-1 backbone.
        train_loader: ID training DataLoader with dense visual & 30 Hz proprio.
        val_loader: ID validation DataLoader for selecting the best epoch.
        device: Target compute device.
        epochs: Number of calibration epochs for ``kin_rel_head``.
        lr: Initial AdamW learning rate.
        weight_decay: AdamW weight decay.

    Returns:
        Summary dictionary containing best epoch and ID validation AUROC.
    """
    from sklearn.metrics import roc_auc_score

    def _corrupt_physical_kinematics(prop: torch.Tensor) -> torch.Tensor:
        """Apply purely physical kinematic failures (freeze/jitter/dropout)."""
        out = prop.clone()
        bsz, seq_len, _ = out.shape
        for b in range(bsz):
            draw = float(torch.rand(1).item())
            if draw < 0.50:
                span = int(
                    torch.randint(
                        max(seq_len // 3, 1),
                        max((2 * seq_len) // 3, 2),
                        (1,),
                    ).item()
                )
                start = int(
                    torch.randint(0, max(1, seq_len - span + 1), (1,)).item()
                )
                out[b, start : start + span, :] = out[b, start : start + 1, :]
            elif draw < 0.85:
                sigma = 0.8 + 1.7 * float(torch.rand(1).item())
                out[b] = out[b] + torch.randn_like(out[b]) * sigma
            else:
                span = int(
                    torch.randint(
                        max(seq_len // 2, 1), max((4 * seq_len) // 5, 2), (1,)
                    ).item()
                )
                start = int(
                    torch.randint(0, max(1, seq_len - span + 1), (1,)).item()
                )
                out[b, start : start + span, :] = 0.0
        return out

    def _augment_clean_invariance(
        dino: torch.Tensor,
        dino_dense: torch.Tensor,
        prop: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Perturb vision and arm activity while keeping clean kinematics."""
        _, dd_aug, _ = corrupt_visual_pair(
            dino,
            dino_dense,
            num_frames=model.config.num_dino_frames,
            prob=0.30,
            force_all=False,
        )
        prop_aug = prop.clone()
        if prop_aug.shape[-1] == 30:
            bsz = prop_aug.shape[0]
            single_mask = torch.rand(bsz, device=prop_aug.device) < 0.25
            if single_mask.any():
                side = torch.rand(bsz, device=prop_aug.device) < 0.5
                mask_l = single_mask & side
                mask_r = single_mask & (~side)
                if mask_l.any():
                    prop_aug[mask_l, :, :13] = 0.0
                    prop_aug[mask_l, :, 28:30] = 0.0
                if mask_r.any():
                    prop_aug[mask_r, :, 13:26] = 0.0
                    prop_aug[mask_r, :, 28:30] = 0.0
        return dd_aug, prop_aug

    orig_req_grad = {
        name: param.requires_grad for name, param in model.named_parameters()
    }
    for param in model.parameters():
        param.requires_grad = False
    for param in model.stage1.kin_rel_head.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(
        model.stage1.kin_rel_head.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )

    best_auroc = -1.0
    best_epoch = 0
    best_head_state = copy.deepcopy(model.stage1.kin_rel_head.state_dict())

    print('\n' + '=' * 80)
    print('CALIBRATION: Frozen-Backbone FACT kin_rel_head Convergence')
    print('=' * 80)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.eval()
        model.stage1.kin_rel_head.train()
        loss_sum = 0.0
        num_batches = 0
        for batch in train_loader:
            dino = batch['dino_features'].to(device, non_blocking=True)
            dino_dense = batch['dino_dense'].to(device, non_blocking=True)
            prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
            dd_clean, prop_clean = _augment_clean_invariance(
                dino, dino_dense, prop30
            )
            prop_kc = _corrupt_physical_kinematics(prop30)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                out_clean = model.stage1(dd_clean, prop_clean)
                out_corrupt = model.stage1(dino_dense, prop_kc)
            logits_clean = out_clean['r_kin_logits_frame'].float()
            logits_corrupt = out_corrupt['r_kin_logits_frame'].float()
            loss = 0.5 * (
                F.binary_cross_entropy_with_logits(
                    logits_clean, torch.ones_like(logits_clean)
                )
                + F.binary_cross_entropy_with_logits(
                    logits_corrupt, torch.zeros_like(logits_corrupt)
                )
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.stage1.kin_rel_head.parameters(), 1.0
            )
            optimizer.step()
            loss_sum += float(loss.item())
            num_batches += 1
        scheduler.step()

        model.eval()
        clean_scores: List[np.ndarray] = []
        corrupt_scores: List[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                dino_dense = batch['dino_dense'].to(device, non_blocking=True)
                prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
                prop_kc, _ = corrupt_proprio_30hz(prop30, force_all=True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16
                ):
                    oc = model.stage1(dino_dense, prop30)
                    ok = model.stage1(dino_dense, prop_kc)
                clean_scores.append(oc['r_kin'].float().mean(dim=1).cpu().numpy())
                corrupt_scores.append(
                    ok['r_kin'].float().mean(dim=1).cpu().numpy()
                )
        sc_clean = np.concatenate(clean_scores)
        sc_corrupt = np.concatenate(corrupt_scores)
        auroc = float(
            roc_auc_score(
                np.concatenate(
                    [np.ones_like(sc_clean), np.zeros_like(sc_corrupt)]
                ),
                np.concatenate([sc_clean, sc_corrupt]),
            )
        )
        print(
            f'  [KinHead Ep {epoch:02d}/{epochs}] '
            f'loss={loss_sum / max(num_batches, 1):.4f} '
            f'| val_auroc={auroc:.4f} '
            f'clean_mean={sc_clean.mean():.3f} '
            f'corrupt_mean={sc_corrupt.mean():.3f} '
            f'({time.time() - t0:.1f}s)'
        )
        if auroc > best_auroc:
            best_auroc = auroc
            best_epoch = epoch
            best_head_state = copy.deepcopy(
                model.stage1.kin_rel_head.state_dict()
            )

    model.stage1.kin_rel_head.load_state_dict(best_head_state)
    for name, param in model.named_parameters():
        param.requires_grad = orig_req_grad[name]
    return {
        'best_epoch': float(best_epoch),
        'val_kin_auroc': best_auroc,
    }


@torch.no_grad()
def calibrate_routing_thresholds(
    model: DiagnoseThenRepairNet,
    val_loader: DataLoader,
    device: torch.device,
    window_size: int,
    tolerances: List[float],
    confidence_threshold: float = 0.5,
) -> Tuple[Tuple[float, float, float, float], Dict[str, Any]]:
    """Calibrate per-dimension routing thresholds strictly on validation split.

    Searches quantile-based thresholds so conditional routing preserves accuracy
    while skipping specialists on high-reliability candidates.
    """
    model.eval()
    all_stage1_pos: List[torch.Tensor] = []
    all_stage1_logits: List[torch.Tensor] = []
    all_stage1_conf: List[torch.Tensor] = []
    all_rel: List[torch.Tensor] = []
    all_dt: List[torch.Tensor] = []
    all_dl: List[torch.Tensor] = []
    all_prop_pos: List[torch.Tensor] = []
    all_prop_logits: List[torch.Tensor] = []
    all_targets: List[Dict[str, torch.Tensor]] = []
    corrupt_r_vis_wins: List[torch.Tensor] = []
    corrupt_r_kin_wins: List[torch.Tensor] = []

    for batch in val_loader:
        toks = batch['tokenized_actions'].to(device, non_blocking=True)
        dino = batch['dino_features'].to(device, non_blocking=True)
        dino_dense = batch['dino_dense'].to(device, non_blocking=True)
        prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model(
                toks,
                dino,
                dino_dense=dino_dense,
                proprio_30hz=prop30,
                mode='repair_eval',
                always_on=True,
            )
            if model.config.stage1_backbone == 'fact':
                _, dino_dc, _ = corrupt_visual_pair(
                    dino,
                    dino_dense,
                    num_frames=model.config.num_dino_frames,
                    force_all=True,
                )
                out_vc = model(
                    toks,
                    dino,
                    dino_dense=dino_dc,
                    proprio_30hz=prop30,
                    mode='diagnose_only',
                )
                prop_kc, _ = corrupt_proprio_30hz(prop30, force_all=True)
                out_kc = model(
                    toks,
                    dino,
                    dino_dense=dino_dense,
                    proprio_30hz=prop_kc,
                    mode='diagnose_only',
                )
            else:
                dino_c, _ = corrupt_visual_features(
                    dino,
                    num_frames=model.config.num_dino_frames,
                    force_all=True,
                )
                out_vc = model(toks, dino_c, mode='diagnose_only')
                toks_c, _ = corrupt_kinematic_tokens(
                    toks,
                    vocab_size=model.config.vocab_size,
                    force_all=True,
                )
                out_kc = model(toks_c, dino, mode='diagnose_only')
        all_stage1_pos.append(out['stage1_positions'].float().cpu())
        all_stage1_logits.append(out['stage1_conf_logits'].float().cpu())
        all_stage1_conf.append(out['stage1_confidences'].float().cpu())
        rel = torch.stack(
            [out[f'r_{n}'].float().cpu() for n in SPECIALIST_NAMES], dim=-1
        )
        all_rel.append(rel)
        all_dt.append(out['delta_t_stack'].float().cpu())
        all_dl.append(out['delta_l_stack'].float().cpu())
        all_prop_pos.append(
            out['proprio_standalone']['pred_positions'].float().cpu()
        )
        all_prop_logits.append(
            out['proprio_standalone']['pred_conf_logits'].float().cpu()
        )
        all_targets.extend(batch['targets'])
        corrupt_r_vis_wins.append(out_vc['r_vis'].float().mean(dim=1).cpu())
        corrupt_r_kin_wins.append(out_kc['r_kin'].float().mean(dim=1).cpu())

    pos1 = torch.cat(all_stage1_pos, dim=0)
    logit1 = torch.cat(all_stage1_logits, dim=0)
    conf1 = torch.cat(all_stage1_conf, dim=0)
    rel_stack = torch.cat(all_rel, dim=0)
    dt_stack = torch.cat(all_dt, dim=0)
    dl_stack = torch.cat(all_dl, dim=0)
    prop_pos = torch.cat(all_prop_pos, dim=0)
    prop_logits = torch.cat(all_prop_logits, dim=0)

    # Calibrate severe visual-failure fallback threshold on val split only.
    clean_r_vis_win = rel_stack[..., 1].mean(dim=1)
    corrupt_r_vis_win = torch.cat(corrupt_r_vis_wins, dim=0)
    q_low_clean = float(torch.quantile(clean_r_vis_win, 0.02).item())
    q_high_corrupt = float(torch.quantile(corrupt_r_vis_win, 0.98).item())
    if q_high_corrupt < q_low_clean:
        vis_fb_thresh = 0.5 * (q_low_clean + q_high_corrupt)
    else:
        vis_fb_thresh = min(0.25, 0.5 * q_low_clean)
    vis_fb_thresh = float(max(0.05, min(0.45, vis_fb_thresh)))
    model.set_vis_fallback_threshold(vis_fb_thresh)
    print(
        f'  Val severe visual fallback threshold: {vis_fb_thresh:.4f} '
        f'(clean q02={q_low_clean:.4f}, corrupt q98={q_high_corrupt:.4f})'
    )

    # Calibrate severe kinematic-failure gating threshold on val split only.
    # Use constrained Youden's J (FPR_clean <= 0.02) to catch kinematic
    # failures without disrupting clean trajectories.
    clean_r_kin_win = rel_stack[..., 2].mean(dim=1)
    corrupt_r_kin_win = torch.cat(corrupt_r_kin_wins, dim=0)
    qk_low_clean = float(torch.quantile(clean_r_kin_win, 0.02).item())
    qk_high_corrupt = float(torch.quantile(corrupt_r_kin_win, 0.98).item())
    grid = torch.linspace(0.05, 0.70, steps=131)
    best_j = -1.0
    kin_fb_thresh = float(max(0.05, min(0.65, qk_low_clean)))
    best_tpr = 0.0
    best_fpr = 0.0
    for cand_t in grid.tolist():
        fpr = float((clean_r_kin_win < cand_t).float().mean().item())
        if fpr > 0.02:
            continue
        tpr = float((corrupt_r_kin_win < cand_t).float().mean().item())
        youden_j = tpr - fpr
        if youden_j > best_j:
            best_j = youden_j
            kin_fb_thresh = float(cand_t)
            best_tpr = tpr
            best_fpr = fpr
    if best_j < 0.0:
        best_fpr = float((clean_r_kin_win < kin_fb_thresh).float().mean().item())
        best_tpr = float(
            (corrupt_r_kin_win < kin_fb_thresh).float().mean().item()
        )
    model.set_kin_fallback_threshold(kin_fb_thresh)
    print(
        f'  Val severe kinematic fallback threshold: {kin_fb_thresh:.4f} '
        f'(TPR={best_tpr:.3f}, FPR={best_fpr:.3f}, '
        f'clean q02={qk_low_clean:.4f}, corrupt q98={qk_high_corrupt:.4f})'
    )

    cand_mask = conf1 > model.config.candidate_conf_threshold
    slope = model.gate_slope.detach().cpu().view(1, 1, 4)
    bias = model.gate_bias.detach().cpu().view(1, 1, 4)
    soft_gates = torch.sigmoid(slope * (1.0 - rel_stack) + bias)
    vis_low = clean_r_vis_win < vis_fb_thresh
    kin_low = clean_r_kin_win < kin_fb_thresh
    severe_kin_fail = kin_low & ((~vis_low) | (clean_r_kin_win < clean_r_vis_win))
    severe_vis_fail = vis_low & (~severe_kin_fail)

    # Evaluate always-on reference on val (matching full inference recovery).
    always_trig = cand_mask.unsqueeze(-1).expand(-1, -1, 4).clone()
    if severe_vis_fail.any():
        always_trig[severe_vis_fail, :, 2] = False
        always_trig[severe_vis_fail, :, 3] = False
    if severe_kin_fail.any():
        always_trig[severe_kin_fail, :, :] = False
    always_weights = soft_gates * always_trig.float()
    always_pos = (pos1 + (always_weights * dt_stack).sum(dim=-1)).clamp(0.0, 1.0)
    always_logits = logit1 + (always_weights * dl_stack).sum(dim=-1)
    always_pos, always_logits = DiagnoseThenRepairNet.apply_proposal_recovery(
        refined_positions=always_pos,
        refined_conf_logits=always_logits,
        prop_pos=prop_pos,
        prop_logits=prop_logits,
        severe_vis_fail=severe_vis_fail,
        vis_triggered_rows=(
            always_trig[..., 1].any(dim=1) & (~severe_kin_fail)
        ),
        proposal_recovery_min_dist=model.config.proposal_recovery_min_dist,
        proposal_recovery_conf=model.config.proposal_recovery_conf,
        candidate_conf_threshold=model.config.candidate_conf_threshold,
    )
    always_conf = torch.sigmoid(always_logits)
    always_metrics = compute_detr_metrics(
        {'pred_positions': always_pos, 'pred_confidences': always_conf},
        all_targets,
        window_size=window_size,
        confidence_threshold=confidence_threshold,
        tolerances=tolerances,
        confidence_thresholds_for_map=[confidence_threshold],
        compute_map=True,
    )
    always_score = 0.5 * (
        always_metrics['f1@2.0'] + always_metrics['seg_f1@50']
    )

    # Quantile sweep over candidate reliability distribution
    cand_rel = rel_stack[cand_mask]  # (N_cand, 4)
    best_choice: Dict[str, Any] = {}
    best_obj = -1e9

    # Sweep uniform quantile targets matching full inference routing + recovery.
    for q in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
        taus = [float(torch.quantile(cand_rel[:, i], q).item()) for i in range(4)]
        tau_t = torch.tensor(taus).view(1, 1, 4)
        trig = cand_mask.unsqueeze(-1) & (rel_stack < tau_t)
        if severe_vis_fail.any():
            trig[severe_vis_fail, :, 2] = False
            trig[severe_vis_fail, :, 3] = False
        if severe_kin_fail.any():
            trig[severe_kin_fail, :, :] = False
        weights = soft_gates * trig.float()
        ref_pos = (pos1 + (weights * dt_stack).sum(dim=-1)).clamp(0.0, 1.0)
        ref_logits = logit1 + (weights * dl_stack).sum(dim=-1)
        ref_pos, ref_logits = DiagnoseThenRepairNet.apply_proposal_recovery(
            refined_positions=ref_pos,
            refined_conf_logits=ref_logits,
            prop_pos=prop_pos,
            prop_logits=prop_logits,
            severe_vis_fail=severe_vis_fail,
            vis_triggered_rows=(
                trig[..., 1].any(dim=1) & (~severe_kin_fail)
            ),
            proposal_recovery_min_dist=model.config.proposal_recovery_min_dist,
            proposal_recovery_conf=model.config.proposal_recovery_conf,
            candidate_conf_threshold=model.config.candidate_conf_threshold,
        )
        ref_conf = torch.sigmoid(ref_logits)
        m = compute_detr_metrics(
            {'pred_positions': ref_pos, 'pred_confidences': ref_conf},
            all_targets,
            window_size=window_size,
            confidence_threshold=confidence_threshold,
            tolerances=tolerances,
            confidence_thresholds_for_map=[confidence_threshold],
            compute_map=True,
        )
        score = 0.5 * (m['f1@2.0'] + m['seg_f1@50'])
        mean_cand_trig = float(
            trig[cand_mask].float().mean().item()
        )
        # Balance accuracy and compute savings without over-penalizing recall.
        obj = score - 0.01 * mean_cand_trig
        print(
            f'  Val calibration q={q:.2f}: taus={[round(t, 3) for t in taus]} '
            f'| f1@2={m["f1@2.0"]:.4f} f1@4={m["f1@4.0"]:.4f} '
            f'seg50={m["seg_f1@50"]:.4f} cand_trig={mean_cand_trig:.3f}'
        )
        if obj > best_obj:
            best_obj = obj
            best_choice = {
                'quantile': q,
                'taus': taus,
                'vis_fallback_threshold': vis_fb_thresh,
                'kin_fallback_threshold': kin_fb_thresh,
                'kin_fallback_val_tpr': best_tpr,
                'kin_fallback_val_fpr': best_fpr,
                'val_f1@2.0': m['f1@2.0'],
                'val_f1@4.0': m['f1@4.0'],
                'val_seg_f1@50': m['seg_f1@50'],
                'always_on_val_f1@2.0': always_metrics['f1@2.0'],
                'always_on_val_seg_f1@50': always_metrics['seg_f1@50'],
                'always_on_score': always_score,
                'candidate_trigger_rate': mean_cand_trig,
            }

    taus_tuple = tuple(best_choice['taus'])
    model.set_routing_thresholds(*taus_tuple)
    return taus_tuple, best_choice


def train_stage1(
    model: DiagnoseThenRepairNet,
    criterion: DiagnoseRepairCriterion,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Train Stage-1 DiagnoseBoundaryDETR from scratch with early stopping."""
    train_cfg = cfg['training']
    model_cfg = cfg['model']
    num_epochs = int(train_cfg['stage1_epochs'])
    patience = int(train_cfg['stage1_patience'])
    base_lr = float(train_cfg['stage1_lr'])
    warmup_epochs = int(train_cfg['stage1_warmup_epochs'])
    grad_accum = int(train_cfg['stage1_grad_accum'])
    clip_val = float(train_cfg['gradient_clip_val'])
    tolerances = list(train_cfg['metric_tolerances'])
    window_size = int(cfg['data']['window_size'])
    is_fact = model.config.stage1_backbone == 'fact'
    fact_criterion = (
        DiagnoseFACTCriterion(
            num_action_queries=int(model.config.fact_num_action_queries),
            window_size=window_size,
            laplace_weight=float(train_cfg['laplace_weight']),
            temp_rank_weight=float(train_cfg.get('temp_rank_weight', 0.50)),
            temp_reliability_alpha=float(model.config.temp_reliability_alpha),
            reliability_weight=float(train_cfg['reliability_weight']),
            contrastive_weight=float(train_cfg['contrastive_weight']),
            contrastive_temperature=float(
                model.config.contrastive_temperature
            ),
        )
        if is_fact
        else None
    )

    optimizer = torch.optim.AdamW(
        model.stage1.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg['stage1_weight_decay']),
    )

    best_val_score = -1.0
    best_state: Dict[str, torch.Tensor] = {}
    best_epoch = -1
    no_improve = 0
    history: List[Dict[str, float]] = []

    print('\n' + '=' * 80)
    print('STAGE 1: Training DiagnoseBoundaryDETR (Coarse + 4D Reliability)')
    print('=' * 80)

    for epoch in range(num_epochs):
        t0 = time.time()
        lr = _cosine_lr(epoch, num_epochs, warmup_epochs, base_lr)
        for group in optimizer.param_groups:
            group['lr'] = lr

        model.stage1.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sums = {'total': 0.0, 'pos': 0.0, 'conf': 0.0, 'rel': 0.0}
        num_batches = len(train_loader)

        for step, batch in enumerate(train_loader):
            toks = batch['tokenized_actions'].to(device, non_blocking=True)
            dino = batch['dino_features'].to(device, non_blocking=True)
            dense_lbl = batch['dense_labels'].to(device, non_blocking=True)
            targets = _move_targets(batch['targets'], device)

            if is_fact:
                assert fact_criterion is not None
                dino_dense = batch['dino_dense'].to(device, non_blocking=True)
                prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
                _, dino_dc, vis_mask = corrupt_visual_pair(
                    dino,
                    dino_dense,
                    num_frames=model_cfg['num_dino_frames'],
                    prob=float(model_cfg['vis_corrupt_prob']),
                )
                prop_kc, kin_mask = corrupt_proprio_30hz(
                    prop30, prob=float(model_cfg['kin_corrupt_prob'])
                )
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16
                ):
                    out_clean = model(
                        toks,
                        dino,
                        dino_dense=dino_dense,
                        proprio_30hz=prop30,
                        mode='diagnose_only',
                    )
                    out_vc = (
                        model(
                            toks[vis_mask],
                            dino[vis_mask],
                            dino_dense=dino_dc[vis_mask],
                            proprio_30hz=prop30[vis_mask],
                            mode='diagnose_only',
                        )
                        if vis_mask.any()
                        else None
                    )
                    out_kc = (
                        model(
                            toks[kin_mask],
                            dino[kin_mask],
                            dino_dense=dino_dense[kin_mask],
                            proprio_30hz=prop_kc[kin_mask],
                            mode='diagnose_only',
                        )
                        if kin_mask.any()
                        else None
                    )
                vis_c_mask_sub = (
                    torch.ones(
                        int(vis_mask.sum().item()),
                        dtype=torch.bool,
                        device=device,
                    )
                    if out_vc is not None
                    else None
                )
                kin_c_mask_sub = (
                    torch.ones(
                        int(kin_mask.sum().item()),
                        dtype=torch.bool,
                        device=device,
                    )
                    if out_kc is not None
                    else None
                )
                kin_c_targets = (
                    [
                        targets[i]
                        for i in torch.nonzero(kin_mask, as_tuple=False)
                        .squeeze(-1)
                        .tolist()
                    ]
                    if out_kc is not None
                    else None
                )
                losses = fact_criterion.compute_stage1_loss(
                    out_clean,
                    targets,
                    vis_corrupt_outputs=out_vc,
                    vis_corrupt_mask=vis_c_mask_sub,
                    kin_corrupt_outputs=out_kc,
                    kin_corrupt_mask=kin_c_mask_sub,
                    kin_corrupt_targets=kin_c_targets,
                )
                loss = losses['total_loss'] / grad_accum
            else:
                dino_in, vis_mask = corrupt_visual_features(
                    dino,
                    num_frames=model_cfg['num_dino_frames'],
                    prob=float(model_cfg['vis_corrupt_prob']),
                )
                toks_in, kin_mask = corrupt_kinematic_tokens(
                    toks,
                    vocab_size=model_cfg['vocab_size'],
                    prob=float(model_cfg['kin_corrupt_prob']),
                )

                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16
                ):
                    out = model(toks_in, dino_in, mode='diagnose_only')
                out_fp32 = {
                    k: v.float() if isinstance(v, torch.Tensor) else v
                    for k, v in out.items()
                }
                losses = criterion.compute_stage1_loss(
                    out_fp32, targets, dense_lbl, vis_mask, kin_mask
                )
                loss = losses['loss_total'] / grad_accum

            loss.backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == num_batches:
                torch.nn.utils.clip_grad_norm_(
                    model.stage1.parameters(), clip_val
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if is_fact:
                loss_sums['total'] += float(losses['total_loss'].item())
                loss_sums['pos'] += float(losses['fact_loss'].item())
                loss_sums['conf'] += float(losses['loss_laplace'].item())
                loss_sums['rel'] += float(
                    (
                        losses['loss_vis_rel']
                        + losses['loss_kin_rel']
                        + losses['loss_sem']
                    ).item()
                )
            else:
                loss_sums['total'] += float(losses['loss_total'].item())
                loss_sums['pos'] += float(losses['loss_position'].item())
                loss_sums['conf'] += float(losses['loss_confidence'].item())
                loss_sums['rel'] += float(losses['loss_reliability'].item())

        val_metrics, val_extras = evaluate_loader(
            model,
            val_loader,
            device,
            window_size=window_size,
            tolerances=tolerances,
            mode='diagnose_only',
            confidence_threshold=float(train_cfg['confidence_threshold']),
            compute_map=False,
        )
        val_score = 0.5 * (
            val_metrics['f1@2.0'] + val_metrics['f1@4.0']
        )
        elapsed = time.time() - t0

        rec = {
            'epoch': epoch + 1,
            'train_loss': loss_sums['total'] / max(1, num_batches),
            'train_rel': loss_sums['rel'] / max(1, num_batches),
            'val_f1@1.0': val_metrics['f1@1.0'],
            'val_f1@2.0': val_metrics['f1@2.0'],
            'val_f1@4.0': val_metrics['f1@4.0'],
            'val_seg_f1@50': val_metrics['seg_f1@50'],
            'val_score': val_score,
            'r_temp_mean': float(val_extras['r_temp'].mean().item()),
            'r_vis_mean': float(val_extras['r_vis'].mean().item()),
            'r_kin_mean': float(val_extras['r_kin'].mean().item()),
            'r_sem_mean': float(val_extras['r_sem'].mean().item()),
        }
        history.append(rec)

        if val_score > best_val_score + 1e-4:
            best_val_score = val_score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.stage1.state_dict())
            no_improve = 0
            tag = '*'
        else:
            no_improve += 1
            tag = ' '

        if (epoch + 1) % 5 == 0 or tag == '*' or epoch == 0:
            print(
                f'[S1 Ep {epoch+1:3d}/{num_epochs}] {tag} '
                f'loss={rec["train_loss"]:.3f} rel={rec["train_rel"]:.3f} | '
                f'val F1@1={rec["val_f1@1.0"]:.3f} '
                f'F1@2={rec["val_f1@2.0"]:.3f} '
                f'F1@4={rec["val_f1@4.0"]:.3f} '
                f'Seg50={rec["val_seg_f1@50"]:.3f} | '
                f'R=[{rec["r_temp_mean"]:.2f},{rec["r_vis_mean"]:.2f},'
                f'{rec["r_kin_mean"]:.2f},{rec["r_sem_mean"]:.2f}] '
                f'({elapsed:.1f}s)'
            )

        if no_improve >= patience:
            print(
                f'Stage 1 early stopping at epoch {epoch + 1} '
                f'(best epoch {best_epoch}, score={best_val_score:.4f})'
            )
            break

    model.stage1.load_state_dict(best_state)
    return best_state, {
        'best_epoch': best_epoch,
        'best_val_score': best_val_score,
        'history': history,
    }


def train_stage2(
    model: DiagnoseThenRepairNet,
    criterion: DiagnoseRepairCriterion,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Train Stage-2 lightweight heterogeneous specialists with frozen Stage 1."""
    train_cfg = cfg['training']
    model_cfg = cfg['model']
    num_epochs = int(train_cfg['stage2_epochs'])
    patience = int(train_cfg['stage2_patience'])
    base_lr = float(train_cfg['stage2_lr'])
    warmup_epochs = int(train_cfg['stage2_warmup_epochs'])
    clip_val = float(train_cfg['gradient_clip_val'])
    spec_drop = float(train_cfg['stage2_specialist_dropout'])
    tolerances = list(train_cfg['metric_tolerances'])
    window_size = int(cfg['data']['window_size'])

    model.freeze_stage1()
    model.stage1.eval()
    spec_params = model.specialist_parameters()
    optimizer = torch.optim.AdamW(
        spec_params,
        lr=base_lr,
        weight_decay=float(train_cfg['stage2_weight_decay']),
    )

    best_val_score = -1.0
    best_state: Dict[str, torch.Tensor] = {}
    best_epoch = -1
    no_improve = 0
    history: List[Dict[str, float]] = []

    print('\n' + '=' * 80)
    print('STAGE 2: Training 4 Lightweight Heterogeneous Specialist Refiners')
    print('=' * 80)

    for epoch in range(num_epochs):
        t0 = time.time()
        lr = _cosine_lr(epoch, num_epochs, warmup_epochs, base_lr)
        for group in optimizer.param_groups:
            group['lr'] = lr

        model.train()
        model.stage1.eval()
        loss_sums = {
            'total': 0.0,
            'pos': 0.0,
            'conf': 0.0,
            'aux': 0.0,
            'prop': 0.0,
        }
        num_batches = len(train_loader)

        for batch in train_loader:
            toks = batch['tokenized_actions'].to(device, non_blocking=True)
            dino = batch['dino_features'].to(device, non_blocking=True)
            dino_dense = batch['dino_dense'].to(device, non_blocking=True)
            prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
            targets = _move_targets(batch['targets'], device)

            # Corrupt Stage-1 coarse modalities while preserving asymmetric
            # specialist clean signals (visual occlusion -> proprio rescues;
            # teleop hesitation -> visual diff verifier rescues).
            dino_in, dino_dense_in, vis_mask = corrupt_visual_pair(
                dino,
                dino_dense,
                num_frames=model_cfg['num_dino_frames'],
                prob=float(train_cfg['stage2_vis_corrupt_prob']),
            )
            toks_in, _ = corrupt_kinematic_tokens(
                toks,
                vocab_size=model_cfg['vocab_size'],
                prob=float(train_cfg['stage2_kin_corrupt_prob']),
            )
            if model.config.stage1_backbone == 'fact':
                prop30_s1, _ = corrupt_proprio_30hz(
                    prop30, prob=float(train_cfg['stage2_kin_corrupt_prob'])
                )
            else:
                prop30_s1 = prop30

            optimizer.zero_grad(set_to_none=True)
            use_disentangle = bool(model.config.temporal_disentangle)
            prop30_in = prop30
            dino_dense_step = dino_dense_in
            targets_step = targets
            stage1_override = None

            if use_disentangle:
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16
                    ):
                        if model.config.stage1_backbone == 'fact':
                            s1_raw = model.stage1(dino_dense_in, prop30_s1)
                        else:
                            s1_raw = model.stage1(toks_in, dino_in)
                prop30_in, dino_dense_step, pos1_w, targets_step = (
                    apply_synchronized_time_warp(
                        prop30,
                        dino_dense_in,
                        s1_raw['pred_positions'].float(),
                        targets,
                        prob=float(model.config.time_warp_prob),
                    )
                )
                stage1_override = dict(s1_raw)
                stage1_override['pred_positions'] = pos1_w.to(
                    s1_raw['pred_positions'].dtype
                )

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                out = model(
                    toks_in,
                    dino_in,
                    dino_dense=dino_dense_step,
                    proprio_30hz=prop30_in,
                    mode='repair_train',
                    specialist_dropout=spec_drop,
                    stage1_out_override=stage1_override,
                )
            out_fp32 = {}
            for k, v in out.items():
                if isinstance(v, torch.Tensor):
                    out_fp32[k] = v.float()
                elif k == 'specialist_preds':
                    out_fp32[k] = {
                        sn: {sk: sv.float() for sk, sv in sd.items()}
                        for sn, sd in v.items()
                    }
                elif k == 'proprio_standalone':
                    out_fp32[k] = {sk: sv.float() for sk, sv in v.items()}
                else:
                    out_fp32[k] = v
            losses = criterion.compute_stage2_loss(
                out_fp32, targets_step, vis_corrupt_mask=vis_mask
            )

            if (
                use_disentangle
                and float(model.config.counterfactual_stitch_weight) > 0.0
            ):
                stitched = build_counterfactual_kinematic_stitch_batch(
                    prop30,
                    targets,
                    task_ids=batch.get('task_ids'),
                )
                if stitched is not None:
                    st_prop, st_targets = stitched
                    if (
                        model.config.proprio_mode == 'eef'
                        and st_prop.shape[-1] == 30
                    ):
                        st_prop = model._augment_eef_batch(st_prop)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16
                    ):
                        st_pos, st_logits = (
                            model.vis_refiner.forward_standalone_only(st_prop)
                        )
                    loss_cf = criterion.compute_standalone_loss(
                        st_pos.float(), st_logits.float(), st_targets
                    )
                    cf_w = float(model.config.counterfactual_stitch_weight)
                    losses['loss_total'] = losses['loss_total'] + cf_w * loss_cf
                    losses['loss_prop_standalone'] = (
                        losses['loss_prop_standalone'] + cf_w * loss_cf
                    )

            losses['loss_total'].backward()
            torch.nn.utils.clip_grad_norm_(spec_params, clip_val)
            optimizer.step()

            loss_sums['total'] += float(losses['loss_total'].item())
            loss_sums['pos'] += float(losses['loss_position'].item())
            loss_sums['conf'] += float(losses['loss_confidence'].item())
            loss_sums['aux'] += float(losses['loss_aux'].item())
            loss_sums['prop'] += float(losses['loss_prop_standalone'].item())

        val_metrics, _ = evaluate_loader(
            model,
            val_loader,
            device,
            window_size=window_size,
            tolerances=tolerances,
            mode='repair_eval',
            always_on=True,
            confidence_threshold=float(train_cfg['confidence_threshold']),
            compute_map=False,
        )
        val_score = (
            0.35 * val_metrics['f1@2.0']
            + 0.25 * val_metrics['f1@4.0']
            + 0.25 * val_metrics['seg_f1@50']
            + 0.15 * val_metrics.get('prop_f1@2.0', 0.0)
        )
        elapsed = time.time() - t0

        rec = {
            'epoch': epoch + 1,
            'train_loss': loss_sums['total'] / max(1, num_batches),
            'train_aux': loss_sums['aux'] / max(1, num_batches),
            'train_prop': loss_sums['prop'] / max(1, num_batches),
            'val_f1@1.0': val_metrics['f1@1.0'],
            'val_f1@2.0': val_metrics['f1@2.0'],
            'val_f1@4.0': val_metrics['f1@4.0'],
            'val_seg_f1@50': val_metrics['seg_f1@50'],
            'val_prop_f1@2.0': val_metrics.get('prop_f1@2.0', 0.0),
            'val_score': val_score,
        }
        history.append(rec)

        if val_score > best_val_score + 1e-4:
            best_val_score = val_score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            tag = '*'
        else:
            no_improve += 1
            tag = ' '

        if (epoch + 1) % 3 == 0 or tag == '*' or epoch == 0:
            print(
                f'[S2 Ep {epoch+1:3d}/{num_epochs}] {tag} '
                f'loss={rec["train_loss"]:.3f} aux={rec["train_aux"]:.3f} '
                f'prop={rec["train_prop"]:.3f} | '
                f'val F1@1={rec["val_f1@1.0"]:.3f} '
                f'F1@2={rec["val_f1@2.0"]:.3f} '
                f'F1@4={rec["val_f1@4.0"]:.3f} '
                f'Seg50={rec["val_seg_f1@50"]:.3f} '
                f'PropF1@2={rec["val_prop_f1@2.0"]:.3f} '
                f'({elapsed:.1f}s)'
            )

        if no_improve >= patience:
            print(
                f'Stage 2 early stopping at epoch {epoch + 1} '
                f'(best epoch {best_epoch}, score={best_val_score:.4f})'
            )
            break

    model.load_state_dict(best_state)
    return best_state, {
        'best_epoch': best_epoch,
        'best_val_score': best_val_score,
        'history': history,
    }


def main() -> None:
    """Run two-stage Diagnose-then-Repair training and val calibration."""
    parser = argparse.ArgumentParser(
        description='Train Diagnose-then-Repair (DTR-RoboSegNet)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/experiments/diagnose_repair.yaml',
        help='Path to YAML configuration file.',
    )
    parser.add_argument(
        '--resume-stage1',
        type=str,
        default='',
        help='Optional path to a saved Stage-1 checkpoint to skip Stage 1.',
    )
    parser.add_argument(
        '--recalibrate-kin-only',
        type=str,
        default='',
        help=(
            'Optional path to an existing full checkpoint to run frozen-'
            'backbone FACT kin_rel_head calibration and ID val threshold '
            're-calibration without retraining Stage 1/2.'
        ),
    )
    parser.add_argument(
        '--kin-calib-epochs',
        type=int,
        default=6,
        help='Epochs for frozen-backbone FACT kin_rel_head calibration.',
    )
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)

    set_all_seeds(int(cfg['training']['seed']))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    data_cfg = cfg['data']
    t_load = time.time()
    train_trajs = load_multi_task_split(
        'train', task_ids=data_cfg['train_task_ids'], meta_dir=data_cfg['meta_dir']
    )
    val_trajs = load_multi_task_split(
        'val', task_ids=data_cfg['eval_task_ids'], meta_dir=data_cfg['meta_dir']
    )
    ds_cfg = TrainingDatasetConfig(
        window_size=int(data_cfg['window_size']),
        stride=int(data_cfg['stride']),
        vocab_size=int(data_cfg['vocab_size']),
        action_dim=int(data_cfg['action_dim']),
        fps=float(data_cfg['fps']),
        num_dino_frames=int(data_cfg['num_dino_frames']),
        label_smoother_type=str(data_cfg['label_smoother_type']),
        label_smoother_sigma=float(data_cfg['label_smoother_sigma']),
        label_smoother_peak_value=float(data_cfg['label_smoother_peak_value']),
    )
    proprio_mode = str(data_cfg.get('proprio_mode', 'joint'))
    eef_cache_dir = data_cfg.get('eef_cache_dir', None)
    train_ds = PreloadedDTRDataset(
        train_trajs,
        ds_cfg,
        proprio_mode=proprio_mode,
        eef_cache_dir=eef_cache_dir,
    )
    val_ds = PreloadedDTRDataset(
        val_trajs,
        ds_cfg,
        kinematic_stats=train_ds.kinematic_stats,
        proprio_mode=proprio_mode,
        eef_cache_dir=eef_cache_dir,
    )
    print(
        f'Preloaded train={len(train_ds)} windows, val={len(val_ds)} windows '
        f'(proprio_mode={proprio_mode}, kin_dim={train_ds.kinematic_dim}) '
        f'in {time.time() - t_load:.1f}s'
    )

    def _make_loaders(include_highres: bool) -> Tuple[DataLoader, DataLoader]:
        train_ds.include_highres = include_highres
        val_ds.include_highres = include_highres
        tr = DataLoader(
            train_ds,
            batch_size=int(data_cfg['batch_size']),
            shuffle=True,
            num_workers=int(data_cfg['num_workers']),
            collate_fn=collate_dtr_batch,
            pin_memory=True,
            persistent_workers=int(data_cfg['num_workers']) > 0,
        )
        va = DataLoader(
            val_ds,
            batch_size=int(data_cfg['batch_size']),
            shuffle=False,
            num_workers=int(data_cfg['num_workers']),
            collate_fn=collate_dtr_batch,
            pin_memory=True,
            persistent_workers=int(data_cfg['num_workers']) > 0,
        )
        return tr, va

    model_kwargs = dict(cfg['model'])
    model_kwargs['proprio_mode'] = proprio_mode
    model_kwargs['kinematic_dim'] = train_ds.kinematic_dim
    model_cfg = DiagnoseRepairConfig(**model_kwargs)
    model = DiagnoseThenRepairNet(model_cfg).to(device)
    breakdown = model.parameter_breakdown()
    print('Parameter breakdown:', breakdown)

    train_cfg = cfg['training']
    criterion = DiagnoseRepairCriterion(
        position_weight=float(train_cfg['loss_position_weight']),
        confidence_weight=float(train_cfg['loss_confidence_weight']),
        eos_coef_stage1=float(train_cfg['loss_eos_coef_stage1']),
        eos_coef_stage2=float(train_cfg['loss_eos_coef_stage2']),
        matcher_cost_position=float(train_cfg['matcher_cost_position']),
        matcher_cost_confidence=float(train_cfg['matcher_cost_confidence']),
        laplace_weight=float(train_cfg['laplace_weight']),
        temp_rank_weight=float(train_cfg.get('temp_rank_weight', 0.50)),
        matched_temp_rank_weight=float(
            train_cfg.get('matched_temp_rank_weight', 0.50)
        ),
        temp_reliability_alpha=float(model_cfg.temp_reliability_alpha),
        reliability_weight=float(train_cfg['reliability_weight']),
        contrastive_weight=float(train_cfg['contrastive_weight']),
        vis_aux_weight=float(train_cfg['vis_aux_weight']),
        specialist_aux_weight=float(train_cfg['specialist_aux_weight']),
        proprio_standalone_weight=float(
            train_cfg.get('proprio_standalone_weight', 0.50)
        ),
        delta_reg_weight=float(train_cfg['delta_reg_weight']),
        contrastive_temperature=float(model_cfg.contrastive_temperature),
    )

    need_highres_s1 = model_cfg.stage1_backbone == 'fact'
    train_loader_s1, val_loader_s1 = _make_loaders(
        include_highres=need_highres_s1
    )
    ckpt_dir = Path(train_cfg['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    s1_ckpt_path = ckpt_dir / 'stage1_best.pt'

    if args.recalibrate_kin_only:
        ckpt_in = torch.load(
            args.recalibrate_kin_only, map_location=device, weights_only=False
        )
        model.load_state_dict(ckpt_in['model_state_dict'])
        kin_head_summary: Dict[str, float] = {}
        if model_cfg.stage1_backbone == 'fact':
            kin_head_summary = calibrate_fact_kin_head(
                model,
                train_loader_s1,
                val_loader_s1,
                device,
                epochs=int(args.kin_calib_epochs),
            )
        del train_loader_s1, val_loader_s1
        _, val_loader_s2 = _make_loaders(include_highres=True)
        print('\n' + '=' * 80)
        print('CALIBRATION: Selecting Conditional Routing Thresholds on Val Split')
        print('=' * 80)
        taus, calib_info = calibrate_routing_thresholds(
            model,
            val_loader_s2,
            device,
            window_size=int(data_cfg['window_size']),
            tolerances=list(train_cfg['metric_tolerances']),
            confidence_threshold=float(train_cfg['confidence_threshold']),
        )
        print('Selected routing thresholds (temp, vis, kin, sem):', taus)
        ckpt_out = dict(ckpt_in)
        ckpt_out['model_state_dict'] = model.state_dict()
        ckpt_out['routing_thresholds'] = list(taus)
        ckpt_out['vis_fallback_threshold'] = float(
            model.vis_fallback_threshold.item()
        )
        ckpt_out['kin_fallback_threshold'] = float(
            model.kin_fallback_threshold.item()
        )
        ckpt_out['calibration_summary'] = calib_info
        ckpt_out['kin_head_calibration'] = kin_head_summary
        ckpt_path = ckpt_dir / 'best_model.pt'
        torch.save(ckpt_out, ckpt_path)
        summary_path = ckpt_dir / 'train_summary.json'
        summary_data: Dict[str, Any] = {}
        if summary_path.exists():
            with summary_path.open('r', encoding='utf-8') as handle:
                summary_data = json.load(handle)
        summary_data.update(
            {
                'routing_thresholds': list(taus),
                'vis_fallback_threshold': float(
                    model.vis_fallback_threshold.item()
                ),
                'kin_fallback_threshold': float(
                    model.kin_fallback_threshold.item()
                ),
                'kin_head_calibration': kin_head_summary,
                'calibration': calib_info,
            }
        )
        with summary_path.open('w', encoding='utf-8') as handle:
            json.dump(summary_data, handle, indent=2)
        print(f'\nUpdated checkpoint saved to {ckpt_path}')
        print(f'Updated training summary saved to {summary_path}')
        return

    if args.resume_stage1:
        s1_ckpt = torch.load(
            args.resume_stage1, map_location=device, weights_only=False
        )
        if 'stage1_state_dict' in s1_ckpt:
            s1_state = s1_ckpt['stage1_state_dict']
        elif 'model_state_dict' in s1_ckpt:
            s1_state = {
                k[len('stage1.'):]: v
                for k, v in s1_ckpt['model_state_dict'].items()
                if k.startswith('stage1.')
            }
        else:
            raise KeyError(
                f'Unrecognized checkpoint format in {args.resume_stage1}'
            )
        model.stage1.load_state_dict(s1_state)
        s1_info = s1_ckpt['stage1_summary']
        resumed_epist_stats = s1_ckpt.get('epistemic_stats')
        print(f'Resumed Stage 1 from {args.resume_stage1}: {s1_info}')
    else:
        _, s1_info = train_stage1(
            model, criterion, train_loader_s1, val_loader_s1, cfg, device
        )
        resumed_epist_stats = None

    # Fit unsupervised epistemic OOD visual prototypes strictly on train/val.
    if args.resume_stage1 and bool(model.stage1.epistemic_calibrated.item()):
        epist_stats = resumed_epist_stats or {
            'ood_dist_mean': float(model.stage1.ood_dist_mean.item()),
            'ood_dist_std': float(model.stage1.ood_dist_std.item()),
            'cross_cos_mean': float(model.stage1.cross_cos_mean.item()),
            'cross_cos_std': float(model.stage1.cross_cos_std.item()),
        }
        print('Reusing calibrated epistemic OOD stats from Stage 1:', epist_stats)
    else:
        model.eval()
        tr_dino_means: List[torch.Tensor] = []
        with torch.no_grad():
            for b_idx, batch in enumerate(train_loader_s1):
                if model_cfg.stage1_backbone == 'fact':
                    tr_dino_means.append(batch['dino_dense'].mean(dim=1))
                else:
                    dino = batch['dino_features']
                    bsz = dino.shape[0]
                    tr_dino_means.append(
                        dino.view(
                            bsz, model_cfg.num_dino_frames, model_cfg.dino_dim
                        ).mean(dim=1)
                    )
                if b_idx >= 40:
                    break
        va_dino_means: List[torch.Tensor] = []
        va_cross_cos: List[torch.Tensor] = []
        with torch.no_grad():
            for batch in val_loader_s1:
                toks = batch['tokenized_actions'].to(device, non_blocking=True)
                dino = batch['dino_features'].to(device, non_blocking=True)
                if model_cfg.stage1_backbone == 'fact':
                    dino_dense = batch['dino_dense'].to(
                        device, non_blocking=True
                    )
                    prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
                    va_dino_means.append(dino_dense.mean(dim=1).cpu())
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16
                    ):
                        out_va = model(
                            toks,
                            dino,
                            dino_dense=dino_dense,
                            proprio_30hz=prop30,
                            mode='diagnose_only',
                        )
                else:
                    bsz = dino.shape[0]
                    va_dino_means.append(
                        dino.view(
                            bsz, model_cfg.num_dino_frames, model_cfg.dino_dim
                        )
                        .mean(dim=1)
                        .cpu()
                    )
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16
                    ):
                        out_va = model(toks, dino, mode='diagnose_only')
                va_cross_cos.append(out_va['cross_cos'].float().cpu())
        epist_stats = model.stage1.fit_epistemic_stats(
            torch.cat(tr_dino_means, dim=0),
            torch.cat(va_dino_means, dim=0),
            torch.cat(va_cross_cos, dim=0),
            seed=int(train_cfg['seed']),
        )
        print('Epistemic OOD reference stats (train/val only):', epist_stats)
    if not args.resume_stage1:
        if model_cfg.stage1_backbone == 'fact':
            calibrate_fact_kin_head(
                model,
                train_loader_s1,
                val_loader_s1,
                device,
                epochs=int(args.kin_calib_epochs),
            )
        torch.save(
            {
                'stage1_state_dict': model.stage1.state_dict(),
                'stage1_summary': {
                    'best_epoch': s1_info['best_epoch'],
                    'best_val_score': s1_info['best_val_score'],
                },
            },
            s1_ckpt_path,
        )
    del train_loader_s1, val_loader_s1
    train_loader_s2, val_loader_s2 = _make_loaders(include_highres=True)
    _, s2_info = train_stage2(
        model, criterion, train_loader_s2, val_loader_s2, cfg, device
    )

    print('\n' + '=' * 80)
    print('CALIBRATION: Selecting Conditional Routing Thresholds on Val Split')
    print('=' * 80)
    taus, calib_info = calibrate_routing_thresholds(
        model,
        val_loader_s2,
        device,
        window_size=int(data_cfg['window_size']),
        tolerances=list(train_cfg['metric_tolerances']),
        confidence_threshold=float(train_cfg['confidence_threshold']),
    )
    print('Selected routing thresholds (temp, vis, kin, sem):', taus)

    ckpt_dir = Path(train_cfg['checkpoint_dir'])
    ckpt_path = ckpt_dir / 'best_model.pt'
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'model_config': model_kwargs,
            'data_config': cfg['data'],
            'training_config': cfg['training'],
            'kinematic_stats': train_ds.kinematic_stats.to_dict(),
            'epistemic_stats': epist_stats,
            'routing_thresholds': list(taus),
            'vis_fallback_threshold': float(
                model.vis_fallback_threshold.item()
            ),
            'kin_fallback_threshold': float(
                model.kin_fallback_threshold.item()
            ),
            'parameter_breakdown': breakdown,
            'stage1_summary': {
                'best_epoch': s1_info['best_epoch'],
                'best_val_score': s1_info['best_val_score'],
            },
            'stage2_summary': {
                'best_epoch': s2_info['best_epoch'],
                'best_val_score': s2_info['best_val_score'],
            },
            'calibration_summary': calib_info,
        },
        ckpt_path,
    )
    summary_path = ckpt_dir / 'train_summary.json'
    with summary_path.open('w', encoding='utf-8') as handle:
        json.dump(
            {
                'parameter_breakdown': breakdown,
                'routing_thresholds': list(taus),
                'vis_fallback_threshold': float(
                    model.vis_fallback_threshold.item()
                ),
                'kin_fallback_threshold': float(
                    model.kin_fallback_threshold.item()
                ),
                'stage1_best_epoch': s1_info['best_epoch'],
                'stage1_best_val_score': s1_info['best_val_score'],
                'stage2_best_epoch': s2_info['best_epoch'],
                'stage2_best_val_score': s2_info['best_val_score'],
                'calibration': calib_info,
            },
            handle,
            indent=2,
        )
    print(f'\nSaved DTR checkpoint to: {ckpt_path}')
    if s1_ckpt_path.exists():
        s1_ckpt_path.unlink()


if __name__ == '__main__':
    main()
