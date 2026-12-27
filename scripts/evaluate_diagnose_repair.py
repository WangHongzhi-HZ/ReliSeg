#!/usr/bin/env python3
"""Evaluate Diagnose-then-Repair vs RoboSegNet on identical ID & OOD tasks.

Produces an apples-to-apples comparison using ``compute_detr_metrics`` over the
exact 18 ID test tasks and 3 OOD test tasks:
  - Baseline RoboSegNet (default conf=0.5 and val-calibrated conf threshold)
  - DTR Stage 1 Only (before specialist repair)
  - DTR Full (Conditional Routing) with per-specialist trigger rates & latency
  - DTR Always-On (100% Routing)
  - Per-specialist ablations (+temp, +vis, +kin, +sem)
  - Synthetic corruption stress test (visual occlusion + teleop hesitation) and
    4D reliability calibration diagnostics (AUROC & error correlation).
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader

from config import load_config
from data import load_multi_task_split
from models import create_model
from models.diagnose_fact import corrupt_proprio_30hz
from models.diagnose_repair import (
    DiagnoseRepairConfig,
    DiagnoseThenRepairNet,
    SPECIALIST_NAMES,
    corrupt_kinematic_tokens,
    corrupt_visual_features,
    corrupt_visual_pair,
)
from training.detr_utils import compute_detr_metrics
from training.dtr_dataset import (
    KinematicStats,
    PreloadedDTRDataset,
    collate_dtr_batch,
)
from training.training_dataset import TrainingDatasetConfig


REPORT_KEYS = (
    'f1@1.0',
    'f1@2.0',
    'f1@3.0',
    'f1@4.0',
    'f1@5.0',
    'f1@6.0',
    'precision@2.0',
    'recall@2.0',
    'map',
    'seg_f1@10',
    'seg_f1@25',
    'seg_f1@50',
    'edit_distance',
    'normalized_edit_distance',
    'framewise_accuracy',
)


def _load_baseline_model(
    checkpoint_path: str,
    config_path: str,
    device: torch.device,
) -> torch.nn.Module:
    """Load trained baseline RoboSegNet BoundaryDETR checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if config_path and Path(config_path).exists():
        cfg = load_config(config_path)
        model = create_model(cfg.model, device=device)
    elif 'config' in ckpt and 'model' in ckpt['config']:
        from models import BoundaryDETR, BoundaryDETRConfig

        model = BoundaryDETR(
            BoundaryDETRConfig(**ckpt['config']['model']), device=str(device)
        )
    else:
        raise ValueError(
            f'Cannot construct baseline model from {checkpoint_path}'
        )
    state = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    cleaned = {
        (k[7:] if k.startswith('module.') else k): v for k, v in state.items()
    }
    model.load_state_dict(cleaned)
    model.to(device)
    model.eval()
    return model


def _mean_across_tasks(
    per_task: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    """Average numeric metrics across tasks identically to summary_mean.json."""
    keys = [
        k
        for k, v in next(iter(per_task.values())).items()
        if isinstance(v, (int, float))
    ]
    return {
        k: float(statistics.mean(m[k] for m in per_task.values())) for k in keys
    }


def _build_task_loaders(
    split: str,
    task_ids: List[int],
    data_cfg: Dict[str, Any],
    kin_stats: KinematicStats,
    single_arm_mode: Optional[str] = None,
) -> Dict[int, DataLoader]:
    """Preload per-task DataLoaders for fast repeated evaluation."""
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
    loaders: Dict[int, DataLoader] = {}
    for tid in task_ids:
        trajs = load_multi_task_split(
            split, task_ids=[tid], meta_dir=data_cfg['meta_dir']
        )
        ds = PreloadedDTRDataset(
            trajs,
            ds_cfg,
            kinematic_stats=kin_stats,
            proprio_mode=proprio_mode,
            eef_cache_dir=eef_cache_dir,
            single_arm_mode=single_arm_mode,
        )
        loaders[tid] = DataLoader(
            ds,
            batch_size=int(data_cfg['batch_size']),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_dtr_batch,
        )
    return loaders


@torch.no_grad()
def _eval_baseline_on_loaders(
    model: torch.nn.Module,
    task_loaders: Dict[int, DataLoader],
    device: torch.device,
    window_size: int,
    tolerances: List[float],
    conf_thresh: float = 0.5,
    corrupt_mode: Optional[str] = None,
    seed: int = 1234,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], float]:
    """Evaluate baseline RoboSegNet over per-task loaders."""
    per_task: Dict[str, Dict[str, float]] = {}
    total_windows = 0
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    gen_seed = seed

    for tid, loader in task_loaders.items():
        all_pos: List[torch.Tensor] = []
        all_conf: List[torch.Tensor] = []
        all_targets: List[Dict[str, torch.Tensor]] = []
        torch.manual_seed(gen_seed + tid)
        for batch in loader:
            toks = batch['tokenized_actions'].to(device)
            dino = batch['dino_features'].to(device)
            if corrupt_mode == 'visual':
                dino, _ = corrupt_visual_features(dino, force_all=True)
            elif corrupt_mode == 'kinematic':
                toks, _ = corrupt_kinematic_tokens(toks, force_all=True)
            out = model(toks, None, dino)
            all_pos.append(out['pred_positions'].cpu())
            all_conf.append(out['pred_confidences'].cpu())
            all_targets.extend(batch['targets'])
            total_windows += len(toks)

        preds = {
            'pred_positions': torch.cat(all_pos, dim=0),
            'pred_confidences': torch.cat(all_conf, dim=0),
        }
        per_task[f'task_{tid}'] = compute_detr_metrics(
            preds,
            all_targets,
            window_size=window_size,
            confidence_threshold=conf_thresh,
            tolerances=tolerances,
            confidence_thresholds_for_map=[0.3, 0.4, 0.5],
            compute_map=True,
        )

    torch.cuda.synchronize()
    ms_per_win = 1000.0 * (time.perf_counter() - t_start) / max(1, total_windows)
    return _mean_across_tasks(per_task), per_task, ms_per_win


@torch.no_grad()
def _calibrate_baseline_threshold(
    model: torch.nn.Module,
    val_loaders: Dict[int, DataLoader],
    device: torch.device,
    window_size: int,
    tolerances: List[float],
) -> float:
    """Pick best confidence threshold for baseline RoboSegNet on val only."""
    all_pos: List[torch.Tensor] = []
    all_conf: List[torch.Tensor] = []
    all_targets: List[Dict[str, torch.Tensor]] = []
    for loader in val_loaders.values():
        for batch in loader:
            toks = batch['tokenized_actions'].to(device)
            dino = batch['dino_features'].to(device)
            out = model(toks, None, dino)
            all_pos.append(out['pred_positions'].cpu())
            all_conf.append(out['pred_confidences'].cpu())
            all_targets.extend(batch['targets'])
    preds = {
        'pred_positions': torch.cat(all_pos, dim=0),
        'pred_confidences': torch.cat(all_conf, dim=0),
    }
    best_t = 0.5
    best_score = -1.0
    for thresh in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
        m = compute_detr_metrics(
            preds,
            all_targets,
            window_size=window_size,
            confidence_threshold=thresh,
            tolerances=tolerances,
            confidence_thresholds_for_map=[thresh],
            compute_map=True,
        )
        score = 0.5 * (m['f1@2.0'] + m['seg_f1@50'])
        if score > best_score:
            best_score = score
            best_t = thresh
    return best_t


@torch.no_grad()
def _eval_dtr_on_loaders(
    model: DiagnoseThenRepairNet,
    task_loaders: Dict[int, DataLoader],
    device: torch.device,
    window_size: int,
    tolerances: List[float],
    mode: str = 'repair_eval',
    always_on: bool = False,
    active_specialists: Optional[Sequence[str]] = None,
    conf_thresh: float = 0.5,
    corrupt_mode: Optional[str] = None,
    seed: int = 1234,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, float]]:
    """Evaluate DTR-RoboSegNet variant and collect routing/latency stats."""
    per_task: Dict[str, Dict[str, float]] = {}
    total_windows = 0
    total_queries = 0
    total_cands = 0
    trig_counts = np.zeros(4, dtype=np.float64)
    any_trig_cands = 0.0
    severe_fb_windows = 0
    severe_kin_fb_windows = 0
    e_bimanual_vals: List[float] = []
    e_phase_kin_vals: List[float] = []
    e_phase_sem_vals: List[float] = []

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    for tid, loader in task_loaders.items():
        all_pos: List[torch.Tensor] = []
        all_conf: List[torch.Tensor] = []
        all_targets: List[Dict[str, torch.Tensor]] = []
        torch.manual_seed(seed + tid)
        for batch in loader:
            toks = batch['tokenized_actions'].to(device)
            dino = batch['dino_features'].to(device)
            dino_dense = batch['dino_dense'].to(device)
            prop30 = batch['proprio_30hz'].to(device)
            if corrupt_mode == 'visual':
                dino, dino_dense, _ = corrupt_visual_pair(
                    dino,
                    dino_dense,
                    num_frames=model.config.num_dino_frames,
                    force_all=True,
                )
            elif corrupt_mode == 'kinematic':
                if model.config.stage1_backbone == 'fact':
                    prop30, _ = corrupt_proprio_30hz(prop30, force_all=True)
                else:
                    toks, _ = corrupt_kinematic_tokens(toks, force_all=True)

            out = model(
                toks,
                dino,
                dino_dense=dino_dense,
                proprio_30hz=prop30,
                mode=mode,
                always_on=always_on,
                active_specialists=active_specialists,
            )
            all_pos.append(out['pred_positions'].cpu())
            all_conf.append(out['pred_confidences'].cpu())
            all_targets.extend(batch['targets'])
            total_windows += len(toks)
            total_queries += out['pred_positions'].numel()
            if 'trigger_masks' in out and 'candidate_mask' in out:
                trig = out['trigger_masks']
                cand = out['candidate_mask']
                total_cands += int(cand.sum().item())
                trig_counts += trig.float().sum(dim=(0, 1)).cpu().numpy()
                any_trig_cands += float((trig.any(dim=-1) & cand).sum().item())
            if 'severe_vis_fail' in out:
                severe_fb_windows += int(out['severe_vis_fail'].sum().item())
            if 'severe_kin_fail' in out:
                severe_kin_fb_windows += int(
                    out['severe_kin_fail'].sum().item()
                )
            if 'e_bimanual' in out:
                e_bimanual_vals.append(float(out['e_bimanual'].mean().item()))
            if 'e_phase_kin' in out:
                e_phase_kin_vals.append(float(out['e_phase_kin'].mean().item()))
            if 'e_phase_sem' in out:
                e_phase_sem_vals.append(float(out['e_phase_sem'].mean().item()))

        preds = {
            'pred_positions': torch.cat(all_pos, dim=0),
            'pred_confidences': torch.cat(all_conf, dim=0),
        }
        per_task[f'task_{tid}'] = compute_detr_metrics(
            preds,
            all_targets,
            window_size=window_size,
            confidence_threshold=conf_thresh,
            tolerances=tolerances,
            confidence_thresholds_for_map=[0.3, 0.4, 0.5],
            compute_map=True,
        )

    torch.cuda.synchronize()
    ms_per_win = 1000.0 * (time.perf_counter() - t_start) / max(1, total_windows)
    routing_stats: Dict[str, float] = {'ms_per_window': ms_per_win}
    if total_cands > 0:
        for idx, name in enumerate(SPECIALIST_NAMES):
            routing_stats[f'cand_trigger_{name}'] = float(
                trig_counts[idx] / total_cands
            )
            routing_stats[f'slot_trigger_{name}'] = float(
                trig_counts[idx] / max(1, total_queries)
            )
        routing_stats['mean_cand_trigger'] = float(
            trig_counts.mean() / total_cands
        )
        routing_stats['mean_slot_trigger'] = float(
            trig_counts.mean() / max(1, total_queries)
        )
        routing_stats['cand_skip_rate'] = float(
            1.0 - (any_trig_cands / total_cands)
        )
        routing_stats['severe_vis_fallback_rate'] = float(
            severe_fb_windows / max(1, total_windows)
        )
        routing_stats['severe_kin_fallback_rate'] = float(
            severe_kin_fb_windows / max(1, total_windows)
        )
    if e_bimanual_vals:
        routing_stats['mean_e_bimanual'] = float(np.mean(e_bimanual_vals))
    if e_phase_kin_vals:
        routing_stats['mean_e_phase_kin_sec'] = float(np.mean(e_phase_kin_vals))
    if e_phase_sem_vals:
        routing_stats['mean_e_phase_sem_sec'] = float(np.mean(e_phase_sem_vals))
    return _mean_across_tasks(per_task), per_task, routing_stats


@torch.no_grad()
def _reliability_diagnostics(
    model: DiagnoseThenRepairNet,
    task_loaders: Dict[int, DataLoader],
    device: torch.device,
) -> Dict[str, float]:
    """Measure calibration of R_vis, R_kin, and R_temp on test trajectories."""
    clean_r_vis: List[np.ndarray] = []
    clean_r_vis_aleat: List[np.ndarray] = []
    clean_r_vis_epist: List[np.ndarray] = []
    clean_ood_dist: List[np.ndarray] = []
    clean_cross_cos: List[np.ndarray] = []
    corrupt_r_vis: List[np.ndarray] = []
    clean_r_kin: List[np.ndarray] = []
    corrupt_r_kin: List[np.ndarray] = []
    temp_r_list: List[float] = []
    temp_err_list: List[float] = []
    temp_r_matched: List[float] = []
    temp_err_matched: List[float] = []

    torch.manual_seed(2026)
    is_fact = model.config.stage1_backbone == 'fact'
    for loader in task_loaders.values():
        for batch in loader:
            toks = batch['tokenized_actions'].to(device)
            dino = batch['dino_features'].to(device)
            dino_dense = batch['dino_dense'].to(device) if is_fact else None
            prop30 = batch['proprio_30hz'].to(device) if is_fact else None
            out_clean = model(
                toks,
                dino,
                dino_dense=dino_dense,
                proprio_30hz=prop30,
                mode='diagnose_only',
            )
            clean_r_vis.append(out_clean['r_vis'].mean(dim=1).cpu().numpy())
            if 'r_vis_aleat' in out_clean:
                clean_r_vis_aleat.append(
                    out_clean['r_vis_aleat'].mean(dim=1).cpu().numpy()
                )
            if 'r_vis_epist' in out_clean:
                clean_r_vis_epist.append(
                    out_clean['r_vis_epist'].mean(dim=1).cpu().numpy()
                )
            if 'vis_ood_dist' in out_clean:
                clean_ood_dist.append(out_clean['vis_ood_dist'].cpu().numpy())
            if 'cross_cos' in out_clean:
                clean_cross_cos.append(out_clean['cross_cos'].cpu().numpy())
            clean_r_kin.append(out_clean['r_kin'].mean(dim=1).cpu().numpy())

            # Matched temporal error vs R_temp
            pos = out_clean['pred_positions'].cpu()
            conf = out_clean['pred_confidences'].cpu()
            r_temp = out_clean['r_temp'].cpu()
            for b_idx, tgt in enumerate(batch['targets']):
                gt_pos = tgt['positions']
                if len(gt_pos) == 0:
                    continue
                valid = torch.nonzero(conf[b_idx] > 0.3, as_tuple=False).squeeze(
                    -1
                )
                for q_i in valid.tolist():
                    err = float(
                        torch.abs(pos[b_idx, q_i] - gt_pos).min().item()
                    )
                    temp_r_list.append(float(r_temp[b_idx, q_i].item()))
                    temp_err_list.append(err)
                for g_pos in gt_pos.tolist():
                    dists = torch.abs(pos[b_idx] - g_pos)
                    best_q = int(torch.argmin(dists).item())
                    temp_r_matched.append(float(r_temp[b_idx, best_q].item()))
                    temp_err_matched.append(float(dists[best_q].item()))

            if is_fact:
                assert dino_dense is not None and prop30 is not None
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
            else:
                dino_c, _ = corrupt_visual_features(dino, force_all=True)
                out_vc = model(toks, dino_c, mode='diagnose_only')
            corrupt_r_vis.append(out_vc['r_vis'].mean(dim=1).cpu().numpy())

            if is_fact:
                assert dino_dense is not None and prop30 is not None
                prop_kc, _ = corrupt_proprio_30hz(prop30, force_all=True)
                out_kc = model(
                    toks,
                    dino,
                    dino_dense=dino_dense,
                    proprio_30hz=prop_kc,
                    mode='diagnose_only',
                )
            else:
                toks_c, _ = corrupt_kinematic_tokens(toks, force_all=True)
                out_kc = model(toks_c, dino, mode='diagnose_only')
            corrupt_r_kin.append(out_kc['r_kin'].mean(dim=1).cpu().numpy())

    rv_c = np.concatenate(clean_r_vis)
    rv_b = np.concatenate(corrupt_r_vis)
    rk_c = np.concatenate(clean_r_kin)
    rk_b = np.concatenate(corrupt_r_kin)

    vis_auroc = float(
        roc_auc_score(
            np.concatenate([np.ones_like(rv_c), np.zeros_like(rv_b)]),
            np.concatenate([rv_c, rv_b]),
        )
    )
    kin_auroc = float(
        roc_auc_score(
            np.concatenate([np.ones_like(rk_c), np.zeros_like(rk_b)]),
            np.concatenate([rk_c, rk_b]),
        )
    )
    rho, _ = spearmanr(temp_r_list, temp_err_list)
    rho_matched, _ = spearmanr(temp_r_matched, temp_err_matched)
    diag = {
        'r_vis_clean_mean': float(rv_c.mean()),
        'r_vis_corrupt_mean': float(rv_b.mean()),
        'r_vis_detection_auroc': vis_auroc,
        'r_kin_clean_mean': float(rk_c.mean()),
        'r_kin_corrupt_mean': float(rk_b.mean()),
        'r_kin_detection_auroc': kin_auroc,
        'r_temp_error_spearman': float(rho) if np.isfinite(rho) else 0.0,
        'r_temp_matched_spearman': (
            float(rho_matched) if np.isfinite(rho_matched) else 0.0
        ),
    }
    if clean_r_vis_aleat:
        diag['r_vis_aleat_clean_mean'] = float(
            np.concatenate(clean_r_vis_aleat).mean()
        )
    if clean_r_vis_epist:
        diag['r_vis_epist_clean_mean'] = float(
            np.concatenate(clean_r_vis_epist).mean()
        )
    if clean_ood_dist:
        diag['vis_ood_dist_mean'] = float(
            np.concatenate(clean_ood_dist).mean()
        )
    if clean_cross_cos:
        diag['cross_cos_mean'] = float(np.concatenate(clean_cross_cos).mean())
    return diag


def _brief(metrics: Dict[str, float]) -> Dict[str, float]:
    """Select key summary metrics for clean reporting."""
    return {k: round(float(metrics[k]), 4) for k in REPORT_KEYS if k in metrics}


def main() -> None:
    """Run full comparison benchmark and save results JSON."""
    parser = argparse.ArgumentParser(
        description='Evaluate Diagnose-then-Repair vs RoboSegNet'
    )
    parser.add_argument(
        '--dtr-checkpoint',
        type=str,
        default='checkpoints/diagnose_repair/best_model.pt',
    )
    parser.add_argument(
        '--baseline-checkpoint',
        type=str,
        default='checkpoints/multi_task_detr/best_model.pt',
    )
    parser.add_argument(
        '--baseline-config',
        type=str,
        default='configs/experiments/evaluation.yaml',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='evaluation_results/diagnose_repair',
    )
    parser.add_argument(
        '--single-arm-eval',
        action='store_true',
        help='Also run simulated single-arm embodiment evaluation on OOD split.',
    )
    parser.add_argument(
        '--skip-baseline',
        action='store_true',
        help='Skip loading/evaluating the separate RoboSegNet baseline.',
    )
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(
        args.dtr_checkpoint, map_location=device, weights_only=False
    )
    data_cfg = ckpt['data_config']
    train_cfg = ckpt['training_config']
    kin_stats = KinematicStats.from_dict(ckpt['kinematic_stats'])
    tolerances = list(train_cfg['metric_tolerances'])
    window_size = int(data_cfg['window_size'])

    dtr_model = DiagnoseThenRepairNet(
        DiagnoseRepairConfig(**ckpt['model_config'])
    ).to(device)
    dtr_model.load_state_dict(ckpt['model_state_dict'])
    dtr_model.eval()

    base_model = (
        None
        if args.skip_baseline or not args.baseline_checkpoint
        else _load_baseline_model(
            args.baseline_checkpoint, args.baseline_config, device
        )
    )

    id_tasks = list(data_cfg['eval_task_ids'])
    ood_tasks = list(data_cfg['ood_task_ids'])
    print('Preloading val, ID test, and OOD test loaders...')
    val_loaders = _build_task_loaders('val', id_tasks, data_cfg, kin_stats)
    id_loaders = _build_task_loaders('test', id_tasks, data_cfg, kin_stats)
    ood_loaders = _build_task_loaders('test', ood_tasks, data_cfg, kin_stats)
    eval_splits: List[Tuple[str, Dict[int, DataLoader]]] = [
        ('id_test', id_loaders),
        ('ood_test', ood_loaders),
    ]
    if args.single_arm_eval and data_cfg.get('proprio_mode') == 'eef':
        print('Preloading simulated single-arm OOD test loaders...')
        ood_1arm = _build_task_loaders(
            'test', ood_tasks, data_cfg, kin_stats, single_arm_mode='dominant'
        )
        eval_splits.append(('ood_single_arm', ood_1arm))

    # Fair val-only threshold calibration for baseline RoboSegNet
    if base_model is not None:
        base_val_thresh = _calibrate_baseline_threshold(
            base_model, val_loaders, device, window_size, tolerances
        )
        print(
            f'Baseline val-calibrated confidence threshold: {base_val_thresh:.2f}'
        )
    else:
        base_val_thresh = None

    report: Dict[str, Any] = {
        'parameter_breakdown': ckpt['parameter_breakdown'],
        'routing_thresholds': ckpt['routing_thresholds'],
        'baseline_val_calibrated_threshold': base_val_thresh,
        'splits': {},
        'ablations': {},
        'stress_tests': {},
        'reliability_diagnostics': {},
    }

    for split_name, loaders in eval_splits:
        print(f'\n=== Evaluating {split_name} ===')
        s1_m, _, s1_r = _eval_dtr_on_loaders(
            dtr_model, loaders, device, window_size, tolerances, mode='diagnose_only'
        )
        cond_m, cond_pt, cond_r = _eval_dtr_on_loaders(
            dtr_model,
            loaders,
            device,
            window_size,
            tolerances,
            mode='repair_eval',
            always_on=False,
        )
        all_m, _, all_r = _eval_dtr_on_loaders(
            dtr_model,
            loaders,
            device,
            window_size,
            tolerances,
            mode='repair_eval',
            always_on=True,
        )

        split_entry: Dict[str, Any] = {
            'dtr_stage1_only': {'mean': s1_m, 'routing': s1_r},
            'dtr_conditional_routing': {
                'mean': cond_m,
                'routing': cond_r,
                'per_task': cond_pt,
            },
            'dtr_always_on': {'mean': all_m, 'routing': all_r},
        }
        rows_to_print: List[Tuple[str, Dict[str, float]]] = []
        if base_model is not None and base_val_thresh is not None:
            b_def, _, b_ms = _eval_baseline_on_loaders(
                base_model,
                loaders,
                device,
                window_size,
                tolerances,
                conf_thresh=0.5,
            )
            b_cal, _, _ = _eval_baseline_on_loaders(
                base_model,
                loaders,
                device,
                window_size,
                tolerances,
                conf_thresh=base_val_thresh,
            )
            split_entry['robosegnet_default'] = {
                'mean': b_def,
                'ms_per_window': b_ms,
            }
            split_entry['robosegnet_val_calibrated'] = {'mean': b_cal}
            rows_to_print.extend(
                [
                    ('RoboSegNet (conf=0.5)', b_def),
                    (f'RoboSegNet (cal={base_val_thresh:.2f})', b_cal),
                ]
            )
        report['splits'][split_name] = split_entry
        rows_to_print.extend(
            [
                ('DTR Stage-1 Only', s1_m),
                ('DTR Conditional Routing', cond_m),
                ('DTR Always-On (100%)', all_m),
            ]
        )

        for label, m in rows_to_print:
            print(
                f'  {label:26s} | F1@1={m["f1@1.0"]:.4f} '
                f'F1@2={m["f1@2.0"]:.4f} F1@4={m["f1@4.0"]:.4f} '
                f'F1@6={m["f1@6.0"]:.4f} mAP={m["map"]:.4f} '
                f'Seg50={m["seg_f1@50"]:.4f} Edit={m["edit_distance"]:.3f}'
            )
        print('  Conditional routing stats:', {k: round(v, 4) for k, v in cond_r.items()})

        # Per-specialist single-module ablations (conditional routing)
        spec_abl: Dict[str, Any] = {}
        for spec in SPECIALIST_NAMES:
            sm, _, sr = _eval_dtr_on_loaders(
                dtr_model,
                loaders,
                device,
                window_size,
                tolerances,
                mode='repair_eval',
                always_on=False,
                active_specialists=[spec],
            )
            spec_abl[f'only_{spec}'] = {'mean': _brief(sm), 'routing': sr}
        report['ablations'][split_name] = spec_abl

        # Corruption stress tests (Visual Occlusion & Teleop Pause/Jitter)
        stress: Dict[str, Any] = {}
        for c_mode in ('visual', 'kinematic'):
            cs1, _, _ = _eval_dtr_on_loaders(
                dtr_model,
                loaders,
                device,
                window_size,
                tolerances,
                mode='diagnose_only',
                corrupt_mode=c_mode,
            )
            cdtr, _, cr = _eval_dtr_on_loaders(
                dtr_model,
                loaders,
                device,
                window_size,
                tolerances,
                mode='repair_eval',
                always_on=False,
                corrupt_mode=c_mode,
            )
            stress_entry: Dict[str, Any] = {
                'dtr_stage1': _brief(cs1),
                'dtr_conditional': _brief(cdtr),
                'routing': cr,
            }
            if base_model is not None:
                cb, _, _ = _eval_baseline_on_loaders(
                    base_model,
                    loaders,
                    device,
                    window_size,
                    tolerances,
                    conf_thresh=0.5,
                    corrupt_mode=c_mode,
                )
                stress_entry['robosegnet'] = _brief(cb)
                base_str = (
                    f'Base F1@2={cb["f1@2.0"]:.4f} '
                    f'Seg50={cb["seg_f1@50"]:.4f} | '
                )
            else:
                base_str = ''
            stress[c_mode] = stress_entry
            print(
                f'  [Stress:{c_mode:9s}] {base_str}'
                f'DTR-S1 F1@2={cs1["f1@2.0"]:.4f} | '
                f'DTR-Full F1@2={cdtr["f1@2.0"]:.4f} '
                f'Seg50={cdtr["seg_f1@50"]:.4f} '
                f'(trig={cr.get("mean_cand_trigger", 0.0):.3f})'
            )
        report['stress_tests'][split_name] = stress

        # 4D Reliability calibration diagnostics
        diag = _reliability_diagnostics(dtr_model, loaders, device)
        report['reliability_diagnostics'][split_name] = diag
        print('  Reliability diagnostics:', {k: round(v, 4) for k, v in diag.items()})

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / 'comparison_report.json'
    with out_file.open('w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(f'\nSaved full comparison report to: {out_file}')


if __name__ == '__main__':
    main()
