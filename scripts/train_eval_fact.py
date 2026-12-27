#!/usr/bin/env python3
"""Train and evaluate the CVPR 2024 FACT baseline under RoboSegNet protocol.

Trains FACTBoundarySegmenter on the exact same 72-task EEF train/val split as
RoboSegNet-EEF and DTR v4-Disentangled, calibrates confidence threshold strictly
on ID validation data, and evaluates per-task averaged metrics on:
  - 72 ID test tasks (default 0.5 and val-calibrated threshold)
  - 18 unseen OOD test tasks
  - 18 unseen OOD tasks under simulated dominant single-arm embodiment
  - Visual corruption stress test on ID and OOD splits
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
from typing import Any, Dict, List, Optional, Tuple

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data import load_multi_task_split
from models.diagnose_repair import corrupt_visual_pair
from models.fact_baseline import (
    FACTBoundarySegmenter,
    FACTConfig,
    FACTCriterion,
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


def _set_all_seeds(seed: int) -> None:
    """Set random seeds for reproducible training and evaluation."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def _cosine_lr(
    epoch: int, total_epochs: int, warmup_epochs: int, base_lr: float
) -> float:
    """Compute cosine-annealed learning rate with linear warmup."""
    if epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(
        max(1, total_epochs - warmup_epochs)
    )
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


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


def _make_ds_cfg(data_cfg: Dict[str, Any]) -> TrainingDatasetConfig:
    """Build TrainingDatasetConfig from YAML data section."""
    return TrainingDatasetConfig(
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


def _build_task_loaders(
    split: str,
    task_ids: List[int],
    data_cfg: Dict[str, Any],
    kin_stats: KinematicStats,
    single_arm_mode: Optional[str] = None,
) -> Dict[int, DataLoader]:
    """Preload per-task DataLoaders for per-task averaged evaluation."""
    ds_cfg = _make_ds_cfg(data_cfg)
    proprio_mode = str(data_cfg.get('proprio_mode', 'eef'))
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
        ds.include_highres = True
        loaders[tid] = DataLoader(
            ds,
            batch_size=int(data_cfg['batch_size']),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_dtr_batch,
            pin_memory=True,
        )
    return loaders


@torch.no_grad()
def _eval_flat_loader(
    model: FACTBoundarySegmenter,
    loader: DataLoader,
    device: torch.device,
    window_size: int,
    tolerances: List[float],
    conf_thresh: float = 0.5,
) -> Dict[str, float]:
    """Evaluate FACT on a single combined validation DataLoader."""
    model.eval()
    all_pos: List[torch.Tensor] = []
    all_conf: List[torch.Tensor] = []
    all_targets: List[Dict[str, torch.Tensor]] = []
    for batch in loader:
        dino_dense = batch['dino_dense'].to(device, non_blocking=True)
        prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            raw = model(dino_dense, prop30)
        decoded = model.decode_boundaries(raw)
        all_pos.append(decoded['pred_positions'].cpu())
        all_conf.append(decoded['pred_confidences'].cpu())
        all_targets.extend(batch['targets'])
    return compute_detr_metrics(
        {
            'pred_positions': torch.cat(all_pos, dim=0),
            'pred_confidences': torch.cat(all_conf, dim=0),
        },
        all_targets,
        window_size=window_size,
        confidence_threshold=conf_thresh,
        tolerances=tolerances,
        confidence_thresholds_for_map=[0.3, 0.4, 0.5],
        compute_map=True,
    )


@torch.no_grad()
def _calibrate_conf_threshold(
    model: FACTBoundarySegmenter,
    val_loader: DataLoader,
    device: torch.device,
    window_size: int,
    tolerances: List[float],
) -> float:
    """Select optimal boundary confidence threshold strictly on ID val split."""
    model.eval()
    all_pos: List[torch.Tensor] = []
    all_conf: List[torch.Tensor] = []
    all_targets: List[Dict[str, torch.Tensor]] = []
    for batch in val_loader:
        dino_dense = batch['dino_dense'].to(device, non_blocking=True)
        prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            raw = model(dino_dense, prop30)
        decoded = model.decode_boundaries(raw)
        all_pos.append(decoded['pred_positions'].cpu())
        all_conf.append(decoded['pred_confidences'].cpu())
        all_targets.extend(batch['targets'])
    preds = {
        'pred_positions': torch.cat(all_pos, dim=0),
        'pred_confidences': torch.cat(all_conf, dim=0),
    }
    best_t = 0.5
    best_score = -1.0
    for thresh in (0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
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
def _eval_task_loaders(
    model: FACTBoundarySegmenter,
    task_loaders: Dict[int, DataLoader],
    device: torch.device,
    window_size: int,
    tolerances: List[float],
    conf_thresh: float = 0.5,
    corrupt_mode: Optional[str] = None,
    num_dino_frames: int = 8,
    seed: int = 1234,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], float]:
    """Evaluate FACT across per-task DataLoaders and return task-mean stats."""
    model.eval()
    per_task: Dict[str, Dict[str, float]] = {}
    total_windows = 0
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    for tid, loader in task_loaders.items():
        all_pos: List[torch.Tensor] = []
        all_conf: List[torch.Tensor] = []
        all_targets: List[Dict[str, torch.Tensor]] = []
        torch.manual_seed(seed + tid)
        for batch in loader:
            dino = batch['dino_features'].to(device, non_blocking=True)
            dino_dense = batch['dino_dense'].to(device, non_blocking=True)
            prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
            if corrupt_mode == 'visual':
                _, dino_dense, _ = corrupt_visual_pair(
                    dino,
                    dino_dense,
                    num_frames=num_dino_frames,
                    force_all=True,
                )
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                raw = model(dino_dense, prop30)
            decoded = model.decode_boundaries(raw)
            all_pos.append(decoded['pred_positions'].cpu())
            all_conf.append(decoded['pred_confidences'].cpu())
            all_targets.extend(batch['targets'])
            total_windows += len(dino_dense)

        per_task[f'task_{tid}'] = compute_detr_metrics(
            {
                'pred_positions': torch.cat(all_pos, dim=0),
                'pred_confidences': torch.cat(all_conf, dim=0),
            },
            all_targets,
            window_size=window_size,
            confidence_threshold=conf_thresh,
            tolerances=tolerances,
            confidence_thresholds_for_map=[0.3, 0.4, 0.5],
            compute_map=True,
        )

    if device.type == 'cuda':
        torch.cuda.synchronize()
    ms_per_win = 1000.0 * (time.perf_counter() - t_start) / max(
        1, total_windows
    )
    return _mean_across_tasks(per_task), per_task, ms_per_win


def _trim(metrics: Dict[str, float]) -> Dict[str, float]:
    """Keep standard RoboSegNet paper metrics."""
    return {k: float(metrics[k]) for k in REPORT_KEYS if k in metrics}


def _format_row(label: str, metrics: Dict[str, float]) -> str:
    """Format concise metric summary row."""
    return (
        f'  {label:<28s} | '
        f'F1@1={metrics["f1@1.0"]:.4f} '
        f'F1@2={metrics["f1@2.0"]:.4f} '
        f'F1@4={metrics["f1@4.0"]:.4f} '
        f'F1@6={metrics["f1@6.0"]:.4f} '
        f'mAP={metrics["map"]:.4f} '
        f'Seg50={metrics["seg_f1@50"]:.4f} '
        f'Edit={metrics["normalized_edit_distance"]:.3f}'
    )


def train_fact(
    cfg: Dict[str, Any],
    output_dir: Path,
    epochs: int,
    patience: int,
    lr: float,
    device: torch.device,
) -> Path:
    """Train FACTBoundarySegmenter on the 72-task EEF split."""
    _set_all_seeds(int(cfg['training']['seed']))
    data_cfg = cfg['data']
    train_cfg = cfg['training']
    window_size = int(data_cfg['window_size'])
    tolerances = list(train_cfg['metric_tolerances'])

    t0 = time.time()
    train_trajs = load_multi_task_split(
        'train', task_ids=data_cfg['train_task_ids'], meta_dir=data_cfg['meta_dir']
    )
    val_trajs = load_multi_task_split(
        'val', task_ids=data_cfg['eval_task_ids'], meta_dir=data_cfg['meta_dir']
    )
    ds_cfg = _make_ds_cfg(data_cfg)
    proprio_mode = str(data_cfg.get('proprio_mode', 'eef'))
    eef_cache_dir = data_cfg.get('eef_cache_dir', None)

    train_ds = PreloadedDTRDataset(
        train_trajs,
        ds_cfg,
        proprio_mode=proprio_mode,
        eef_cache_dir=eef_cache_dir,
    )
    train_ds.include_highres = True
    val_ds = PreloadedDTRDataset(
        val_trajs,
        ds_cfg,
        kinematic_stats=train_ds.kinematic_stats,
        proprio_mode=proprio_mode,
        eef_cache_dir=eef_cache_dir,
    )
    val_ds.include_highres = True
    print(
        f'Preloaded FACT train={len(train_ds)}, val={len(val_ds)} windows '
        f'(kin_dim={train_ds.kinematic_dim}) in {time.time() - t0:.1f}s'
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(data_cfg['batch_size']),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_dtr_batch,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(data_cfg['batch_size']),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_dtr_batch,
        pin_memory=True,
    )

    fact_cfg = FACTConfig(
        dino_dim=int(cfg['model'].get('dino_dim', 1024)),
        kinematic_dim=int(train_ds.kinematic_dim),
        window_size=window_size,
        d_model=256,
        num_heads=8,
        num_layers=4,
        num_action_queries=10,
        num_output_queries=int(cfg['model'].get('num_queries', 12)),
        dropout=0.1,
        single_arm_drop_prob=float(
            cfg['model'].get('single_arm_drop_prob', 0.15)
        ),
    )
    model = FACTBoundarySegmenter(fact_cfg).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f'FACT parameters: {num_params / 1e6:.2f}M')

    criterion = FACTCriterion(
        num_action_queries=fact_cfg.num_action_queries,
        window_size=window_size,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=1e-4
    )
    warmup_epochs = 4
    grad_clip = float(train_cfg.get('gradient_clip_val', 1.0))

    best_score = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(epochs):
        t_ep = time.time()
        cur_lr = _cosine_lr(epoch, epochs, warmup_epochs, lr)
        for pg in optimizer.param_groups:
            pg['lr'] = cur_lr

        model.train()
        running_loss = 0.0
        steps = 0
        for batch in train_loader:
            dino_dense = batch['dino_dense'].to(device, non_blocking=True)
            prop30 = batch['proprio_30hz'].to(device, non_blocking=True)
            targets = [
                {
                    k: (
                        v.to(device, non_blocking=True)
                        if torch.is_tensor(v)
                        else v
                    )
                    for k, v in t.items()
                }
                for t in batch['targets']
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                outputs = model(dino_dense, prop30)
            losses = criterion(outputs, targets)
            losses['total_loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            running_loss += float(losses['total_loss'].item())
            steps += 1

        val_m = _eval_flat_loader(
            model, val_loader, device, window_size, tolerances, conf_thresh=0.5
        )
        score = 0.5 * (val_m['f1@2.0'] + val_m['seg_f1@50'])
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if (epoch + 1) % 2 == 0 or no_improve == 0:
            print(
                f'[FACT ep {epoch + 1:3d}/{epochs}] lr={cur_lr:.2e} '
                f'loss={running_loss / max(steps, 1):.4f} '
                f'val F1@1={val_m["f1@1.0"]:.3f} F1@2={val_m["f1@2.0"]:.3f} '
                f'F1@4={val_m["f1@4.0"]:.3f} Seg50={val_m["seg_f1@50"]:.3f} '
                f'({time.time() - t_ep:.1f}s)'
            )
        if no_improve >= patience:
            print(
                f'Early stopping FACT at epoch {epoch + 1} '
                f'(best ep={best_epoch}, score={best_score:.4f})'
            )
            break

    model.load_state_dict(best_state)
    cal_thresh = _calibrate_conf_threshold(
        model, val_loader, device, window_size, tolerances
    )
    print(f'FACT val-calibrated confidence threshold: {cal_thresh:.2f}')

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / 'best_model.pt'
    torch.save(
        {
            'model_state_dict': {
                k: v.cpu() for k, v in model.state_dict().items()
            },
            'fact_config': fact_cfg.__dict__,
            'data_config': data_cfg,
            'training_config': train_cfg,
            'kinematic_stats': {
                'mean': train_ds.kinematic_stats.mean,
                'std': train_ds.kinematic_stats.std,
            },
            'val_conf_threshold': float(cal_thresh),
            'num_parameters': int(num_params),
            'best_epoch': int(best_epoch),
            'best_val_score': float(best_score),
        },
        ckpt_path,
    )
    print(f'Saved FACT checkpoint to: {ckpt_path}')
    return ckpt_path


def evaluate_fact(
    ckpt_path: Path, eval_out_dir: Path, device: torch.device
) -> None:
    """Evaluate trained FACT checkpoint on ID, OOD, single-arm, and stress."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    fact_cfg = FACTConfig(**ckpt['fact_config'])
    data_cfg = ckpt['data_config']
    train_cfg = ckpt['training_config']
    kin_stats = KinematicStats(
        mean=ckpt['kinematic_stats']['mean'],
        std=ckpt['kinematic_stats']['std'],
    )
    cal_thresh = float(ckpt['val_conf_threshold'])
    window_size = int(data_cfg['window_size'])
    tolerances = list(train_cfg['metric_tolerances'])
    num_dino_frames = int(data_cfg['num_dino_frames'])

    model = FACTBoundarySegmenter(fact_cfg).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    print('\nPreloading FACT ID test, OOD test, and OOD single-arm loaders...')
    id_loaders = _build_task_loaders(
        'test', list(data_cfg['eval_task_ids']), data_cfg, kin_stats
    )
    ood_loaders = _build_task_loaders(
        'test', list(data_cfg['ood_task_ids']), data_cfg, kin_stats
    )
    ood_single_loaders = _build_task_loaders(
        'test',
        list(data_cfg['ood_task_ids']),
        data_cfg,
        kin_stats,
        single_arm_mode='dominant',
    )

    report: Dict[str, Any] = {
        'checkpoint': str(ckpt_path),
        'num_parameters': int(ckpt['num_parameters']),
        'val_conf_threshold': cal_thresh,
        'best_epoch': int(ckpt['best_epoch']),
        'best_val_score': float(ckpt['best_val_score']),
        'splits': {},
    }

    split_specs = [
        ('id_test', id_loaders),
        ('ood_test', ood_loaders),
        ('ood_single_arm', ood_single_loaders),
    ]
    for split_name, loaders in split_specs:
        print(f'\n=== Evaluating FACT on {split_name} ===')
        m_def, pt_def, ms_def = _eval_task_loaders(
            model,
            loaders,
            device,
            window_size,
            tolerances,
            conf_thresh=0.5,
            num_dino_frames=num_dino_frames,
        )
        m_cal, pt_cal, ms_cal = _eval_task_loaders(
            model,
            loaders,
            device,
            window_size,
            tolerances,
            conf_thresh=cal_thresh,
            num_dino_frames=num_dino_frames,
        )
        m_vis_stress, _, _ = _eval_task_loaders(
            model,
            loaders,
            device,
            window_size,
            tolerances,
            conf_thresh=cal_thresh,
            corrupt_mode='visual',
            num_dino_frames=num_dino_frames,
        )
        print(_format_row('FACT (default=0.50)', m_def))
        print(_format_row(f'FACT (cal={cal_thresh:.2f})', m_cal))
        print(
            f'  [Stress:visual] FACT F1@1={m_vis_stress["f1@1.0"]:.4f} '
            f'F1@2={m_vis_stress["f1@2.0"]:.4f} '
            f'Seg50={m_vis_stress["seg_f1@50"]:.4f} '
            f'| latency={ms_cal:.4f} ms/win'
        )
        report['splits'][split_name] = {
            'default_0.5': _trim(m_def),
            'calibrated': _trim(m_cal),
            'stress_visual': _trim(m_vis_stress),
            'ms_per_window': float(ms_cal),
            'per_task_calibrated': {
                k: _trim(v) for k, v in pt_cal.items()
            },
            'per_task_default': {k: _trim(v) for k, v in pt_def.items()},
            'ms_per_window_default': float(ms_def),
        }

    eval_out_dir.mkdir(parents=True, exist_ok=True)
    out_json = eval_out_dir / 'comparison_report.json'
    with open(out_json, 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(f'\nSaved FACT evaluation report to: {out_json}')


def main() -> None:
    """CLI entry point for FACT training and evaluation."""
    parser = argparse.ArgumentParser(
        description='Train and evaluate CVPR 2024 FACT baseline.'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/experiments/diagnose_repair_v3_eef.yaml',
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='checkpoints/fact_baseline_eef',
    )
    parser.add_argument(
        '--eval-dir',
        type=str,
        default='evaluation_results/fact_baseline',
    )
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    ckpt_dir = Path(args.checkpoint_dir)
    eval_dir = Path(args.eval_dir)

    if args.eval_only:
        ckpt_path = ckpt_dir / 'best_model.pt'
    else:
        with open(args.config, 'r', encoding='utf-8') as handle:
            cfg = yaml.safe_load(handle)
        ckpt_path = train_fact(
            cfg=cfg,
            output_dir=ckpt_dir,
            epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            device=device,
        )
    evaluate_fact(ckpt_path=ckpt_path, eval_out_dir=eval_dir, device=device)


if __name__ == '__main__':
    main()
