#!/usr/bin/env python3
"""Train same-input RoboSegNet-EEF baseline for fair comparison with DTR v3.

Uses the exact BoundaryDETR architecture, SetCriterion loss, AdamW optimizer,
gradient clipping, and early-stopping protocol as original RoboSegNet, swapping
only the proprioceptive input stream from 14D joint angles to embodiment-agnostic
14D EEF pose + gripper tokens.
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader
import yaml

from data import load_multi_task_split
from models import BoundaryDETR, BoundaryDETRConfig
from models.detr_loss import SetCriterion
from training.detr_utils import compute_detr_metrics
from training.dtr_dataset import PreloadedDTRDataset, collate_dtr_batch
from training.training_dataset import TrainingDatasetConfig
from utils.reproducibility import set_all_seeds


def _cosine_lr(
    epoch: int, total_epochs: int, warmup_epochs: int, base_lr: float
) -> float:
    """Compute linear-warmup cosine-annealing learning rate."""
    if epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(
        max(1, total_epochs - warmup_epochs)
    )
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def _evaluate(
    model: BoundaryDETR,
    loader: DataLoader,
    device: torch.device,
    window_size: int,
    tolerances: List[float],
) -> Dict[str, float]:
    """Evaluate BoundaryDETR on a validation loader."""
    model.eval()
    all_pos: List[torch.Tensor] = []
    all_conf: List[torch.Tensor] = []
    all_targets: List[Dict[str, torch.Tensor]] = []
    for batch in loader:
        toks = batch['tokenized_actions'].to(device, non_blocking=True)
        dino = batch['dino_features'].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model(toks, None, dino)
        all_pos.append(out['pred_positions'].float().cpu())
        all_conf.append(out['pred_confidences'].float().cpu())
        all_targets.extend(batch['targets'])
    return compute_detr_metrics(
        {
            'pred_positions': torch.cat(all_pos, dim=0),
            'pred_confidences': torch.cat(all_conf, dim=0),
        },
        all_targets,
        window_size=window_size,
        confidence_threshold=0.5,
        tolerances=tolerances,
        confidence_thresholds_for_map=[0.3, 0.4, 0.5],
        compute_map=True,
    )


def main() -> None:
    """Train RoboSegNet-EEF baseline on the configured 72-task EEF split."""
    parser = argparse.ArgumentParser(
        description='Train fair same-input RoboSegNet-EEF baseline.'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/experiments/diagnose_repair_v3_eef.yaml',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./checkpoints/multi_task_detr_eef_expanded',
    )
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=15)
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)

    train_cfg = cfg['training']
    data_cfg = cfg['data']
    model_cfg_raw = cfg['model']
    set_all_seeds(int(train_cfg['seed']))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    t0 = time.time()
    train_trajs = load_multi_task_split(
        'train',
        task_ids=data_cfg['train_task_ids'],
        meta_dir=data_cfg['meta_dir'],
    )
    val_trajs = load_multi_task_split(
        'val',
        task_ids=data_cfg['eval_task_ids'],
        meta_dir=data_cfg['meta_dir'],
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
    train_ds = PreloadedDTRDataset(
        train_trajs,
        ds_cfg,
        proprio_mode='eef',
        eef_cache_dir=data_cfg['eef_cache_dir'],
    )
    val_ds = PreloadedDTRDataset(
        val_trajs,
        ds_cfg,
        kinematic_stats=train_ds.kinematic_stats,
        proprio_mode='eef',
        eef_cache_dir=data_cfg['eef_cache_dir'],
    )
    train_ds.include_highres = False
    val_ds.include_highres = False
    print(
        f'Preloaded RoboSegNet-EEF train={len(train_ds)}, val={len(val_ds)} '
        f'in {time.time() - t0:.1f}s'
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

    backbone_cfg = BoundaryDETRConfig(
        architecture='boundary_detr',
        vocab_size=int(model_cfg_raw['vocab_size']),
        token_embed_dim=int(model_cfg_raw['token_embed_dim']),
        num_dino_frames=int(model_cfg_raw['num_dino_frames']),
        dino_feature_dim=int(model_cfg_raw['num_dino_frames']) * 1024,
        visual_hidden_dim=int(model_cfg_raw['visual_hidden_dim']),
        visual_dropout=float(model_cfg_raw['visual_dropout']),
        cross_modal_dim=int(model_cfg_raw['cross_modal_dim']),
        attention_dropout=float(model_cfg_raw['attention_dropout']),
        num_attention_heads=int(model_cfg_raw['num_attention_heads']),
        d_model=int(model_cfg_raw['d_model']),
        num_encoder_layers=int(model_cfg_raw['num_encoder_layers']),
        num_decoder_layers=int(model_cfg_raw['num_decoder_layers']),
        num_boundary_queries=int(model_cfg_raw['num_boundary_queries']),
        detr_dropout=float(model_cfg_raw['detr_dropout']),
        detr_feedforward_dim=int(model_cfg_raw['detr_feedforward_dim']),
        prediction_window_size=int(model_cfg_raw['prediction_window_size']),
        use_proprio=True,
        use_dino=True,
        transformer_dropout=float(model_cfg_raw['transformer_dropout']),
        embedding_dropout=float(model_cfg_raw['embedding_dropout']),
    )
    model = BoundaryDETR(backbone_cfg, device=str(device)).to(device)
    criterion = SetCriterion(
        num_queries=int(backbone_cfg.num_boundary_queries),
        position_weight=float(train_cfg['loss_position_weight']),
        confidence_weight=float(train_cfg['loss_confidence_weight']),
        eos_coef=float(train_cfg['loss_eos_coef_stage1']),
        matcher_cost_position=float(train_cfg['matcher_cost_position']),
        matcher_cost_confidence=float(train_cfg['matcher_cost_confidence']),
    ).to(device)

    base_lr = float(train_cfg['stage1_lr'])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg['stage1_weight_decay']),
    )
    grad_accum = int(train_cfg['stage1_grad_accum'])
    grad_clip = float(train_cfg['gradient_clip_val'])
    tolerances = list(train_cfg['metric_tolerances'])
    window_size = int(data_cfg['window_size'])

    best_score = -1.0
    best_epoch = 0
    best_state: Dict[str, Any] = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(args.epochs):
        t_ep = time.time()
        lr = _cosine_lr(
            epoch, args.epochs, int(train_cfg['stage1_warmup_epochs']), base_lr
        )
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0
        for step, batch in enumerate(train_loader):
            toks = batch['tokenized_actions'].to(device, non_blocking=True)
            dino = batch['dino_features'].to(device, non_blocking=True)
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
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16
            ):
                out = model(toks, None, dino)
            out_fp32 = {
                k: (v.float() if torch.is_tensor(v) else v)
                for k, v in out.items()
            }
            losses = criterion(out_fp32, targets)
            loss = losses['loss_total'] / grad_accum
            loss.backward()
            running_loss += float(losses['loss_total'].item())
            steps += 1
            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        val_m = _evaluate(model, val_loader, device, window_size, tolerances)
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
                f'[Baseline-EEF ep {epoch + 1:3d}/{args.epochs}] lr={lr:.2e} '
                f'loss={running_loss / max(steps, 1):.4f} '
                f'val F1@1={val_m["f1@1.0"]:.3f} F1@2={val_m["f1@2.0"]:.3f} '
                f'F1@4={val_m["f1@4.0"]:.3f} Seg50={val_m["seg_f1@50"]:.3f} '
                f'({time.time() - t_ep:.1f}s)'
            )
        if no_improve >= args.patience:
            print(
                f'Early stopping at epoch {epoch + 1} '
                f'(best epoch {best_epoch}, score={best_score:.4f})'
            )
            break

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'model_state_dict': best_state,
            'config': {
                'model': {
                    k: v for k, v in backbone_cfg.__dict__.items()
                },
                'data': data_cfg,
            },
            'best_epoch': best_epoch,
            'best_val_score': best_score,
            'proprio_mode': 'eef',
        },
        out_dir / 'best_model.pt',
    )
    with (out_dir / 'train_summary.json').open('w', encoding='utf-8') as f:
        json.dump(
            {'best_epoch': best_epoch, 'best_val_score': best_score},
            f,
            indent=2,
        )
    print(f'Saved RoboSegNet-EEF baseline to {out_dir / "best_model.pt"}')


if __name__ == '__main__':
    main()
