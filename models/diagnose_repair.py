"""Diagnose-then-Repair (DTR) multi-dimensional reliability architecture.

Implements a two-stage robot trajectory boundary segmentation framework:
  - Stage 1 (DiagnoseBoundaryDETR): Coarse global auto-labeler with
    heteroscedastic temporal uncertainty and four self-supervised reliability
    dimensions (R_temp, R_vis, R_kin, R_sem).
  - Stage 2 (DiagnoseThenRepairNet): Four lightweight specialist refiners with
    asymmetric high-resolution inputs triggered conditionally when the
    corresponding reliability score falls below its calibrated threshold.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.boundary_detr import BoundaryDETR, BoundaryDETRConfig
from models.detr_loss import HungarianMatcher
from models.temporal_disentangle import (
    MultiScaleHaarDWT1d,
    SharedBimanualTCNEncoder,
)
from training.dtr_dataset import KINEMATIC_FEATURE_DIM


SPECIALIST_NAMES = ('temp', 'vis', 'kin', 'sem')


@dataclass
class DiagnoseRepairConfig:
    """Configuration for Diagnose-then-Repair boundary segmentation."""

    vocab_size: int = 2048
    token_embed_dim: int = 600
    num_dino_frames: int = 9
    prediction_window_size: int = 18
    visual_hidden_dim: int = 256
    visual_dropout: float = 0.139
    cross_modal_dim: int = 512
    attention_dropout: float = 0.090
    num_attention_heads: int = 8
    d_model: int = 512
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    num_boundary_queries: int = 9
    detr_dropout: float = 0.298
    detr_feedforward_dim: int = 2048
    transformer_dropout: float = 0.190711
    embedding_dropout: float = 0.18593

    temp_reliability_alpha: float = 5.0
    contrastive_dim: int = 128
    contrastive_temperature: float = 0.15
    vis_corrupt_prob: float = 0.25
    kin_corrupt_prob: float = 0.25

    proprio_mode: str = 'joint'
    kinematic_dim: int = KINEMATIC_FEATURE_DIM
    dino_dim: int = 1024
    num_vis_prototypes: int = 64
    epistemic_decay: float = 0.75
    single_arm_drop_prob: float = 0.15
    specialist_dim: int = 128
    specialist_dropout: float = 0.15
    zoom_patch_len: int = 121
    zoom_half_width_sec: float = 2.0
    window_duration_sec: float = 9.0
    max_pos_delta: float = 0.25

    candidate_conf_threshold: float = 0.05
    vis_fallback_threshold: float = 0.25
    kin_fallback_threshold: float = 0.0
    proposal_recovery_conf: float = 0.65
    proposal_recovery_min_dist: float = 0.111
    tau_temp: float = 0.72
    tau_vis: float = 0.72
    tau_kin: float = 0.72
    tau_sem: float = 0.72
    stage2_pos_jitter_std: float = 0.03
    stage2_logit_jitter_std: float = 0.50
    temporal_disentangle: bool = False
    max_phase_shift_sec: float = 1.5
    time_warp_prob: float = 0.35
    counterfactual_stitch_weight: float = 0.35
    stage1_backbone: str = 'detr'
    fact_num_layers: int = 4
    fact_num_action_queries: int = 10
    fact_window_size: int = 30
    fact_dropout: float = 0.1
    fact_shared_bimanual: bool = False
    fact_raw_kin_stats: bool = False

    def to_backbone_config(self) -> BoundaryDETRConfig:
        """Create matching BoundaryDETRConfig for the Stage-1 backbone."""
        return BoundaryDETRConfig(
            architecture='boundary_detr',
            vocab_size=self.vocab_size,
            token_embed_dim=self.token_embed_dim,
            num_dino_frames=self.num_dino_frames,
            dino_feature_dim=self.num_dino_frames * self.dino_dim,
            visual_hidden_dim=self.visual_hidden_dim,
            visual_dropout=self.visual_dropout,
            cross_modal_dim=self.cross_modal_dim,
            attention_dropout=self.attention_dropout,
            num_attention_heads=self.num_attention_heads,
            d_model=self.d_model,
            num_encoder_layers=self.num_encoder_layers,
            num_decoder_layers=self.num_decoder_layers,
            num_boundary_queries=self.num_boundary_queries,
            detr_dropout=self.detr_dropout,
            detr_feedforward_dim=self.detr_feedforward_dim,
            prediction_window_size=self.prediction_window_size,
            use_proprio=True,
            use_dino=True,
            transformer_dropout=self.transformer_dropout,
            embedding_dropout=self.embedding_dropout,
        )


def sinusoidal_position_encoding(
    positions: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    """Encode normalized positions in [0, 1] with sinusoidal embeddings."""
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=positions.device, dtype=positions.dtype)
        * -(math.log(10000.0) / max(half, 1))
    )
    angles = (positions.unsqueeze(-1) * 2.0 * math.pi) * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def extract_local_patch_1d(
    sequence: torch.Tensor,
    centers: torch.Tensor,
    patch_len: int,
    half_width_norm: float,
) -> torch.Tensor:
    """Sample local 1D patches around normalized centers using grid_sample.

    Args:
        sequence: Input sequence tensor of shape (B, C, T).
        centers: Normalized query centers in [0, 1], shape (B, Q).
        patch_len: Number of sampled temporal points per patch.
        half_width_norm: Half-width of the local patch in normalized [0, 1]
            window coordinates.

    Returns:
        Sampled local patches of shape (B, Q, C, patch_len).
    """
    rel = torch.linspace(
        -1.0,
        1.0,
        patch_len,
        device=sequence.device,
        dtype=sequence.dtype,
    )
    sample_pos = (
        centers.unsqueeze(-1) + rel.view(1, 1, patch_len) * half_width_norm
    )
    x_grid = (sample_pos * 2.0 - 1.0).clamp(-1.0, 1.0)
    y_grid = torch.zeros_like(x_grid)
    grid = torch.stack([x_grid, y_grid], dim=-1)

    seq_2d = sequence.unsqueeze(2)
    sampled = F.grid_sample(
        seq_2d,
        grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True,
    )
    return sampled.permute(0, 2, 1, 3).contiguous()


def corrupt_visual_features(
    dino_features: torch.Tensor,
    num_frames: int = 9,
    prob: float = 0.25,
    force_all: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply synthetic visual occlusion/blur/freeze to coarse DINO features."""
    batch_size, total_dim = dino_features.shape
    feat_dim = total_dim // num_frames
    reshaped = dino_features.view(batch_size, num_frames, feat_dim).clone()
    device = dino_features.device

    if force_all:
        corrupt_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
    else:
        corrupt_mask = torch.rand(batch_size, device=device) < prob

    modes = torch.randint(0, 3, (batch_size,), device=device)
    # Mode 0: random frame cutout (50-85% frames zeroed)
    m0 = corrupt_mask & (modes == 0)
    if m0.any():
        drop_p = 0.5 + 0.35 * torch.rand(batch_size, 1, device=device)
        frame_drop = torch.rand(batch_size, num_frames, device=device) < drop_p
        frame_drop[:, num_frames // 2] = True
        zero_mask = m0.unsqueeze(1) & frame_drop
        reshaped = reshaped.masked_fill(zero_mask.unsqueeze(-1), 0.0)

    # Mode 1: heavy Gaussian occlusion/blur corruption
    m1 = corrupt_mask & (modes == 1)
    if m1.any():
        feat_std = reshaped.std(dim=(1, 2), keepdim=True).clamp(min=0.1)
        scale = (1.5 + 1.5 * torch.rand(batch_size, 1, 1, device=device)) * feat_std
        noisy = reshaped + torch.randn_like(reshaped) * scale
        reshaped = torch.where(m1.view(batch_size, 1, 1), noisy, reshaped)

    # Mode 2: visual freeze (single frame repeated across window)
    m2 = corrupt_mask & (modes == 2)
    if m2.any():
        anchors = torch.randint(0, num_frames, (batch_size,), device=device)
        batch_idx = torch.arange(batch_size, device=device)
        frozen = reshaped[batch_idx, anchors].unsqueeze(1).expand(-1, num_frames, -1)
        reshaped = torch.where(m2.view(batch_size, 1, 1), frozen, reshaped)

    return reshaped.view(batch_size, total_dim), corrupt_mask


def corrupt_visual_pair(
    dino_features: torch.Tensor,
    dino_dense: torch.Tensor,
    num_frames: int = 9,
    prob: float = 0.25,
    force_all: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply consistent visual occlusion/blur/freeze to coarse and dense DINO."""
    batch_size, total_dim = dino_features.shape
    feat_dim = total_dim // num_frames
    dense_len = dino_dense.shape[1]
    coarse = dino_features.view(batch_size, num_frames, feat_dim).clone()
    dense = dino_dense.clone()
    device = dino_features.device

    if force_all:
        corrupt_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
    else:
        corrupt_mask = torch.rand(batch_size, device=device) < prob

    modes = torch.randint(0, 3, (batch_size,), device=device)

    # Mode 0: random frame cutout applied consistently across coarse and dense
    m0 = corrupt_mask & (modes == 0)
    if m0.any():
        drop_p = 0.5 + 0.35 * torch.rand(batch_size, 1, device=device)
        drop_dense = torch.rand(batch_size, dense_len, device=device) < drop_p
        drop_dense[:, dense_len // 2] = True
        coarse_idx = torch.linspace(
            0, dense_len - 1, num_frames, device=device
        ).long()
        drop_coarse = drop_dense[:, coarse_idx]
        dense = dense.masked_fill(
            (m0.unsqueeze(1) & drop_dense).unsqueeze(-1), 0.0
        )
        coarse = coarse.masked_fill(
            (m0.unsqueeze(1) & drop_coarse).unsqueeze(-1), 0.0
        )

    # Mode 1: heavy Gaussian occlusion/blur corruption
    m1 = corrupt_mask & (modes == 1)
    if m1.any():
        feat_std = dense.std(dim=(1, 2), keepdim=True).clamp(min=0.1)
        scale = (
            1.5 + 1.5 * torch.rand(batch_size, 1, 1, device=device)
        ) * feat_std
        dense_noisy = dense + torch.randn_like(dense) * scale
        coarse_noisy = coarse + torch.randn_like(coarse) * scale
        dense = torch.where(m1.view(batch_size, 1, 1), dense_noisy, dense)
        coarse = torch.where(m1.view(batch_size, 1, 1), coarse_noisy, coarse)

    # Mode 2: visual freeze (single frame repeated across both streams)
    m2 = corrupt_mask & (modes == 2)
    if m2.any():
        anchors = torch.randint(0, dense_len, (batch_size,), device=device)
        batch_idx = torch.arange(batch_size, device=device)
        anchor_feat = dense[batch_idx, anchors].unsqueeze(1)
        dense = torch.where(
            m2.view(batch_size, 1, 1),
            anchor_feat.expand(-1, dense_len, -1),
            dense,
        )
        coarse = torch.where(
            m2.view(batch_size, 1, 1),
            anchor_feat.expand(-1, num_frames, -1),
            coarse,
        )

    return coarse.view(batch_size, total_dim), dense, corrupt_mask


def corrupt_kinematic_tokens(
    tokenized_actions: torch.Tensor,
    vocab_size: int = 2048,
    prob: float = 0.25,
    force_all: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply synthetic teleop hesitation (freeze) or jitter to FAST tokens."""
    corrupted = tokenized_actions.clone()
    batch_size, seq_len = corrupted.shape
    device = corrupted.device
    pad_id = vocab_size

    if force_all:
        corrupt_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
    else:
        corrupt_mask = torch.rand(batch_size, device=device) < prob

    non_pad = corrupted != pad_id
    valid_lens = non_pad.sum(dim=1).clamp(min=1)
    modes = torch.randint(0, 2, (batch_size,), device=device)
    pos_grid = torch.arange(seq_len, device=device).unsqueeze(0)

    # Mode 0: teleop hesitation / stall (freeze contiguous 35-65% span)
    m0 = corrupt_mask & (modes == 0) & (valid_lens >= 4)
    if m0.any():
        frac = 0.35 + 0.30 * torch.rand(batch_size, device=device)
        spans = (valid_lens.float() * frac).long().clamp(min=2)
        max_start = (valid_lens - spans).clamp(min=1)
        starts = (
            torch.rand(batch_size, device=device) * max_start.float()
        ).long()
        in_span = (
            (pos_grid >= starts.unsqueeze(1))
            & (pos_grid < (starts + spans).unsqueeze(1))
            & non_pad
            & m0.unsqueeze(1)
        )
        batch_idx = torch.arange(batch_size, device=device)
        anchor_toks = corrupted[batch_idx, starts].unsqueeze(1).expand(-1, seq_len)
        corrupted = torch.where(in_span, anchor_toks, corrupted)

    # Mode 1: high-frequency teleop jitter (perturb 35-55% of active tokens)
    m1 = corrupt_mask & (modes == 1) & (valid_lens >= 4)
    if m1.any():
        j_rate = 0.35 + 0.20 * torch.rand(batch_size, 1, device=device)
        j_mask = (
            (torch.rand(batch_size, seq_len, device=device) < j_rate)
            & non_pad
            & m1.unsqueeze(1)
        )
        rand_toks = torch.randint(
            0, vocab_size, (batch_size, seq_len), device=device
        )
        corrupted = torch.where(j_mask, rand_toks, corrupted)

    return corrupted, corrupt_mask


class DiagnoseBoundaryDETR(nn.Module):
    """Stage-1 coarse boundary detector with 4D reliability diagnostics."""

    def __init__(self, config: DiagnoseRepairConfig):
        super().__init__()
        self.config = config
        backbone_cfg = config.to_backbone_config()
        self.backbone = BoundaryDETR(backbone_cfg, device='cpu')

        d_model = config.d_model
        dropout = config.detr_dropout

        self.position_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.temp_uncertainty_head = nn.Sequential(
            nn.Linear(d_model + config.visual_hidden_dim * 2 + 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.temp_uncertainty_head[-1].bias, -2.0)

        self.confidence_logit_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        self.vis_contrast_proj = nn.Sequential(
            nn.Linear(config.visual_hidden_dim, config.contrastive_dim),
            nn.LayerNorm(config.contrastive_dim),
            nn.GELU(),
            nn.Linear(config.contrastive_dim, config.contrastive_dim),
        )
        self.kin_contrast_proj = nn.Sequential(
            nn.Linear(config.token_embed_dim, config.contrastive_dim),
            nn.LayerNorm(config.contrastive_dim),
            nn.GELU(),
            nn.Linear(config.contrastive_dim, config.contrastive_dim),
        )

        self.vis_aux_head = nn.Sequential(
            nn.Linear(config.visual_hidden_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, config.prediction_window_size),
        )

        self.vis_reliability_head = nn.Sequential(
            nn.Linear(d_model + config.visual_hidden_dim + 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )
        self.kin_reliability_head = nn.Sequential(
            nn.Linear(d_model + config.token_embed_dim + 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )
        self.sem_reliability_head = nn.Sequential(
            nn.Linear(d_model + 5, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )

        # Unsupervised epistemic visual OOD buffers (fitted on train/val only).
        self.register_buffer(
            'vis_prototypes',
            torch.zeros(config.num_vis_prototypes, config.dino_dim),
        )
        self.register_buffer(
            'ood_dist_mean', torch.tensor(0.0, dtype=torch.float32)
        )
        self.register_buffer(
            'ood_dist_std', torch.tensor(1.0, dtype=torch.float32)
        )
        self.register_buffer(
            'cross_cos_mean', torch.tensor(0.7, dtype=torch.float32)
        )
        self.register_buffer(
            'cross_cos_std', torch.tensor(0.1, dtype=torch.float32)
        )
        self.register_buffer(
            'epistemic_calibrated', torch.tensor(False, dtype=torch.bool)
        )

    @torch.no_grad()
    def fit_epistemic_stats(
        self,
        train_dino_means: torch.Tensor,
        val_dino_means: torch.Tensor,
        val_cross_cos: torch.Tensor,
        num_iters: int = 15,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Fit spherical DINO prototypes on train split and ref stats on val.

        Uses strictly in-distribution train/val data (zero OOD exposure).
        """
        device = self.vis_prototypes.device
        tr = F.normalize(train_dino_means.float().to(device), dim=-1)
        va = F.normalize(val_dino_means.float().to(device), dim=-1)
        num_proto = self.vis_prototypes.shape[0]
        if len(tr) >= num_proto:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            init_idx = torch.randperm(len(tr), generator=gen, device=device)[
                :num_proto
            ]
            centers = tr[init_idx].clone()
            for _ in range(num_iters):
                assign = (tr @ centers.T).argmax(dim=-1)
                for k in range(num_proto):
                    mask = assign == k
                    if mask.any():
                        centers[k] = F.normalize(tr[mask].mean(dim=0), dim=0)
        else:
            centers = tr.repeat(
                (num_proto + max(len(tr), 1) - 1) // max(len(tr), 1), 1
            )[:num_proto]
        self.vis_prototypes.copy_(centers)

        val_ood_dist = 1.0 - (va @ centers.T).max(dim=-1).values
        d_mean = float(val_ood_dist.mean().item())
        d_std = float(val_ood_dist.std().clamp(min=1e-3).item())
        cc = val_cross_cos.float().to(device)
        cc_mean = float(cc.mean().item())
        cc_std = float(cc.std().clamp(min=1e-3).item())

        self.ood_dist_mean.fill_(d_mean)
        self.ood_dist_std.fill_(d_std)
        self.cross_cos_mean.fill_(cc_mean)
        self.cross_cos_std.fill_(cc_std)
        self.epistemic_calibrated.fill_(True)
        return {
            'ood_dist_mean': d_mean,
            'ood_dist_std': d_std,
            'cross_cos_mean': cc_mean,
            'cross_cos_std': cc_std,
        }

    def forward(
        self,
        tokenized_actions: torch.Tensor,
        dino_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run Stage-1 encoding, boundary prediction, and 4D diagnosis."""
        batch_size = tokenized_actions.shape[0]
        num_queries = self.config.num_boundary_queries

        proprio_feat = self.backbone.proprio_encoder(tokenized_actions)
        visual_seq, _ = self.backbone.visual_encoder(dino_features)
        fused_feat = self.backbone.cross_modal(proprio_feat, visual_seq)
        encoded_traj = self.backbone.trajectory_encoder(fused_feat)
        decoded_queries = self.backbone.boundary_decoder(encoded_traj)

        pred_positions = torch.sigmoid(
            self.position_head(decoded_queries).squeeze(-1)
        )
        pred_conf_logits = self.confidence_logit_head(decoded_queries).squeeze(
            -1
        )
        pred_confidences = torch.sigmoid(pred_conf_logits)

        vis_seq_t = visual_seq.transpose(1, 2)
        vis_step_half = 1.0 / max(float(self.config.num_dino_frames - 1), 1.0)
        query_vis_patch = extract_local_patch_1d(
            vis_seq_t,
            pred_positions.detach(),
            patch_len=3,
            half_width_norm=vis_step_half,
        )
        query_vis = query_vis_patch[..., 1]
        query_vis_grad = torch.abs(
            query_vis_patch[..., 2] - query_vis_patch[..., 0]
        )
        temp_unc_in = torch.cat(
            [
                decoded_queries.detach(),
                query_vis.detach(),
                query_vis_grad.detach(),
                pred_positions.detach().unsqueeze(-1),
                pred_confidences.detach().unsqueeze(-1),
            ],
            dim=-1,
        )
        pred_log_scale = (
            self.temp_uncertainty_head(temp_unc_in).squeeze(-1).clamp(-4.0, 0.5)
        )
        pred_scale = torch.exp(pred_log_scale)
        r_temp = torch.exp(
            -self.config.temp_reliability_alpha * pred_scale
        ).clamp(1e-4, 1.0 - 1e-4)

        raw_dino = dino_features.view(
            batch_size, self.config.num_dino_frames, self.config.dino_dim
        )
        vis_norm = raw_dino.norm(dim=-1).mean(dim=1, keepdim=True)
        vis_diff = (raw_dino[:, 1:] - raw_dino[:, :-1]).norm(dim=-1).mean(
            dim=1, keepdim=True
        )
        vis_stats = torch.cat([vis_norm, vis_diff], dim=-1)
        vis_stats_q = vis_stats.unsqueeze(1).expand(-1, num_queries, -1)

        vis_rel_in = torch.cat(
            [decoded_queries, query_vis, vis_stats_q], dim=-1
        )
        r_vis_logits = self.vis_reliability_head(vis_rel_in).squeeze(-1)
        r_vis_aleat = torch.sigmoid(r_vis_logits)

        pad_id = self.config.vocab_size
        non_pad = tokenized_actions != pad_id
        active_frac = non_pad.float().mean(dim=1, keepdim=True)
        tok_changes = (
            (tokenized_actions[:, 1:] != tokenized_actions[:, :-1])
            & non_pad[:, 1:]
        ).float().mean(dim=1, keepdim=True)
        kin_stats = torch.cat([active_frac, tok_changes], dim=-1)
        kin_stats_q = kin_stats.unsqueeze(1).expand(-1, num_queries, -1)
        proprio_q = proprio_feat.unsqueeze(1).expand(-1, num_queries, -1)

        kin_rel_in = torch.cat(
            [decoded_queries, proprio_q, kin_stats_q], dim=-1
        )
        r_kin_logits = self.kin_reliability_head(kin_rel_in).squeeze(-1)
        r_kin = torch.sigmoid(r_kin_logits)

        vis_global = visual_seq.mean(dim=1)
        z_vis = F.normalize(self.vis_contrast_proj(vis_global), dim=-1)
        z_kin = F.normalize(self.kin_contrast_proj(proprio_feat), dim=-1)
        cross_cos = (0.5 * (1.0 + (z_vis * z_kin).sum(dim=-1))).clamp(0.0, 1.0)
        cross_cos_q = cross_cos.unsqueeze(1).expand(-1, num_queries)

        raw_dino_mean = F.normalize(raw_dino.float().mean(dim=1), dim=-1)
        if bool(self.epistemic_calibrated.item()):
            proto_sim = (
                raw_dino_mean @ self.vis_prototypes.float().T
            ).max(dim=-1).values
            vis_ood_dist = (1.0 - proto_sim).clamp(0.0, 2.0)
            z_ood = F.relu(
                (vis_ood_dist - self.ood_dist_mean) / self.ood_dist_std - 1.0
            )
            z_cc = F.relu(
                (self.cross_cos_mean - cross_cos.float()) / self.cross_cos_std
                - 1.0
            )
            r_vis_epist_win = torch.exp(
                -self.config.epistemic_decay * (z_ood + z_cc)
            ).clamp(0.05, 1.0)
        else:
            vis_ood_dist = torch.zeros(
                batch_size, device=dino_features.device, dtype=torch.float32
            )
            r_vis_epist_win = torch.ones(
                batch_size, device=dino_features.device, dtype=torch.float32
            )
        r_vis_epist = (
            r_vis_epist_win.to(r_vis_aleat.dtype)
            .unsqueeze(1)
            .expand(-1, num_queries)
        )
        r_vis = (r_vis_aleat * r_vis_epist).clamp(1e-4, 1.0 - 1e-4)

        conf_margin = torch.abs(2.0 * pred_confidences.detach() - 1.0)
        pos_det = pred_positions.detach()
        pairwise_dist = torch.abs(
            pos_det.unsqueeze(2) - pos_det.unsqueeze(1)
        ) + torch.eye(num_queries, device=pos_det.device).unsqueeze(0) * 10.0
        min_query_dist = pairwise_dist.min(dim=-1).values.clamp(0.0, 1.0)
        modality_gap = torch.abs(r_vis.detach() - r_kin.detach())

        sem_signals = torch.stack(
            [
                cross_cos_q,
                conf_margin,
                modality_gap,
                min_query_dist,
                r_temp.detach(),
            ],
            dim=-1,
        )
        sem_rel_in = torch.cat([decoded_queries, sem_signals], dim=-1)
        r_sem_logits = self.sem_reliability_head(sem_rel_in).squeeze(-1)
        r_sem = torch.sigmoid(r_sem_logits)

        vis_aux_logits = self.vis_aux_head(vis_global)

        return {
            'pred_positions': pred_positions,
            'pred_conf_logits': pred_conf_logits,
            'pred_confidences': pred_confidences,
            'pred_log_scale': pred_log_scale,
            'pred_scale': pred_scale,
            'decoded_queries': decoded_queries,
            'proprio_feat': proprio_feat,
            'z_vis': z_vis,
            'z_kin': z_kin,
            'cross_cos': cross_cos,
            'vis_ood_dist': vis_ood_dist,
            'vis_aux_logits': vis_aux_logits,
            'r_temp': r_temp,
            'r_vis': r_vis,
            'r_vis_aleat': r_vis_aleat,
            'r_vis_epist': r_vis_epist,
            'r_kin': r_kin,
            'r_sem': r_sem,
            'r_vis_logits': r_vis_logits,
            'r_kin_logits': r_kin_logits,
            'r_sem_logits': r_sem_logits,
        }


class TemporalZoomInRefiner(nn.Module):
    """Lightweight specialist for low R_temp using local 30 Hz kinematics."""

    def __init__(self, config: DiagnoseRepairConfig):
        super().__init__()
        self.patch_len = config.zoom_patch_len
        self.half_width_norm = (
            config.zoom_half_width_sec / config.window_duration_sec
        )
        self.max_pos_delta = config.max_pos_delta
        self.use_dwt = bool(config.temporal_disentangle)
        if self.use_dwt:
            self.dwt = MultiScaleHaarDWT1d(
                channels=config.kinematic_dim, levels=3
            )
        in_channels = config.kinematic_dim + 1
        hidden = config.specialist_dim
        branch = hidden // 3
        rem = hidden - 2 * branch

        self.conv_k3 = nn.Conv1d(in_channels, branch, kernel_size=3, padding=1)
        self.conv_k7 = nn.Conv1d(in_channels, branch, kernel_size=7, padding=3)
        self.conv_k15 = nn.Conv1d(in_channels, rem, kernel_size=15, padding=7)
        self.norm1 = nn.GroupNorm(8, hidden)

        self.block2 = nn.Sequential(
            nn.Conv1d(
                hidden, hidden, kernel_size=5, stride=2, padding=2, groups=4
            ),
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Dropout(config.specialist_dropout),
            nn.Conv1d(
                hidden, hidden, kernel_size=5, stride=2, padding=2, groups=4
            ),
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )

        self.query_proj = nn.Linear(config.d_model + 3, hidden)
        self.attn_score = nn.Linear(hidden, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(config.specialist_dropout),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        proprio_30hz: torch.Tensor,
        pred_positions: torch.Tensor,
        pred_confidences: torch.Tensor,
        r_temp: torch.Tensor,
        decoded_queries: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict local 30 Hz temporal residual (delta_t, delta_logit)."""
        batch_size, num_queries = pred_positions.shape
        kin_seq = proprio_30hz.transpose(1, 2)
        patches = extract_local_patch_1d(
            kin_seq,
            pred_positions,
            patch_len=self.patch_len,
            half_width_norm=self.half_width_norm,
        )
        if self.use_dwt:
            patches_flat = patches.reshape(
                batch_size * num_queries, -1, self.patch_len
            )
            patches_fused, _, _ = self.dwt(patches_flat)
            patches = patches_fused.view(
                batch_size, num_queries, -1, self.patch_len
            )

        rel = torch.linspace(
            -1.0,
            1.0,
            self.patch_len,
            device=patches.device,
            dtype=patches.dtype,
        ).view(1, 1, 1, self.patch_len).expand(batch_size, num_queries, 1, -1)
        patches = torch.cat([patches, rel], dim=2)
        flat = patches.reshape(batch_size * num_queries, -1, self.patch_len)

        feat = torch.cat(
            [self.conv_k3(flat), self.conv_k7(flat), self.conv_k15(flat)],
            dim=1,
        )
        feat = F.gelu(self.norm1(feat))
        feat = self.block2(feat)

        q_in = torch.cat(
            [
                decoded_queries,
                pred_positions.unsqueeze(-1),
                pred_confidences.unsqueeze(-1),
                r_temp.unsqueeze(-1),
            ],
            dim=-1,
        )
        q_ctx = F.gelu(self.query_proj(q_in)).reshape(
            batch_size * num_queries, -1
        )

        feat_t = feat.transpose(1, 2)
        attn_logits = self.attn_score(
            torch.tanh(feat_t + q_ctx.unsqueeze(1))
        ).squeeze(-1)
        attn_weights = F.softmax(attn_logits, dim=-1)
        pooled = (feat_t * attn_weights.unsqueeze(-1)).sum(dim=1)

        out = self.head(torch.cat([pooled, q_ctx], dim=-1)).view(
            batch_size, num_queries, 2
        )
        delta_t = self.max_pos_delta * torch.tanh(out[..., 0])
        delta_logit = out[..., 1]
        return delta_t, delta_logit


class ProprioDominantRefiner(nn.Module):
    """Visual-free specialist for low R_vis with residual + proposal recovery."""

    def __init__(self, config: DiagnoseRepairConfig):
        super().__init__()
        self.max_pos_delta = config.max_pos_delta
        self.num_queries = config.num_boundary_queries
        self.use_bimanual = bool(
            config.temporal_disentangle and config.kinematic_dim == 30
        )
        self.last_e_bimanual: Optional[torch.Tensor] = None
        hidden = config.specialist_dim

        if self.use_bimanual:
            self.bimanual_encoder = SharedBimanualTCNEncoder(
                hidden=hidden, dropout=config.specialist_dropout
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv1d(
                    config.kinematic_dim,
                    hidden,
                    kernel_size=7,
                    stride=3,
                    padding=3,
                ),
                nn.GroupNorm(8, hidden),
                nn.GELU(),
                nn.Conv1d(hidden, hidden, kernel_size=5, stride=3, padding=2),
                nn.GroupNorm(8, hidden),
                nn.GELU(),
            )
            self.tcn1 = nn.Sequential(
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1),
                nn.GroupNorm(8, hidden),
                nn.GELU(),
                nn.Dropout(config.specialist_dropout),
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
                nn.GroupNorm(8, hidden),
            )
            self.tcn2 = nn.Sequential(
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4),
                nn.GroupNorm(8, hidden),
                nn.GELU(),
                nn.Dropout(config.specialist_dropout),
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1),
                nn.GroupNorm(8, hidden),
            )

        self.query_init = nn.Sequential(
            nn.Linear(64 + 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=4,
            dropout=config.specialist_dropout,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(config.specialist_dropout),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

        # Standalone vision-free boundary proposal decoder for missed-proposal
        # recovery and severe visual-occlusion fallback.
        self.prop_query_embed = nn.Embedding(self.num_queries, hidden)
        self.prop_query_pos = nn.Embedding(self.num_queries, hidden)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=config.specialist_dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.prop_decoder = nn.TransformerDecoder(
            dec_layer, num_layers=2, norm=nn.LayerNorm(hidden)
        )
        self.prop_pos_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.prop_conf_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        anchors = torch.linspace(0.08, 0.92, self.num_queries)
        self.register_buffer(
            'prop_anchor_logits',
            torch.logit(anchors.clamp(0.05, 0.95)),
        )

    def _encode_kinematics(
        self, proprio_30hz: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode 30 Hz kinematics into (feat_map, memory, e_bimanual)."""
        kin = proprio_30hz.transpose(1, 2)
        e_bimanual: Optional[torch.Tensor] = None
        if self.use_bimanual:
            feat, e_bimanual = self.bimanual_encoder(kin)
        else:
            feat = self.stem(kin)
            feat = F.gelu(feat + self.tcn1(feat))
            feat = F.gelu(feat + self.tcn2(feat))

        seq_len = feat.shape[-1]
        time_grid = torch.linspace(
            0.0, 1.0, seq_len, device=feat.device, dtype=feat.dtype
        )
        time_pe = sinusoidal_position_encoding(time_grid, feat.shape[1])
        memory = feat.transpose(1, 2) + time_pe.unsqueeze(0)
        return feat, memory, e_bimanual

    def forward_standalone_only(
        self, proprio_30hz: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict standalone vision-free proposals from 30 Hz kinematics."""
        batch_size = proprio_30hz.shape[0]
        _, memory, _ = self._encode_kinematics(proprio_30hz)
        q_init = (
            self.prop_query_embed.weight + self.prop_query_pos.weight
        ).unsqueeze(0).expand(batch_size, -1, -1)
        prop_decoded = self.prop_decoder(q_init, memory)
        prop_pos_raw = (
            self.prop_pos_head(prop_decoded).squeeze(-1)
            + self.prop_anchor_logits.unsqueeze(0)
        )
        prop_positions = torch.sigmoid(prop_pos_raw)
        prop_conf_logits = self.prop_conf_head(prop_decoded).squeeze(-1)
        return prop_positions, prop_conf_logits

    def forward(
        self,
        proprio_30hz: torch.Tensor,
        pred_positions: torch.Tensor,
        pred_confidences: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict kinematic residuals and standalone vision-free proposals."""
        batch_size = proprio_30hz.shape[0]
        feat, memory, e_bimanual = self._encode_kinematics(proprio_30hz)
        self.last_e_bimanual = e_bimanual

        pos_pe = sinusoidal_position_encoding(pred_positions, 64)
        q_raw = torch.cat(
            [
                pos_pe,
                pred_positions.unsqueeze(-1),
                pred_confidences.unsqueeze(-1),
            ],
            dim=-1,
        )
        query = self.query_init(q_raw)

        attended, _ = self.cross_attn(query, memory, memory)
        local_kin = extract_local_patch_1d(
            feat, pred_positions, patch_len=1, half_width_norm=0.0
        ).squeeze(-1)

        out = self.head(torch.cat([attended, local_kin], dim=-1))
        delta_t = self.max_pos_delta * torch.tanh(out[..., 0])
        delta_logit = out[..., 1]

        q_init = (
            self.prop_query_embed.weight + self.prop_query_pos.weight
        ).unsqueeze(0).expand(batch_size, -1, -1)
        prop_decoded = self.prop_decoder(q_init, memory)
        prop_pos_raw = (
            self.prop_pos_head(prop_decoded).squeeze(-1)
            + self.prop_anchor_logits.unsqueeze(0)
        )
        prop_positions = torch.sigmoid(prop_pos_raw)
        prop_conf_logits = self.prop_conf_head(prop_decoded).squeeze(-1)

        return delta_t, delta_logit, prop_positions, prop_conf_logits


class VisualStateChangeVerifier(nn.Module):
    """Lightweight visual diff verifier for low R_kin (teleop hesitation)."""

    def __init__(self, config: DiagnoseRepairConfig):
        super().__init__()
        self.max_pos_delta = config.max_pos_delta
        self.use_phase_align = bool(config.temporal_disentangle)
        self.window_duration_sec = config.window_duration_sec
        self.max_phase_norm = (
            config.max_phase_shift_sec / config.window_duration_sec
        )
        self.last_e_phase: Optional[torch.Tensor] = None
        hidden = config.specialist_dim
        self.half_width_norm = 3.0 / max(
            float(config.prediction_window_size - 1), 1.0
        )

        self.frame_proj = nn.Sequential(
            nn.Linear(config.dino_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(config.specialist_dropout),
        )
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.local_conv = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        if self.use_phase_align:
            self.phase_head = nn.Sequential(
                nn.Linear(hidden * 2 + 3, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.phase_head[-1].weight)
            nn.init.zeros_(self.phase_head[-1].bias)
        extra_scalars = 17 if self.use_phase_align else 15
        self.head = nn.Sequential(
            nn.Linear(hidden * 3 + extra_scalars, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(config.specialist_dropout),
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        dino_dense: torch.Tensor,
        pred_positions: torch.Tensor,
        pred_confidences: torch.Tensor,
        r_kin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Verify visual state change across candidate boundaries."""
        batch_size, num_queries = pred_positions.shape

        proj = self.frame_proj(dino_dense).transpose(1, 2)
        proj = proj + self.temporal_conv(proj)

        delta_phase: Optional[torch.Tensor] = None
        if self.use_phase_align:
            init_patch = extract_local_patch_1d(
                proj,
                pred_positions,
                patch_len=7,
                half_width_norm=self.half_width_norm,
            )
            init_diff = init_patch[..., 4:].mean(dim=-1) - init_patch[
                ..., :3
            ].mean(dim=-1)
            phase_in = torch.cat(
                [
                    init_patch[..., 3],
                    init_diff,
                    pred_positions.unsqueeze(-1),
                    pred_confidences.unsqueeze(-1),
                    r_kin.unsqueeze(-1),
                ],
                dim=-1,
            )
            delta_phase = self.max_phase_norm * torch.tanh(
                self.phase_head(phase_in).squeeze(-1)
            )
            self.last_e_phase = delta_phase.abs() * self.window_duration_sec
            vis_centers = (pred_positions + delta_phase).clamp(0.0, 1.0)
        else:
            self.last_e_phase = None
            vis_centers = pred_positions

        raw_norm = F.normalize(dino_dense, dim=-1).transpose(1, 2)
        raw_patch = extract_local_patch_1d(
            raw_norm,
            vis_centers,
            patch_len=7,
            half_width_norm=self.half_width_norm,
        )

        scalar_feats: List[torch.Tensor] = []
        for scale in (1, 2, 3):
            pre = F.normalize(
                raw_patch[..., 3 - scale : 3].mean(dim=-1), dim=-1
            )
            post = F.normalize(
                raw_patch[..., 4 : 4 + scale].mean(dim=-1), dim=-1
            )
            cos_dist = 1.0 - (pre * post).sum(dim=-1, keepdim=True)
            l2_dist = (post - pre).norm(dim=-1, keepdim=True)
            scalar_feats.extend([cos_dist, l2_dist])

        step_cos = 1.0 - (
            F.normalize(raw_patch[..., :-1], dim=2)
            * F.normalize(raw_patch[..., 1:], dim=2)
        ).sum(dim=2)
        scalar_feats.append(step_cos)
        change_scalars = torch.cat(scalar_feats, dim=-1)

        patch = extract_local_patch_1d(
            proj,
            vis_centers,
            patch_len=7,
            half_width_norm=self.half_width_norm,
        )

        pre_feat = patch[..., :3].mean(dim=-1)
        post_feat = patch[..., 4:].mean(dim=-1)
        diff_feat = post_feat - pre_feat
        abs_diff_feat = torch.abs(diff_feat)

        pooled = self.local_conv(
            patch.reshape(batch_size * num_queries, -1, 7)
        ).view(batch_size, num_queries, -1)

        feat_parts = [
            pooled,
            diff_feat,
            abs_diff_feat,
            change_scalars,
            pred_positions.unsqueeze(-1),
            pred_confidences.unsqueeze(-1),
            r_kin.unsqueeze(-1),
        ]
        if delta_phase is not None:
            feat_parts.extend(
                [delta_phase.unsqueeze(-1), delta_phase.abs().unsqueeze(-1)]
            )
        verifier_in = torch.cat(feat_parts, dim=-1)
        out = self.head(verifier_in)
        delta_t = self.max_pos_delta * torch.tanh(out[..., 0])
        delta_logit = out[..., 1]
        return delta_t, delta_logit


class CrossModalCoherenceRefiner(nn.Module):
    """Lightweight cross-modal and inter-query coherence refiner for R_sem."""

    def __init__(self, config: DiagnoseRepairConfig):
        super().__init__()
        self.max_pos_delta = config.max_pos_delta
        self.use_phase_align = bool(config.temporal_disentangle)
        self.window_duration_sec = config.window_duration_sec
        self.max_phase_norm = (
            config.max_phase_shift_sec / config.window_duration_sec
        )
        self.last_e_phase: Optional[torch.Tensor] = None
        hidden = config.specialist_dim
        self.half_width_vis = 2.0 / max(
            float(config.prediction_window_size - 1), 1.0
        )
        self.half_width_kin = 1.0 / config.window_duration_sec

        self.vis_summary = nn.Sequential(
            nn.Linear(config.dino_dim * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.kin_summary = nn.Sequential(
            nn.Linear(config.kinematic_dim * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        if self.use_phase_align:
            self.phase_head = nn.Sequential(
                nn.Linear(64 + 64 + 2, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.phase_head[-1].weight)
            nn.init.zeros_(self.phase_head[-1].bias)
        extra_dims = 12 if self.use_phase_align else 10
        self.query_in_proj = nn.Sequential(
            nn.Linear(config.d_model + 64 + 64 + extra_dims, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=config.specialist_dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.set_transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=2, norm=nn.LayerNorm(hidden)
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        dino_dense: torch.Tensor,
        proprio_30hz: torch.Tensor,
        pred_positions: torch.Tensor,
        pred_confidences: torch.Tensor,
        reliabilities: torch.Tensor,
        decoded_queries: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Refine cross-modal alignment and suppress inter-query duplicates."""
        num_queries = pred_positions.shape[1]

        vis_patch = extract_local_patch_1d(
            dino_dense.transpose(1, 2),
            pred_positions,
            patch_len=5,
            half_width_norm=self.half_width_vis,
        )
        vis_pre = vis_patch[..., :2].mean(dim=-1)
        vis_post = vis_patch[..., 3:].mean(dim=-1)
        vis_ctx = self.vis_summary(
            torch.cat([vis_post - vis_pre, vis_patch[..., 2]], dim=-1)
        )

        kin_patch = extract_local_patch_1d(
            proprio_30hz.transpose(1, 2),
            pred_positions,
            patch_len=31,
            half_width_norm=self.half_width_kin,
        )
        kin_mean = kin_patch.mean(dim=-1)
        kin_std = kin_patch.std(dim=-1)
        kin_ctx = self.kin_summary(torch.cat([kin_mean, kin_std], dim=-1))

        delta_phase: Optional[torch.Tensor] = None
        if self.use_phase_align:
            phase_in = torch.cat(
                [
                    vis_ctx,
                    kin_ctx,
                    pred_positions.unsqueeze(-1),
                    pred_confidences.unsqueeze(-1),
                ],
                dim=-1,
            )
            delta_phase = self.max_phase_norm * torch.tanh(
                self.phase_head(phase_in).squeeze(-1)
            )
            self.last_e_phase = delta_phase.abs() * self.window_duration_sec
            vis_centers = (pred_positions + delta_phase).clamp(0.0, 1.0)
            vis_patch = extract_local_patch_1d(
                dino_dense.transpose(1, 2),
                vis_centers,
                patch_len=5,
                half_width_norm=self.half_width_vis,
            )
            vis_pre = vis_patch[..., :2].mean(dim=-1)
            vis_post = vis_patch[..., 3:].mean(dim=-1)
            vis_ctx = self.vis_summary(
                torch.cat([vis_post - vis_pre, vis_patch[..., 2]], dim=-1)
            )
        else:
            self.last_e_phase = None

        pos_dist = torch.abs(
            pred_positions.unsqueeze(2) - pred_positions.unsqueeze(1)
        )
        eye = torch.eye(
            num_queries, device=pred_positions.device, dtype=torch.bool
        ).unsqueeze(0)
        other_dist = pos_dist.masked_fill(eye, 10.0)
        min_dist = other_dist.min(dim=-1).values.clamp(0.0, 1.0)

        nearby_mask = (other_dist < (2.5 / 18.0)).float()
        other_conf = pred_confidences.unsqueeze(1).expand(-1, num_queries, -1)
        nearby_conf_sum = (nearby_mask * other_conf).sum(dim=-1)
        higher_conf_nearby = (
            nearby_mask
            * (other_conf > pred_confidences.unsqueeze(-1)).float()
            * other_conf
        ).max(dim=-1).values
        conf_rank_norm = (
            (other_conf > pred_confidences.unsqueeze(-1)).float().sum(dim=-1)
            / max(float(num_queries - 1), 1.0)
        )

        scalar_list = [
            pred_positions,
            pred_confidences,
            min_dist,
            nearby_conf_sum,
            higher_conf_nearby,
            conf_rank_norm,
        ]
        if delta_phase is not None:
            scalar_list.extend([delta_phase, delta_phase.abs()])
        rel_scalars = torch.stack(scalar_list, dim=-1)
        token_in = torch.cat(
            [decoded_queries, vis_ctx, kin_ctx, reliabilities, rel_scalars],
            dim=-1,
        )
        tokens = self.query_in_proj(token_in)
        refined_tokens = self.set_transformer(tokens)

        out = self.head(refined_tokens)
        delta_t = self.max_pos_delta * torch.tanh(out[..., 0])
        delta_logit = out[..., 1]
        return delta_t, delta_logit


class DiagnoseThenRepairNet(nn.Module):
    """Complete two-stage Diagnose-then-Repair boundary segmentation network."""

    def __init__(self, config: DiagnoseRepairConfig):
        super().__init__()
        self.config = config
        if config.stage1_backbone == 'fact':
            from models.diagnose_fact import DiagnoseFACTStage1

            self.stage1: nn.Module = DiagnoseFACTStage1(config)
        else:
            self.stage1 = DiagnoseBoundaryDETR(config)

        self.temp_refiner = TemporalZoomInRefiner(config)
        self.vis_refiner = ProprioDominantRefiner(config)
        self.kin_refiner = VisualStateChangeVerifier(config)
        self.sem_refiner = CrossModalCoherenceRefiner(config)

        self.gate_slope = nn.Parameter(torch.full((4,), 2.0))
        self.gate_bias = nn.Parameter(torch.full((4,), 0.0))

        self.register_buffer(
            'routing_thresholds',
            torch.tensor(
                [
                    config.tau_temp,
                    config.tau_vis,
                    config.tau_kin,
                    config.tau_sem,
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            'vis_fallback_threshold',
            torch.tensor(config.vis_fallback_threshold, dtype=torch.float32),
        )
        self.register_buffer(
            'kin_fallback_threshold',
            torch.tensor(config.kin_fallback_threshold, dtype=torch.float32),
        )

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        prefix: str,
        local_metadata: Dict[str, object],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        """Keep backward compatibility with checkpoints lacking kin threshold."""
        key = prefix + 'kin_fallback_threshold'
        if key not in state_dict:
            state_dict[key] = torch.zeros_like(self.kin_fallback_threshold)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def freeze_stage1(self) -> None:
        """Freeze Stage-1 parameters during Stage-2 specialist training."""
        for param in self.stage1.parameters():
            param.requires_grad = False

    def unfreeze_stage1(self) -> None:
        """Unfreeze Stage-1 parameters."""
        for param in self.stage1.parameters():
            param.requires_grad = True

    def specialist_parameters(self) -> List[nn.Parameter]:
        """Return trainable parameters belonging exclusively to Stage 2."""
        modules = [
            self.temp_refiner,
            self.vis_refiner,
            self.kin_refiner,
            self.sem_refiner,
        ]
        params: List[nn.Parameter] = [self.gate_slope, self.gate_bias]
        for module in modules:
            params.extend(list(module.parameters()))
        return params

    def set_routing_thresholds(
        self,
        tau_temp: float,
        tau_vis: float,
        tau_kin: float,
        tau_sem: float,
    ) -> None:
        """Update per-dimension routing thresholds calibrated on val split."""
        self.routing_thresholds.copy_(
            torch.tensor(
                [tau_temp, tau_vis, tau_kin, tau_sem],
                device=self.routing_thresholds.device,
                dtype=self.routing_thresholds.dtype,
            )
        )

    def set_vis_fallback_threshold(self, threshold: float) -> None:
        """Update val-calibrated threshold for severe visual fallback."""
        self.vis_fallback_threshold.fill_(float(threshold))

    def set_kin_fallback_threshold(self, threshold: float) -> None:
        """Update val-calibrated threshold for severe kinematic fallback."""
        self.kin_fallback_threshold.fill_(float(threshold))

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return parameter counts for Stage 1 and each lightweight specialist."""
        counts = {
            'stage1_total': sum(p.numel() for p in self.stage1.parameters()),
            'temp_refiner': sum(
                p.numel() for p in self.temp_refiner.parameters()
            ),
            'vis_refiner': sum(
                p.numel() for p in self.vis_refiner.parameters()
            ),
            'kin_refiner': sum(
                p.numel() for p in self.kin_refiner.parameters()
            ),
            'sem_refiner': sum(
                p.numel() for p in self.sem_refiner.parameters()
            ),
        }
        counts['stage2_total'] = (
            counts['temp_refiner']
            + counts['vis_refiner']
            + counts['kin_refiner']
            + counts['sem_refiner']
            + 8
        )
        counts['total'] = counts['stage1_total'] + counts['stage2_total']
        return counts

    def forward(
        self,
        tokenized_actions: torch.Tensor,
        dino_features: torch.Tensor,
        dino_dense: Optional[torch.Tensor] = None,
        proprio_30hz: Optional[torch.Tensor] = None,
        mode: str = 'repair_eval',
        always_on: bool = False,
        active_specialists: Optional[Sequence[str]] = None,
        specialist_dropout: float = 0.0,
        stage1_out_override: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run Stage 1 and optionally Stage-2 specialist repair."""
        if mode == 'diagnose_only':
            if self.config.stage1_backbone == 'fact':
                if dino_dense is None or proprio_30hz is None:
                    raise ValueError(
                        'dino_dense and proprio_30hz are required for FACT.'
                    )
                return self.stage1(
                    dino_dense, proprio_30hz, apply_eef_aug=self.training
                )
            return self.stage1(tokenized_actions, dino_features)

        if dino_dense is None or proprio_30hz is None:
            raise ValueError(
                'dino_dense and proprio_30hz are required for Stage-2 repair.'
            )

        enabled = set(
            SPECIALIST_NAMES
            if active_specialists is None
            else active_specialists
        )

        if stage1_out_override is not None:
            stage1_out = stage1_out_override
        elif mode == 'repair_train':
            with torch.no_grad():
                if self.config.stage1_backbone == 'fact':
                    stage1_out = self.stage1(dino_dense, proprio_30hz)
                else:
                    stage1_out = self.stage1(tokenized_actions, dino_features)
        else:
            if self.config.stage1_backbone == 'fact':
                stage1_out = self.stage1(dino_dense, proprio_30hz)
            else:
                stage1_out = self.stage1(tokenized_actions, dino_features)

        pos1 = stage1_out['pred_positions'].detach()
        logit1 = stage1_out['pred_conf_logits'].detach()
        conf1 = stage1_out['pred_confidences'].detach()
        dec_q = stage1_out['decoded_queries'].detach()

        r_temp = stage1_out['r_temp'].detach()
        r_vis = stage1_out['r_vis'].detach()
        r_kin = stage1_out['r_kin'].detach()
        r_sem = stage1_out['r_sem'].detach()
        rel_stack = torch.stack([r_temp, r_vis, r_kin, r_sem], dim=-1)

        batch_size = pos1.shape[0]
        device = pos1.device

        # During Stage-2 training, perturb Stage-1 proposals so residual
        # specialists learn to correct realistic unseen-data errors rather than
        # memorizing Stage 1's low-error training fit.
        if mode == 'repair_train' and self.training:
            pos_in = (
                pos1
                + torch.randn_like(pos1) * self.config.stage2_pos_jitter_std
            ).clamp(0.0, 1.0)
            logit_in = (
                logit1
                + torch.randn_like(logit1) * self.config.stage2_logit_jitter_std
            )
            conf_in = torch.sigmoid(logit_in)
            if (
                self.config.proprio_mode == 'eef'
                and proprio_30hz.shape[-1] == 30
            ):
                proprio_30hz = self._augment_eef_batch(proprio_30hz)
        else:
            pos_in = pos1
            logit_in = logit1
            conf_in = conf1

        zeros = torch.zeros_like(pos1)
        deltas_t: Dict[str, torch.Tensor] = {}
        deltas_l: Dict[str, torch.Tensor] = {}
        prop_pos = torch.zeros_like(pos1)
        prop_logits = torch.full_like(logit1, -10.0)
        r_vis_win = r_vis.mean(dim=1)
        r_kin_win = r_kin.mean(dim=1)
        vis_low = (r_vis_win < self.vis_fallback_threshold) & ('vis' in enabled)
        kin_low = (r_kin_win < self.kin_fallback_threshold) & (
            self.kin_fallback_threshold > 0.0
        )
        # Symmetric arbitration: when both modalities fall below their
        # thresholds, prioritize whichever modality has lower reliability.
        severe_kin_fail = kin_low & ((~vis_low) | (r_kin_win < r_vis_win))
        severe_vis_fail = vis_low & (~severe_kin_fail)

        if mode == 'repair_train' or always_on:
            if 'temp' in enabled:
                deltas_t['temp'], deltas_l['temp'] = self.temp_refiner(
                    proprio_30hz, pos_in, conf_in, r_temp, dec_q
                )
            else:
                deltas_t['temp'], deltas_l['temp'] = zeros, zeros

            if 'vis' in enabled:
                deltas_t['vis'], deltas_l['vis'], prop_pos, prop_logits = (
                    self.vis_refiner(proprio_30hz, pos_in, conf_in)
                )
            else:
                deltas_t['vis'], deltas_l['vis'] = zeros, zeros

            if 'kin' in enabled:
                deltas_t['kin'], deltas_l['kin'] = self.kin_refiner(
                    dino_dense, pos_in, conf_in, r_kin
                )
            else:
                deltas_t['kin'], deltas_l['kin'] = zeros, zeros

            if 'sem' in enabled:
                deltas_t['sem'], deltas_l['sem'] = self.sem_refiner(
                    dino_dense, proprio_30hz, pos_in, conf_in, rel_stack, dec_q
                )
            else:
                deltas_t['sem'], deltas_l['sem'] = zeros, zeros

            cand_mask = conf1 > self.config.candidate_conf_threshold
            trigger_masks = torch.stack(
                [
                    cand_mask if name in enabled else torch.zeros_like(cand_mask)
                    for name in SPECIALIST_NAMES
                ],
                dim=-1,
            )
            if mode != 'repair_train' and severe_kin_fail.any():
                trigger_masks[severe_kin_fail, :, :] = False
        else:
            cand_mask = conf1 > self.config.candidate_conf_threshold
            tau = self.routing_thresholds.view(1, 1, 4)
            below_tau = rel_stack < tau
            enabled_vec = torch.tensor(
                [name in enabled for name in SPECIALIST_NAMES],
                device=device,
                dtype=torch.bool,
            ).view(1, 1, 4)
            trigger_masks = cand_mask.unsqueeze(-1) & below_tau & enabled_vec

            deltas_t = {name: zeros.clone() for name in SPECIALIST_NAMES}
            deltas_l = {name: zeros.clone() for name in SPECIALIST_NAMES}

            # Modality-aware guard: when vision fails severely across the
            # window, suppress vision-dependent specialists (kin/sem) and force
            # the vision-free proprioceptive specialist to recover proposals.
            if severe_vis_fail.any():
                trigger_masks[severe_vis_fail, :, 2] = False
                trigger_masks[severe_vis_fail, :, 3] = False
            # Symmetric guard: when kinematics fails severely across the
            # window, bypass Stage-2 specialists so corrupted proprioception
            # cannot poison Stage-1's kinematically resilient predictions.
            if severe_kin_fail.any():
                trigger_masks[severe_kin_fail, :, :] = False

            spec_idx_map = {'temp': 0, 'vis': 1, 'kin': 2, 'sem': 3}
            for name, idx in spec_idx_map.items():
                if name not in enabled:
                    continue
                sample_mask = trigger_masks[..., idx].any(dim=1)
                if name == 'vis':
                    sample_mask = sample_mask | severe_vis_fail
                active_rows = torch.nonzero(
                    sample_mask, as_tuple=False
                ).squeeze(-1)
                if len(active_rows) == 0:
                    continue
                if name == 'temp':
                    dt, dl = self.temp_refiner(
                        proprio_30hz[active_rows],
                        pos1[active_rows],
                        conf1[active_rows],
                        r_temp[active_rows],
                        dec_q[active_rows],
                    )
                elif name == 'vis':
                    dt, dl, pp, pl = self.vis_refiner(
                        proprio_30hz[active_rows],
                        pos1[active_rows],
                        conf1[active_rows],
                    )
                    prop_pos[active_rows] = pp.to(prop_pos.dtype)
                    prop_logits[active_rows] = pl.to(prop_logits.dtype)
                elif name == 'kin':
                    dt, dl = self.kin_refiner(
                        dino_dense[active_rows],
                        pos1[active_rows],
                        conf1[active_rows],
                        r_kin[active_rows],
                    )
                else:
                    dt, dl = self.sem_refiner(
                        dino_dense[active_rows],
                        proprio_30hz[active_rows],
                        pos1[active_rows],
                        conf1[active_rows],
                        rel_stack[active_rows],
                        dec_q[active_rows],
                    )
                deltas_t[name][active_rows] = dt.to(deltas_t[name].dtype)
                deltas_l[name][active_rows] = dl.to(deltas_l[name].dtype)

        unreliability = 1.0 - rel_stack
        soft_gates = torch.sigmoid(
            self.gate_slope.view(1, 1, 4) * unreliability
            + self.gate_bias.view(1, 1, 4)
        )

        if mode == 'repair_train':
            route_weights = soft_gates
            if severe_vis_fail.any():
                vis_guard = torch.ones_like(route_weights)
                vis_guard[severe_vis_fail, :, 2] = 0.0
                vis_guard[severe_vis_fail, :, 3] = 0.0
                route_weights = route_weights * vis_guard
            if specialist_dropout > 0.0 and self.training:
                keep = (
                    torch.rand(batch_size, 1, 4, device=device)
                    >= specialist_dropout
                ).float()
                all_zero = keep.sum(dim=-1, keepdim=True) == 0
                keep = torch.where(all_zero, torch.ones_like(keep), keep)
                route_weights = route_weights * keep
        else:
            route_weights = soft_gates * trigger_masks.float()

        delta_t_stack = torch.stack(
            [deltas_t[name] for name in SPECIALIST_NAMES], dim=-1
        )
        delta_l_stack = torch.stack(
            [deltas_l[name] for name in SPECIALIST_NAMES], dim=-1
        )

        total_delta_t = (route_weights * delta_t_stack).sum(dim=-1)
        total_delta_l = (route_weights * delta_l_stack).sum(dim=-1)

        refined_positions = (pos_in + total_delta_t).clamp(0.0, 1.0)
        refined_conf_logits = logit_in + total_delta_l

        # Proposal recovery at inference when visual reliability degrades:
        # 1) Severe visual failure: hand off directly to standalone vision-free
        #    30 Hz proprioceptive proposals.
        # 2) Moderate low R_vis: inject high-confidence standalone proprioceptive
        #    proposals that have no nearby Stage-1 candidate into inactive slots.
        if mode != 'repair_train' and 'vis' in enabled:
            refined_positions, refined_conf_logits = (
                self.apply_proposal_recovery(
                    refined_positions=refined_positions,
                    refined_conf_logits=refined_conf_logits,
                    prop_pos=prop_pos,
                    prop_logits=prop_logits,
                    severe_vis_fail=severe_vis_fail,
                    vis_triggered_rows=(
                        trigger_masks[..., 1].any(dim=1) & (~severe_kin_fail)
                    ),
                    proposal_recovery_min_dist=(
                        self.config.proposal_recovery_min_dist
                    ),
                    proposal_recovery_conf=self.config.proposal_recovery_conf,
                    candidate_conf_threshold=(
                        self.config.candidate_conf_threshold
                    ),
                )
            )

        refined_confidences = torch.sigmoid(refined_conf_logits)

        output = dict(stage1_out)
        output.update(
            {
                'stage1_positions': pos1,
                'stage1_confidences': conf1,
                'stage1_conf_logits': logit1,
                'pred_positions': refined_positions,
                'pred_conf_logits': refined_conf_logits,
                'pred_confidences': refined_confidences,
                'severe_vis_fail': severe_vis_fail,
                'severe_kin_fail': severe_kin_fail,
                'trigger_masks': trigger_masks,
                'candidate_mask': cand_mask,
                'delta_t_stack': delta_t_stack,
                'delta_l_stack': delta_l_stack,
                'proprio_standalone': {
                    'pred_positions': prop_pos,
                    'pred_conf_logits': prop_logits,
                    'pred_confidences': torch.sigmoid(prop_logits),
                },
                'specialist_preds': {
                    name: {
                        'pred_positions': (pos_in + deltas_t[name]).clamp(
                            0.0, 1.0
                        ),
                        'pred_conf_logits': logit_in + deltas_l[name],
                        'pred_confidences': torch.sigmoid(
                            logit_in + deltas_l[name]
                        ),
                    }
                    for name in SPECIALIST_NAMES
                },
            }
        )
        if self.config.temporal_disentangle:
            if self.vis_refiner.last_e_bimanual is not None:
                output['e_bimanual'] = self.vis_refiner.last_e_bimanual.detach()
            if self.kin_refiner.last_e_phase is not None:
                output['e_phase_kin'] = self.kin_refiner.last_e_phase.detach()
            if self.sem_refiner.last_e_phase is not None:
                output['e_phase_sem'] = self.sem_refiner.last_e_phase.detach()
        return output

    @staticmethod
    def apply_proposal_recovery(
        refined_positions: torch.Tensor,
        refined_conf_logits: torch.Tensor,
        prop_pos: torch.Tensor,
        prop_logits: torch.Tensor,
        severe_vis_fail: torch.Tensor,
        vis_triggered_rows: torch.Tensor,
        proposal_recovery_min_dist: float,
        proposal_recovery_conf: float,
        candidate_conf_threshold: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply severe-vision fallback and proprioceptive proposal recovery.

        Args:
            refined_positions: Current boundary positions (B, Q).
            refined_conf_logits: Current confidence logits (B, Q).
            prop_pos: Standalone proprioceptive proposals (B, Q).
            prop_logits: Standalone proprioceptive confidence logits (B, Q).
            severe_vis_fail: Boolean mask (B,) for severe visual degradation.
            vis_triggered_rows: Boolean mask (B,) where vis specialist ran.
            proposal_recovery_min_dist: Minimum normalized distance to inject.
            proposal_recovery_conf: Minimum standalone confidence to inject.
            candidate_conf_threshold: Inactive query confidence threshold.

        Returns:
            Updated ``(refined_positions, refined_conf_logits)``.
        """
        pos_out = refined_positions.clone()
        logits_out = refined_conf_logits.clone()
        if severe_vis_fail.any():
            pos_out = torch.where(
                severe_vis_fail.unsqueeze(1), prop_pos, pos_out
            )
            logits_out = torch.where(
                severe_vis_fail.unsqueeze(1), prop_logits, logits_out
            )

        mod_vis_rows = torch.nonzero(
            vis_triggered_rows & (~severe_vis_fail), as_tuple=False
        ).squeeze(-1)
        if len(mod_vis_rows) > 0:
            prop_confs = torch.sigmoid(prop_logits)
            ref_confs_now = torch.sigmoid(logits_out)
            for row_i in mod_vis_rows.tolist():
                p_conf = prop_confs[row_i]
                high_idx = torch.nonzero(
                    p_conf >= proposal_recovery_conf, as_tuple=False
                ).squeeze(-1)
                if len(high_idx) == 0:
                    continue
                order = torch.argsort(p_conf[high_idx], descending=True)
                high_idx = high_idx[order]
                for j in high_idx.tolist():
                    inactive = torch.nonzero(
                        ref_confs_now[row_i] < candidate_conf_threshold,
                        as_tuple=False,
                    ).squeeze(-1)
                    if len(inactive) == 0:
                        break
                    active = torch.nonzero(
                        ref_confs_now[row_i] > 0.35, as_tuple=False
                    ).squeeze(-1)
                    if len(active) > 0:
                        d_min = torch.abs(
                            prop_pos[row_i, j] - pos_out[row_i, active]
                        ).min()
                        if float(d_min.item()) <= proposal_recovery_min_dist:
                            continue
                    slot = int(inactive[0].item())
                    pos_out[row_i, slot] = prop_pos[row_i, j]
                    logits_out[row_i, slot] = prop_logits[row_i, j]
                    ref_confs_now[row_i, slot] = p_conf[j]
        return pos_out, logits_out

    def _augment_eef_batch(self, proprio_30hz: torch.Tensor) -> torch.Tensor:
        """Apply arm-order symmetry swap and single-arm dropout on 30D EEF."""
        out = proprio_30hz.clone()
        batch_size = out.shape[0]
        device = out.device
        swap_mask = torch.rand(batch_size, device=device) < 0.5
        if swap_mask.any():
            arm0 = out[swap_mask, :, :13].clone()
            arm1 = out[swap_mask, :, 13:26].clone()
            out[swap_mask, :, :13] = arm1
            out[swap_mask, :, 13:26] = arm0
        if self.config.single_arm_drop_prob > 0.0:
            drop_mask = (
                torch.rand(batch_size, device=device)
                < self.config.single_arm_drop_prob
            )
            if drop_mask.any():
                # Zero secondary arm and inter-arm rate to simulate 1-arm robot.
                out[drop_mask, :, 13:26] = 0.0
                out[drop_mask, :, 29] = 0.0
        return out


class DiagnoseRepairCriterion(nn.Module):
    """Multi-task loss for Stage-1 diagnosis and Stage-2 specialist repair."""

    def __init__(
        self,
        position_weight: float = 5.12,
        confidence_weight: float = 2.06,
        eos_coef_stage1: float = 0.093,
        eos_coef_stage2: float = 0.45,
        matcher_cost_position: float = 9.45,
        matcher_cost_confidence: float = 2.70,
        laplace_weight: float = 0.35,
        temp_rank_weight: float = 0.50,
        matched_temp_rank_weight: float = 0.50,
        temp_reliability_alpha: float = 5.0,
        reliability_weight: float = 0.50,
        contrastive_weight: float = 0.15,
        vis_aux_weight: float = 0.25,
        specialist_aux_weight: float = 0.25,
        proprio_standalone_weight: float = 0.50,
        delta_reg_weight: float = 0.02,
        contrastive_temperature: float = 0.15,
    ):
        super().__init__()
        self.position_weight = position_weight
        self.confidence_weight = confidence_weight
        self.eos_coef_stage1 = eos_coef_stage1
        self.eos_coef_stage2 = eos_coef_stage2
        self.laplace_weight = laplace_weight
        self.temp_rank_weight = temp_rank_weight
        self.matched_temp_rank_weight = matched_temp_rank_weight
        self.temp_reliability_alpha = temp_reliability_alpha
        self.reliability_weight = reliability_weight
        self.contrastive_weight = contrastive_weight
        self.vis_aux_weight = vis_aux_weight
        self.specialist_aux_weight = specialist_aux_weight
        self.proprio_standalone_weight = proprio_standalone_weight
        self.delta_reg_weight = delta_reg_weight
        self.contrastive_temperature = contrastive_temperature

        self.matcher = HungarianMatcher(
            cost_position=matcher_cost_position,
            cost_confidence=matcher_cost_confidence,
        )

    def _compute_set_losses(
        self,
        pred_positions: torch.Tensor,
        pred_conf_logits: torch.Tensor,
        pred_confidences: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        eos_coef: float,
        indices: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]
    ]:
        """Compute Hungarian-matched L1 position loss and weighted BCE loss."""
        if indices is None:
            indices = self.matcher(
                {
                    'pred_positions': pred_positions,
                    'pred_confidences': pred_confidences,
                },
                targets,
            )

        matched_pred: List[torch.Tensor] = []
        matched_gt: List[torch.Tensor] = []
        for batch_i, (q_idx, t_idx) in enumerate(indices):
            if len(q_idx) > 0:
                matched_pred.append(pred_positions[batch_i, q_idx])
                matched_gt.append(targets[batch_i]['positions'][t_idx])

        if matched_pred:
            loss_pos = F.l1_loss(
                torch.cat(matched_pred), torch.cat(matched_gt), reduction='mean'
            )
        else:
            loss_pos = pred_positions.sum() * 0.0

        conf_targets = torch.zeros_like(pred_conf_logits)
        conf_weights = torch.full_like(pred_conf_logits, eos_coef)
        for batch_i, (q_idx, _) in enumerate(indices):
            if len(q_idx) > 0:
                conf_targets[batch_i, q_idx] = 1.0
                conf_weights[batch_i, q_idx] = 1.0

        bce = F.binary_cross_entropy_with_logits(
            pred_conf_logits, conf_targets, reduction='none'
        )
        loss_conf = (bce * conf_weights).sum() / conf_weights.sum().clamp(
            min=1.0
        )
        return loss_pos, loss_conf, indices

    def compute_stage1_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        dense_labels: torch.Tensor,
        vis_corrupt_mask: torch.Tensor,
        kin_corrupt_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute Stage-1 DETR + Laplace NLL + self-supervised 4D loss."""
        pred_pos = outputs['pred_positions']
        pred_logits = outputs['pred_conf_logits']
        pred_conf = outputs['pred_confidences']
        pred_log_scale = outputs['pred_log_scale']
        pred_scale = outputs['pred_scale']
        batch_size, num_queries = pred_pos.shape
        device = pred_pos.device

        loss_pos, loss_conf, indices = self._compute_set_losses(
            pred_pos,
            pred_logits,
            pred_conf,
            targets,
            eos_coef=self.eos_coef_stage1,
        )

        matched_mask = torch.zeros(
            (batch_size, num_queries), dtype=torch.bool, device=device
        )
        cal_mask = torch.zeros(
            (batch_size, num_queries), dtype=torch.bool, device=device
        )
        pos_errors = torch.zeros(
            (batch_size, num_queries), dtype=torch.float32, device=device
        )
        for batch_i, (q_idx, t_idx) in enumerate(indices):
            gt_pos = targets[batch_i]['positions'].float()
            if len(q_idx) > 0:
                matched_mask[batch_i, q_idx] = True
                cal_mask[batch_i, q_idx] = True
                err = torch.abs(
                    pred_pos[batch_i, q_idx].detach().float() - gt_pos[t_idx]
                )
                pos_errors[batch_i, q_idx] = err
            if len(gt_pos) > 0:
                unmatched_active = (~matched_mask[batch_i]) & (
                    pred_conf[batch_i].detach() > 0.20
                )
                if unmatched_active.any():
                    u_idx = torch.nonzero(
                        unmatched_active, as_tuple=False
                    ).squeeze(-1)
                    dists = torch.abs(
                        pred_pos[batch_i, u_idx].detach().float().unsqueeze(1)
                        - gt_pos.unsqueeze(0)
                    )
                    nearest_err = dists.min(dim=1).values.clamp(max=0.5)
                    pos_errors[batch_i, u_idx] = nearest_err
                    cal_mask[batch_i, u_idx] = True

        if cal_mask.any():
            err_cal = pos_errors[cal_mask]
            scale_cal = pred_scale[cal_mask].float().clamp(min=1e-3)
            log_s_cal = pred_log_scale[cal_mask].float()
            r_temp_cal = outputs['r_temp'][cal_mask].float()
            loss_laplace = (
                (err_cal / scale_cal + log_s_cal).mean()
                + F.smooth_l1_loss(scale_cal, err_cal, beta=0.05)
            )

            target_r = torch.exp(
                -self.temp_reliability_alpha * err_cal
            ).clamp(1e-4, 1.0 - 1e-4)
            loss_r_cal = F.smooth_l1_loss(r_temp_cal, target_r, beta=0.05)

            # Pairwise ordinal calibration: larger error => strictly lower R_temp
            if len(err_cal) > 256:
                perm = torch.randperm(len(err_cal), device=device)[:256]
                e_sub = err_cal[perm]
                r_sub = r_temp_cal[perm]
                tr_sub = target_r[perm]
            else:
                e_sub = err_cal
                r_sub = r_temp_cal
                tr_sub = target_r
            de = e_sub.unsqueeze(1) - e_sub.unsqueeze(0)
            valid_pairs = de > 0.015
            if valid_pairs.any():
                dr = r_sub.unsqueeze(1) - r_sub.unsqueeze(0)
                margin = 0.5 * (tr_sub.unsqueeze(0) - tr_sub.unsqueeze(1))
                loss_rank = F.relu(dr + margin)[valid_pairs].mean()
            else:
                loss_rank = r_temp_cal.sum() * 0.0

            # Explicit matched-only ordinal ranking to calibrate fine-grained
            # error ordering strictly among positive matched boundaries.
            if matched_mask.any():
                err_m = pos_errors[matched_mask]
                r_m = outputs['r_temp'][matched_mask].float()
                tr_m = torch.exp(
                    -self.temp_reliability_alpha * err_m
                ).clamp(1e-4, 1.0 - 1e-4)
                if len(err_m) > 192:
                    perm_m = torch.randperm(len(err_m), device=device)[:192]
                    err_m, r_m, tr_m = err_m[perm_m], r_m[perm_m], tr_m[perm_m]
                de_m = err_m.unsqueeze(1) - err_m.unsqueeze(0)
                valid_m = de_m > 0.01
                if valid_m.any():
                    dr_m = r_m.unsqueeze(1) - r_m.unsqueeze(0)
                    margin_m = 0.5 * (tr_m.unsqueeze(0) - tr_m.unsqueeze(1))
                    loss_rank_matched = F.relu(dr_m + margin_m)[valid_m].mean()
                else:
                    loss_rank_matched = r_temp_cal.sum() * 0.0
            else:
                loss_rank_matched = r_temp_cal.sum() * 0.0

            loss_temp_rank = (
                loss_r_cal
                + loss_rank
                + self.matched_temp_rank_weight * loss_rank_matched
            )
        else:
            loss_laplace = pred_log_scale.sum() * 0.0
            loss_temp_rank = pred_log_scale.sum() * 0.0

        clean_vis = ~vis_corrupt_mask
        vis_aux_targets = (dense_labels > 0.5).float()
        if clean_vis.any():
            loss_vis_aux = F.binary_cross_entropy_with_logits(
                outputs['vis_aux_logits'][clean_vis],
                vis_aux_targets[clean_vis],
            )
        else:
            loss_vis_aux = outputs['vis_aux_logits'].sum() * 0.0

        with torch.no_grad():
            vis_aux_prob = torch.sigmoid(outputs['vis_aux_logits'])
            vis_err_per_sample = torch.abs(
                vis_aux_prob - vis_aux_targets
            ).mean(dim=1)
            vis_clean_score = (1.0 - 2.0 * vis_err_per_sample).clamp(0.25, 1.0)
            y_vis = torch.where(
                vis_corrupt_mask,
                torch.zeros_like(vis_clean_score),
                vis_clean_score,
            )
            y_vis = y_vis.unsqueeze(1).expand(-1, num_queries)

        loss_r_vis = F.binary_cross_entropy_with_logits(
            outputs['r_vis_logits'], y_vis
        )

        with torch.no_grad():
            false_pos = (~matched_mask) & (pred_conf.detach() > 0.35)
            kin_bad = kin_corrupt_mask.unsqueeze(1) | false_pos
            y_kin = (~kin_bad).float()

        loss_r_kin = F.binary_cross_entropy_with_logits(
            outputs['r_kin_logits'], y_kin
        )

        with torch.no_grad():
            accurate_match = matched_mask & (pos_errors <= (1.5 / 18.0))
            true_neg = (~matched_mask) & (pred_conf.detach() <= 0.35)
            clean_both = (~vis_corrupt_mask) & (~kin_corrupt_mask)
            y_sem = (
                (accurate_match | true_neg) & clean_both.unsqueeze(1)
            ).float()

        loss_r_sem = F.binary_cross_entropy_with_logits(
            outputs['r_sem_logits'], y_sem
        )

        clean_idx = torch.nonzero(clean_both, as_tuple=False).squeeze(-1)
        if len(clean_idx) >= 4:
            z_vis = outputs['z_vis'][clean_idx]
            z_kin = outputs['z_kin'][clean_idx]
            sim = (z_vis @ z_kin.T) / self.contrastive_temperature
            labels_c = torch.arange(len(clean_idx), device=device)
            loss_contrast = 0.5 * (
                F.cross_entropy(sim, labels_c)
                + F.cross_entropy(sim.T, labels_c)
            )
        else:
            loss_contrast = outputs['z_vis'].sum() * 0.0

        loss_rel = (loss_r_vis + loss_r_kin + loss_r_sem) / 3.0
        loss_total = (
            self.position_weight * loss_pos
            + self.confidence_weight * loss_conf
            + self.laplace_weight * loss_laplace
            + self.temp_rank_weight * loss_temp_rank
            + self.reliability_weight * loss_rel
            + self.contrastive_weight * loss_contrast
            + self.vis_aux_weight * loss_vis_aux
        )

        return {
            'loss_total': loss_total,
            'loss_position': loss_pos,
            'loss_confidence': loss_conf,
            'loss_laplace': loss_laplace,
            'loss_temp_rank': loss_temp_rank,
            'loss_reliability': loss_rel,
            'loss_contrastive': loss_contrast,
        }

    def compute_stage2_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        vis_corrupt_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute Stage-2 refined loss + per-specialist auxiliary losses."""
        loss_pos, loss_conf, _ = self._compute_set_losses(
            outputs['pred_positions'],
            outputs['pred_conf_logits'],
            outputs['pred_confidences'],
            targets,
            eos_coef=self.eos_coef_stage2,
        )

        aux_losses: List[torch.Tensor] = []
        clean_vis_idx: Optional[torch.Tensor] = None
        if vis_corrupt_mask is not None and (~vis_corrupt_mask).any():
            clean_vis_idx = torch.nonzero(
                ~vis_corrupt_mask, as_tuple=False
            ).squeeze(-1)
        for name in SPECIALIST_NAMES:
            sp = outputs['specialist_preds'][name]
            # Visual-reading specialists (kin/sem) should not be penalized for
            # corrupted dense visual frames during Stage-2 training.
            if name in ('kin', 'sem') and clean_vis_idx is not None:
                sub_targets = [targets[i] for i in clean_vis_idx.tolist()]
                sp_pos, sp_conf, _ = self._compute_set_losses(
                    sp['pred_positions'][clean_vis_idx],
                    sp['pred_conf_logits'][clean_vis_idx],
                    sp['pred_confidences'][clean_vis_idx],
                    sub_targets,
                    eos_coef=self.eos_coef_stage2,
                )
            else:
                sp_pos, sp_conf, _ = self._compute_set_losses(
                    sp['pred_positions'],
                    sp['pred_conf_logits'],
                    sp['pred_confidences'],
                    targets,
                    eos_coef=self.eos_coef_stage2,
                )
            aux_losses.append(
                self.position_weight * sp_pos + self.confidence_weight * sp_conf
            )
        loss_aux = sum(aux_losses) / len(aux_losses)

        prop_sp = outputs['proprio_standalone']
        prop_pos, prop_conf, _ = self._compute_set_losses(
            prop_sp['pred_positions'],
            prop_sp['pred_conf_logits'],
            prop_sp['pred_confidences'],
            targets,
            eos_coef=self.eos_coef_stage2,
        )
        loss_prop_standalone = (
            self.position_weight * prop_pos + self.confidence_weight * prop_conf
        )

        loss_reg = (
            outputs['delta_t_stack'].pow(2).mean()
            + 0.1 * outputs['delta_l_stack'].pow(2).mean()
        )

        loss_total = (
            self.position_weight * loss_pos
            + self.confidence_weight * loss_conf
            + self.specialist_aux_weight * loss_aux
            + self.proprio_standalone_weight * loss_prop_standalone
            + self.delta_reg_weight * loss_reg
        )
        return {
            'loss_total': loss_total,
            'loss_position': loss_pos,
            'loss_confidence': loss_conf,
            'loss_aux': loss_aux,
            'loss_prop_standalone': loss_prop_standalone,
            'loss_reg': loss_reg,
        }

    def compute_standalone_loss(
        self,
        pred_positions: torch.Tensor,
        pred_conf_logits: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute Hungarian-matched set loss for standalone proposals."""
        pos_loss, conf_loss, _ = self._compute_set_losses(
            pred_positions,
            pred_conf_logits,
            torch.sigmoid(pred_conf_logits),
            targets,
            eos_coef=self.eos_coef_stage2,
        )
        return (
            self.position_weight * pos_loss
            + self.confidence_weight * conf_loss
        )
