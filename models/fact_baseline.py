"""FACT (CVPR 2024) baseline adapted for embodiment-agnostic boundary detection.

Implements the bidirectional Frame-Action Cross-Attention Temporal (FACT)
architecture (Lu & Elhamifar, CVPR 2024) on the exact same 2 Hz DINOv2 +
30 Hz EEF inputs and window-level evaluation protocol as RoboSegNet and DTR.

To stay strictly zero-leakage on unseen OOD tasks without a task-specific
action vocabulary, each window's ground-truth boundaries induce a task-agnostic
ordered segment transcript ``0, 1, ..., K-1`` aligned with learnable ordered
action queries via bidirectional Frame-to-Action and Action-to-Frame attention.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FACTConfig:
    """Configuration for the FACT boundary segmentation baseline."""

    dino_dim: int = 1024
    kinematic_dim: int = 30
    window_size: int = 30
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 4
    num_action_queries: int = 10
    num_output_queries: int = 12
    dropout: float = 0.1
    single_arm_drop_prob: float = 0.15


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed 1D sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 128) -> None:
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, seq_len: int) -> torch.Tensor:
        """Return positional encoding slice of shape (1, seq_len, d_model)."""
        return self.pe[:, :seq_len, :]


class ProprioFrameEncoder(nn.Module):
    """Downsample 30 Hz kinematic stream to match 2 Hz visual frame rate."""

    def __init__(
        self,
        kinematic_dim: int,
        d_model: int,
        target_frames: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.target_frames = target_frames
        self.conv = nn.Sequential(
            nn.Conv1d(kinematic_dim, d_model // 2, kernel_size=7, padding=3),
            nn.GroupNorm(8, d_model // 2),
            nn.GELU(),
            nn.Conv1d(
                d_model // 2, d_model, kernel_size=5, stride=3, padding=2
            ),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=5, padding=2),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, proprio_30hz: torch.Tensor) -> torch.Tensor:
        """Encode (B, T_p, C_k) -> (B, target_frames, d_model)."""
        x = proprio_30hz.transpose(1, 2)
        h = self.conv(x)
        if h.shape[-1] != self.target_frames:
            h = F.interpolate(
                h,
                size=self.target_frames,
                mode='linear',
                align_corners=False,
            )
        return self.proj(h.transpose(1, 2))


class FrameTemporalBlock(nn.Module):
    """Local multi-scale dilated temporal convolution block for frames."""

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.conv_d1 = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=1, dilation=1
        )
        self.conv_d2 = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=2, dilation=2
        )
        self.gate = nn.Conv1d(d_model * 2, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, frame_feat: torch.Tensor) -> torch.Tensor:
        """Refine frame sequence (B, T, D) with local multi-scale context."""
        x = self.norm(frame_feat).transpose(1, 2)
        h1 = F.gelu(self.conv_d1(x))
        h2 = F.gelu(self.conv_d2(x))
        out = self.gate(torch.cat([h1, h2], dim=1)).transpose(1, 2)
        return frame_feat + self.dropout(out)


class FACTBlock(nn.Module):
    """Bidirectional Frame-Action Cross-Attention block (CVPR 2024)."""

    def __init__(
        self, d_model: int, num_heads: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.norm_a_f2a = nn.LayerNorm(d_model)
        self.norm_f_f2a = nn.LayerNorm(d_model)
        self.f2a_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm_a_sa = nn.LayerNorm(d_model)
        self.action_sa = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm_a_ffn = nn.LayerNorm(d_model)
        self.action_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

        self.norm_f_a2f = nn.LayerNorm(d_model)
        self.norm_a_a2f = nn.LayerNorm(d_model)
        self.a2f_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm_f_ffn = nn.LayerNorm(d_model)
        self.frame_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.frame_temporal = FrameTemporalBlock(d_model, dropout=dropout)

    def forward(
        self,
        frame_feat: torch.Tensor,
        action_feat: torch.Tensor,
        frame_pos: torch.Tensor,
        action_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one bidirectional Frame <-> Action interaction layer.

        Args:
            frame_feat: Frame tokens (B, T, D).
            action_feat: Action transcript tokens (B, M, D).
            frame_pos: Frame positional encoding (1, T, D).
            action_pos: Action positional encoding (1, M, D).

        Returns:
            Tuple ``(updated_frame, updated_action, frame_action_logits)`` where
            ``frame_action_logits`` has shape ``(B, T, M)``.
        """
        a_q = self.norm_a_f2a(action_feat) + action_pos
        f_kv = self.norm_f_f2a(frame_feat) + frame_pos
        f2a_out, _ = self.f2a_attn(a_q, f_kv, self.norm_f_f2a(frame_feat))
        action_feat = action_feat + f2a_out

        a_sa = self.norm_a_sa(action_feat) + action_pos
        sa_out, _ = self.action_sa(a_sa, a_sa, self.norm_a_sa(action_feat))
        action_feat = action_feat + sa_out
        action_feat = action_feat + self.action_ffn(
            self.norm_a_ffn(action_feat)
        )

        f_q = self.norm_f_a2f(frame_feat) + frame_pos
        a_kv = self.norm_a_a2f(action_feat) + action_pos
        a2f_out, _ = self.a2f_attn(f_q, a_kv, self.norm_a_a2f(action_feat))
        frame_feat = frame_feat + a2f_out
        frame_feat = frame_feat + self.frame_ffn(self.norm_f_ffn(frame_feat))
        frame_feat = self.frame_temporal(frame_feat)

        scale = 1.0 / math.sqrt(frame_feat.shape[-1])
        fa_logits = (
            torch.bmm(
                self.norm_f_a2f(frame_feat),
                self.norm_a_a2f(action_feat).transpose(1, 2),
            )
            * scale
        )
        return frame_feat, action_feat, fa_logits


class FACTBoundarySegmenter(nn.Module):
    """FACT bidirectional Frame-Action model for robotic boundary detection."""

    def __init__(self, config: FACTConfig) -> None:
        super().__init__()
        self.config = config
        self.visual_proj = nn.Sequential(
            nn.LayerNorm(config.dino_dim),
            nn.Linear(config.dino_dim, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.d_model),
        )
        self.proprio_enc = ProprioFrameEncoder(
            kinematic_dim=config.kinematic_dim,
            d_model=config.d_model,
            target_frames=config.window_size,
            dropout=config.dropout,
        )
        self.fusion_proj = nn.Sequential(
            nn.LayerNorm(config.d_model * 2),
            nn.Linear(config.d_model * 2, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.frame_pos = SinusoidalPositionalEncoding(
            config.d_model, max_len=max(64, config.window_size + 4)
        )
        self.action_pos = SinusoidalPositionalEncoding(
            config.d_model, max_len=max(32, config.num_action_queries + 4)
        )
        self.action_queries = nn.Parameter(
            torch.randn(1, config.num_action_queries, config.d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                FACTBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.action_exist_head = nn.Linear(config.d_model, 1)

        # Boundary head fuses frame state, local frame delta, and action
        # transition magnitude ||P_a(t) - P_a(t-1)||_1.
        self.boundary_head = nn.Sequential(
            nn.LayerNorm(config.d_model * 2 + 2),
            nn.Linear(config.d_model * 2 + 2, config.d_model // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model // 2, 2),
        )

    def _augment_eef_batch(self, proprio_30hz: torch.Tensor) -> torch.Tensor:
        """Apply arm-order swap and single-arm dropout on 30D EEF stream."""
        if proprio_30hz.shape[-1] != 30:
            return proprio_30hz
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
                out[drop_mask, :, 13:26] = 0.0
                out[drop_mask, :, 29] = 0.0
        return out

    def forward(
        self,
        dino_dense: torch.Tensor,
        proprio_30hz: torch.Tensor,
    ) -> Dict[str, Any]:
        """Forward pass producing frame-action assignments and boundary curves.

        Args:
            dino_dense: Visual features (B, T, dino_dim).
            proprio_30hz: High-rate proprioception (B, T_p, kinematic_dim).

        Returns:
            Dictionary containing ``boundary_logits``, ``boundary_offsets``,
            ``frame_action_logits`` (list across layers), ``action_exist_logits``
            (list across layers), and ``action_transition_prob``.
        """
        if self.training:
            proprio_30hz = self._augment_eef_batch(proprio_30hz)

        batch_size, seq_len, _ = dino_dense.shape
        vis_feat = self.visual_proj(dino_dense)
        prop_feat = self.proprio_enc(proprio_30hz)
        if prop_feat.shape[1] != seq_len:
            prop_feat = F.interpolate(
                prop_feat.transpose(1, 2),
                size=seq_len,
                mode='linear',
                align_corners=False,
            ).transpose(1, 2)

        frame_feat = self.fusion_proj(torch.cat([vis_feat, prop_feat], dim=-1))
        action_feat = self.action_queries.expand(batch_size, -1, -1)
        f_pos = self.frame_pos(seq_len).to(
            device=frame_feat.device, dtype=frame_feat.dtype
        )
        a_pos = self.action_pos(self.config.num_action_queries).to(
            device=frame_feat.device, dtype=frame_feat.dtype
        )

        fa_logits_layers: List[torch.Tensor] = []
        exist_logits_layers: List[torch.Tensor] = []
        for block in self.blocks:
            frame_feat, action_feat, fa_logits = block(
                frame_feat, action_feat, f_pos, a_pos
            )
            fa_logits_layers.append(fa_logits)
            exist_logits_layers.append(
                self.action_exist_head(action_feat).squeeze(-1)
            )

        # Compute temporal contrast features from final frame states and
        # action assignment probability transitions.
        fa_probs = F.softmax(fa_logits_layers[-1], dim=-1)
        prev_probs = torch.cat([fa_probs[:, :1, :], fa_probs[:, :-1, :]], dim=1)
        next_probs = torch.cat([fa_probs[:, 1:, :], fa_probs[:, -1:, :]], dim=1)
        trans_prev = 0.5 * torch.abs(fa_probs - prev_probs).sum(
            dim=-1, keepdim=True
        )
        trans_next = 0.5 * torch.abs(next_probs - fa_probs).sum(
            dim=-1, keepdim=True
        )

        prev_feat = torch.cat(
            [frame_feat[:, :1, :], frame_feat[:, :-1, :]], dim=1
        )
        feat_delta = torch.abs(frame_feat - prev_feat)

        bnd_in = torch.cat(
            [frame_feat, feat_delta, trans_prev, trans_next], dim=-1
        )
        bnd_raw = self.boundary_head(bnd_in)
        boundary_logits = bnd_raw[..., 0]
        boundary_offsets = 0.5 * torch.tanh(bnd_raw[..., 1])

        return {
            'boundary_logits': boundary_logits,
            'boundary_offsets': boundary_offsets,
            'frame_action_logits': fa_logits_layers,
            'action_exist_logits': exist_logits_layers,
            'action_transition_prob': trans_prev.squeeze(-1),
        }

    @torch.no_grad()
    def decode_boundaries(
        self,
        outputs: Dict[str, Any],
        nms_kernel: int = 3,
    ) -> Dict[str, torch.Tensor]:
        """Decode frame-level FACT predictions into DETR-format boundary sets.

        Args:
            outputs: Output dictionary from ``forward``.
            nms_kernel: Odd 1D max-pooling kernel size for peak extraction.

        Returns:
            Dictionary with ``pred_positions`` and ``pred_confidences`` of shape
            ``(B, num_output_queries)`` compatible with ``compute_detr_metrics``.
        """
        bnd_prob = torch.sigmoid(outputs['boundary_logits'].float())
        offsets = outputs['boundary_offsets'].float()
        batch_size, seq_len = bnd_prob.shape
        device = bnd_prob.device
        num_q = self.config.num_output_queries

        pad = nms_kernel // 2
        pooled = F.max_pool1d(
            bnd_prob.unsqueeze(1),
            kernel_size=nms_kernel,
            stride=1,
            padding=pad,
        ).squeeze(1)
        is_peak = (bnd_prob >= pooled - 1e-7) & (bnd_prob > 0.05)

        pred_positions = torch.zeros(batch_size, num_q, device=device)
        pred_confidences = torch.zeros(batch_size, num_q, device=device)

        for b in range(batch_size):
            peak_idx = torch.nonzero(is_peak[b], as_tuple=False).squeeze(-1)
            if len(peak_idx) == 0:
                continue
            scores = bnd_prob[b, peak_idx]
            order = torch.argsort(scores, descending=True)[:num_q]
            chosen = peak_idx[order]
            chosen_scores = scores[order]
            refined_frames = (
                chosen.float() + offsets[b, chosen]
            ).clamp(0.0, float(seq_len - 1))
            norm_pos = refined_frames / float(seq_len)
            count = len(chosen)
            pred_positions[b, :count] = norm_pos
            pred_confidences[b, :count] = chosen_scores

        return {
            'pred_positions': pred_positions,
            'pred_confidences': pred_confidences,
        }


class FACTCriterion(nn.Module):
    """Multi-task training loss for FACT boundary and transcript alignment."""

    def __init__(
        self,
        num_action_queries: int = 10,
        window_size: int = 30,
        fa_ce_weight: float = 1.0,
        smooth_weight: float = 0.15,
        exist_weight: float = 0.5,
        boundary_weight: float = 2.0,
        offset_weight: float = 1.0,
        pos_weight: float = 6.0,
    ) -> None:
        super().__init__()
        self.num_action_queries = num_action_queries
        self.window_size = window_size
        self.fa_ce_weight = fa_ce_weight
        self.smooth_weight = smooth_weight
        self.exist_weight = exist_weight
        self.boundary_weight = boundary_weight
        self.offset_weight = offset_weight
        self.pos_weight = pos_weight

    def _build_targets(
        self,
        targets: List[Dict[str, torch.Tensor]],
        seq_len: int,
        device: torch.device,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """Construct ordered segment labels and dense boundary/offset targets."""
        batch_size = len(targets)
        seg_labels = torch.zeros(
            batch_size, seq_len, dtype=torch.long, device=device
        )
        exist_targets = torch.zeros(
            batch_size,
            self.num_action_queries,
            dtype=torch.float32,
            device=device,
        )
        bnd_targets = torch.zeros(
            batch_size, seq_len, dtype=torch.float32, device=device
        )
        offset_targets = torch.zeros(
            batch_size, seq_len, dtype=torch.float32, device=device
        )
        offset_mask = torch.zeros(
            batch_size, seq_len, dtype=torch.float32, device=device
        )

        frame_grid = torch.arange(seq_len, dtype=torch.float32, device=device)
        for b, tgt in enumerate(targets):
            gt_pos = tgt['positions'].to(device=device, dtype=torch.float32)
            if len(gt_pos) == 0:
                exist_targets[b, 0] = 1.0
                continue
            gt_frames = torch.sort(gt_pos * float(seq_len)).values
            # Assign each frame to its ordered segment index in [0, M-1].
            seg_idx = torch.bucketize(frame_grid, gt_frames, right=True)
            seg_idx = seg_idx.clamp(0, self.num_action_queries - 1)
            seg_labels[b] = seg_idx

            num_segs = min(len(gt_frames) + 1, self.num_action_queries)
            exist_targets[b, :num_segs] = 1.0

            # Soft Gaussian boundary heatmap (sigma = 0.8 frame) + exact offset.
            for gf in gt_frames:
                dist = frame_grid - gf
                gauss = torch.exp(-0.5 * (dist / 0.8) ** 2)
                bnd_targets[b] = torch.maximum(bnd_targets[b], gauss)
                nearest = int(torch.round(gf).clamp(0, seq_len - 1).item())
                offset_targets[b, nearest] = (gf - float(nearest)).clamp(
                    -0.5, 0.5
                )
                offset_mask[b, nearest] = 1.0

        return (
            seg_labels,
            exist_targets,
            bnd_targets,
            offset_targets,
            offset_mask,
        )

    def forward(
        self,
        outputs: Dict[str, Any],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Compute composite FACT loss across all deep-supervision layers."""
        bnd_logits = outputs['boundary_logits'].float()
        bnd_offsets = outputs['boundary_offsets'].float()
        batch_size, seq_len = bnd_logits.shape
        device = bnd_logits.device

        (
            seg_labels,
            exist_targets,
            bnd_targets,
            offset_targets,
            offset_mask,
        ) = self._build_targets(targets, seq_len, device)

        fa_layers = outputs['frame_action_logits']
        exist_layers = outputs['action_exist_logits']
        num_layers = len(fa_layers)

        loss_fa_ce = torch.zeros((), device=device)
        loss_smooth = torch.zeros((), device=device)
        loss_exist = torch.zeros((), device=device)
        for layer_idx, (fa_logits, ex_logits) in enumerate(
            zip(fa_layers, exist_layers)
        ):
            layer_w = 1.0 if layer_idx == num_layers - 1 else 0.4
            fa_f = fa_logits.float()
            ce = F.cross_entropy(
                fa_f.reshape(batch_size * seq_len, -1),
                seg_labels.reshape(batch_size * seq_len),
            )
            log_probs = F.log_softmax(fa_f, dim=-1)
            tmse = torch.clamp(
                log_probs[:, 1:, :] - log_probs[:, :-1, :].detach(),
                min=-4.0,
                max=4.0,
            )
            smooth = (tmse ** 2).mean()
            exist = F.binary_cross_entropy_with_logits(
                ex_logits.float(), exist_targets
            )
            loss_fa_ce = loss_fa_ce + layer_w * ce
            loss_smooth = loss_smooth + layer_w * smooth
            loss_exist = loss_exist + layer_w * exist

        # Weighted BCE on soft Gaussian boundary heatmap.
        pos_w = torch.tensor(self.pos_weight, device=device)
        loss_bnd = F.binary_cross_entropy_with_logits(
            bnd_logits, bnd_targets, pos_weight=pos_w
        )

        # Sub-frame offset regression at ground-truth boundary frames.
        if offset_mask.sum() > 0:
            loss_offset = (
                F.smooth_l1_loss(
                    bnd_offsets, offset_targets, reduction='none', beta=0.1
                )
                * offset_mask
            ).sum() / offset_mask.sum().clamp(min=1.0)
        else:
            loss_offset = torch.zeros((), device=device)

        total = (
            self.fa_ce_weight * loss_fa_ce
            + self.smooth_weight * loss_smooth
            + self.exist_weight * loss_exist
            + self.boundary_weight * loss_bnd
            + self.offset_weight * loss_offset
        )
        return {
            'total_loss': total,
            'loss_fa_ce': loss_fa_ce,
            'loss_smooth': loss_smooth,
            'loss_exist': loss_exist,
            'loss_boundary': loss_bnd,
            'loss_offset': loss_offset,
        }
