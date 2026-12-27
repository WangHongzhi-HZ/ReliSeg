"""FACT-backed Stage-1 Diagnose module for DTR-FACT (Backbone-Agnostic DTR).

Replaces the 56M FAST+DETR Stage-1 backbone with a ~11M bidirectional
Frame-Action Cross-Attention (FACT, CVPR 2024) backbone operating directly on
2 Hz DINOv2 + 30 Hz embodiment-agnostic EEF features, while preserving the
exact 4D reliability interface (R_temp, R_vis, R_kin, R_sem), unsupervised
epistemic OOD calibration, and query-slot outputs consumed by Stage-2
disentangled specialists.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fact_baseline import (
    FACTBlock,
    FACTCriterion,
    ProprioFrameEncoder,
    SinusoidalPositionalEncoding,
)
from models.temporal_disentangle import MultiScaleHaarDWT1d


class SharedBimanualFrameEncoder(nn.Module):
    """Weight-shared per-arm 30 Hz -> 2 Hz encoder for 1-arm / 2-arm EEF.

    Splits 30D embodiment-agnostic EEF features into left arm (13D), right arm
    (13D), and global coordination (4D), encodes both arms with identical
    weights + Haar DWT, masks inactive arms via temporal variance, and fuses
    active-arm features symmetrically into frame-rate embeddings.
    """

    def __init__(
        self,
        d_model: int,
        target_frames: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.target_frames = target_frames
        arm_hidden = max(64, d_model // 2)
        glob_hidden = max(32, d_model // 4)

        self.arm_dwt = MultiScaleHaarDWT1d(channels=13, levels=3)
        self.arm_conv = nn.Sequential(
            nn.Conv1d(13, arm_hidden, kernel_size=7, padding=3),
            nn.GroupNorm(8, arm_hidden),
            nn.GELU(),
            nn.Conv1d(arm_hidden, arm_hidden, kernel_size=5, stride=3, padding=2),
            nn.GroupNorm(8, arm_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(arm_hidden, arm_hidden, kernel_size=5, stride=5, padding=2),
            nn.GroupNorm(8, arm_hidden),
            nn.GELU(),
        )
        self.arm_gate = nn.Sequential(
            nn.Conv1d(arm_hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.global_conv = nn.Sequential(
            nn.Conv1d(4, glob_hidden, kernel_size=7, padding=3),
            nn.GroupNorm(4, glob_hidden),
            nn.GELU(),
            nn.Conv1d(
                glob_hidden, glob_hidden, kernel_size=5, stride=3, padding=2
            ),
            nn.GroupNorm(4, glob_hidden),
            nn.GELU(),
            nn.Conv1d(
                glob_hidden, glob_hidden, kernel_size=5, stride=5, padding=2
            ),
            nn.GroupNorm(4, glob_hidden),
            nn.GELU(),
        )
        fuse_in = arm_hidden * 2 + glob_hidden + 1
        self.fuse_conv = nn.Sequential(
            nn.Conv1d(fuse_in, d_model, kernel_size=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.proj = nn.Linear(d_model, d_model)

    def _encode_arm(self, arm_seq: torch.Tensor) -> torch.Tensor:
        """Encode single arm (B, 13, T_p) -> (B, arm_hidden, T')."""
        x, _, _ = self.arm_dwt(arm_seq)
        return self.arm_conv(x)

    def forward(self, proprio_30hz: torch.Tensor) -> torch.Tensor:
        """Encode 30D EEF (B, T_p, 30) -> (B, target_frames, d_model)."""
        kin = proprio_30hz.transpose(1, 2)
        arm_l = kin[:, :13, :]
        arm_r = kin[:, 13:26, :]
        glob = kin[:, 26:30, :].clone()

        # Active-arm masks from temporal std (invariant to constant offsets).
        l_active = (arm_l.std(dim=-1).amax(dim=1) > 1e-4).to(kin.dtype)
        r_active = (arm_r.std(dim=-1).amax(dim=1) > 1e-4).to(kin.dtype)
        both_active = (l_active * r_active).view(-1, 1, 1)

        # Mask dual-arm-only global channels (|v_L - v_R|, inter-EEF rate)
        # cleanly whenever only a single arm is active.
        glob[:, 2:4, :] = glob[:, 2:4, :] * both_active

        h_l = self._encode_arm(arm_l) * l_active.view(-1, 1, 1)
        h_r = self._encode_arm(arm_r) * r_active.view(-1, 1, 1)
        h_g = self.global_conv(glob)

        w_l = self.arm_gate(h_l) * l_active.view(-1, 1, 1)
        w_r = self.arm_gate(h_r) * r_active.view(-1, 1, 1)
        denom = (w_l + w_r).clamp(min=1e-4)
        h_agg = (w_l * h_l + w_r * h_r) / denom

        asym_diff = torch.abs(h_l - h_r) * both_active
        e_bimanual = asym_diff.norm(dim=1, keepdim=True) / math.sqrt(
            float(h_agg.shape[1])
        )
        h = self.fuse_conv(
            torch.cat([h_agg, asym_diff, h_g, e_bimanual], dim=1)
        )
        if h.shape[-1] != self.target_frames:
            h = F.interpolate(
                h,
                size=self.target_frames,
                mode='linear',
                align_corners=False,
            )
        return self.proj(h.transpose(1, 2))


def corrupt_proprio_30hz(
    proprio_30hz: torch.Tensor,
    prob: float = 0.5,
    force_all: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate kinematic teleop hesitation or sensor noise on 30 Hz EEF.

    Args:
        proprio_30hz: Normalized kinematic sequence (B, T_p, C_k).
        prob: Probability of corrupting each sample when ``force_all=False``.
        force_all: If True, corrupt every sample in the batch.

    Returns:
        Tuple ``(corrupted_proprio, corrupt_mask)`` where ``corrupt_mask`` is a
        boolean tensor of shape ``(B,)``.
    """
    batch_size, seq_len, _ = proprio_30hz.shape
    device = proprio_30hz.device
    out = proprio_30hz.clone()
    if force_all:
        mask = torch.ones(batch_size, dtype=torch.bool, device=device)
    else:
        mask = torch.rand(batch_size, device=device) < prob

    for b in torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist():
        mode = int(torch.randint(0, 3, (1,)).item())
        if mode == 0:
            # Teleop freeze / hesitation across a large contiguous span.
            span = max(seq_len // 2, 1)
            start = int(
                torch.randint(0, max(1, seq_len - span + 1), (1,)).item()
            )
            anchor = out[b, start : start + 1, :].clone()
            out[b, start : start + span, :] = anchor
        elif mode == 1:
            # Severe high-frequency sensor jitter / corruption.
            out[b] = out[b] + torch.randn_like(out[b]) * 2.0
        else:
            # Cross-sample kinematic mismatch (wrong motion for visual scene).
            donor = (b + 1) % batch_size
            if donor == b:
                out[b] = torch.flip(out[b], dims=[0])
            else:
                out[b] = proprio_30hz[donor].clone()
    return out, mask


class DiagnoseFACTStage1(nn.Module):
    """FACT Stage-1 boundary detector with 4D reliability & OOD diagnosis."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        d_model = int(config.d_model)
        num_heads = int(getattr(config, 'num_attention_heads', 8))
        num_layers = int(getattr(config, 'fact_num_layers', 4))
        num_action_queries = int(
            getattr(config, 'fact_num_action_queries', 10)
        )
        window_size = int(getattr(config, 'fact_window_size', 30))
        dropout = float(getattr(config, 'fact_dropout', 0.1))

        self.window_size = window_size
        self.num_action_queries = num_action_queries
        self.use_shared_bimanual = bool(
            getattr(config, 'fact_shared_bimanual', False)
        )
        self.use_raw_kin_stats = bool(
            getattr(config, 'fact_raw_kin_stats', False)
        )

        self.visual_proj = nn.Sequential(
            nn.LayerNorm(config.dino_dim),
            nn.Linear(config.dino_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        if self.use_shared_bimanual and int(config.kinematic_dim) == 30:
            self.proprio_enc: nn.Module = SharedBimanualFrameEncoder(
                d_model=d_model,
                target_frames=window_size,
                dropout=dropout,
            )
        else:
            self.proprio_enc = ProprioFrameEncoder(
                kinematic_dim=config.kinematic_dim,
                d_model=d_model,
                target_frames=window_size,
                dropout=dropout,
            )
        self.fusion_proj = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.frame_pos = SinusoidalPositionalEncoding(
            d_model, max_len=max(64, window_size + 4)
        )
        self.action_pos = SinusoidalPositionalEncoding(
            d_model, max_len=max(32, num_action_queries + 4)
        )
        self.action_queries = nn.Parameter(
            torch.randn(1, num_action_queries, d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                FACTBlock(
                    d_model=d_model, num_heads=num_heads, dropout=dropout
                )
                for _ in range(num_layers)
            ]
        )
        self.action_exist_head = nn.Linear(d_model, 1)

        # Frame-level boundary, sub-frame offset, and heteroscedastic scale.
        bnd_in_dim = d_model * 2 + 2
        self.boundary_head = nn.Sequential(
            nn.LayerNorm(bnd_in_dim),
            nn.Linear(bnd_in_dim, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 3),
        )

        # Cross-modal alignment projections for contrastive & OOD diagnosis.
        self.vis_align_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
        )
        self.prop_align_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
        )

        # 4D reliability heads (R_vis_aleat, R_kin, R_sem; R_temp from sigma).
        self.vis_rel_head = nn.Sequential(
            nn.LayerNorm(d_model * 2 + 2),
            nn.Linear(d_model * 2 + 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        kin_rel_in = d_model * 2 + (6 if self.use_raw_kin_stats else 2)
        self.kin_rel_head = nn.Sequential(
            nn.LayerNorm(kin_rel_in),
            nn.Linear(kin_rel_in, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.sem_rel_head = nn.Sequential(
            nn.LayerNorm(d_model + 2),
            nn.Linear(d_model + 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # Unsupervised epistemic OOD visual prototype statistics (fit on ID).
        num_proto = int(getattr(config, 'num_vis_prototypes', 32))
        self.register_buffer(
            'vis_prototypes', torch.zeros(num_proto, config.dino_dim)
        )
        self.register_buffer('ood_dist_mean', torch.tensor(0.0))
        self.register_buffer('ood_dist_std', torch.tensor(1.0))
        self.register_buffer('cross_cos_mean', torch.tensor(0.5))
        self.register_buffer('cross_cos_std', torch.tensor(0.2))
        self.register_buffer(
            'epistemic_calibrated', torch.tensor(False, dtype=torch.bool)
        )

    def fit_epistemic_stats(
        self,
        train_dino_means: torch.Tensor,
        val_dino_means: torch.Tensor,
        val_cross_cos: torch.Tensor,
        num_iters: int = 15,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Fit spherical DINO prototypes on ID train and ref stats on ID val."""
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

    def _augment_eef_batch(self, proprio_30hz: torch.Tensor) -> torch.Tensor:
        """Apply arm-order swap and single-arm dropout during training."""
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
        drop_prob = float(getattr(self.config, 'single_arm_drop_prob', 0.15))
        if drop_prob > 0.0:
            drop_mask = torch.rand(batch_size, device=device) < drop_prob
            if drop_mask.any():
                out[drop_mask, :, 13:26] = 0.0
                out[drop_mask, :, 29] = 0.0
        return out

    def forward(
        self,
        dino_dense: torch.Tensor,
        proprio_30hz: torch.Tensor,
        apply_eef_aug: bool = False,
    ) -> Dict[str, Any]:
        """Run FACT diagnosis and extract Q query slots with 4D reliability.

        Args:
            dino_dense: Visual features (B, T, dino_dim).
            proprio_30hz: High-rate proprioception (B, T_p, kinematic_dim).
            apply_eef_aug: If True (and in train mode), apply EEF arm aug.

        Returns:
            Dictionary matching ``DiagnoseBoundaryDETR`` outputs plus frame-
            level FACT tensors for Stage-1 supervision.
        """
        if self.training and apply_eef_aug:
            proprio_30hz = self._augment_eef_batch(proprio_30hz)

        batch_size, seq_len, _ = dino_dense.shape
        device = dino_dense.device
        num_q = int(self.config.num_boundary_queries)

        vis_feat = self.visual_proj(dino_dense)
        prop_feat = self.proprio_enc(proprio_30hz)
        if prop_feat.shape[1] != seq_len:
            prop_feat = F.interpolate(
                prop_feat.transpose(1, 2),
                size=seq_len,
                mode='linear',
                align_corners=False,
            ).transpose(1, 2)

        # Window-level cross-modal embeddings & cosine alignment.
        vis_emb = F.normalize(self.vis_align_proj(vis_feat.mean(dim=1)), dim=-1)
        prop_emb = F.normalize(
            self.prop_align_proj(prop_feat.mean(dim=1)), dim=-1
        )
        cross_cos = (vis_emb * prop_emb).sum(dim=-1)

        # Frame-level cross-modal cosine and visual feature energy.
        vis_f_emb = F.normalize(self.vis_align_proj(vis_feat), dim=-1)
        prop_f_emb = F.normalize(self.prop_align_proj(prop_feat), dim=-1)
        frame_cos = (vis_f_emb * prop_f_emb).sum(dim=-1, keepdim=True)
        vis_norm = (
            dino_dense.norm(dim=-1, keepdim=True)
            / math.sqrt(float(dino_dense.shape[-1]))
        )
        prop_norm = (
            prop_feat.norm(dim=-1, keepdim=True)
            / math.sqrt(float(prop_feat.shape[-1]))
        )

        frame_feat = self.fusion_proj(torch.cat([vis_feat, prop_feat], dim=-1))
        action_feat = self.action_queries.expand(batch_size, -1, -1)
        f_pos = self.frame_pos(seq_len).to(
            device=device, dtype=frame_feat.dtype
        )
        a_pos = self.action_pos(self.num_action_queries).to(
            device=device, dtype=frame_feat.dtype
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
        log_sigma_frame = bnd_raw[..., 2].clamp(-6.0, 0.5)

        # Frame-level reliability logits (aleatoric vis, kin, sem).
        r_vis_aleat_logits_f = self.vis_rel_head(
            torch.cat([frame_feat, vis_feat, frame_cos, vis_norm], dim=-1)
        ).squeeze(-1)
        if self.use_raw_kin_stats:
            p_t = proprio_30hz.float().transpose(1, 2)
            rms_t = p_t.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-8).sqrt()
            diff_t = torch.cat(
                [
                    torch.zeros_like(p_t[..., :1]),
                    (p_t[..., 1:] - p_t[..., :-1]).abs(),
                ],
                dim=-1,
            ).mean(dim=1, keepdim=True)
            raw_rms = (
                F.adaptive_avg_pool1d(rms_t, seq_len)
                .transpose(1, 2)
                .to(frame_feat.dtype)
            )
            raw_diff = (
                F.adaptive_avg_pool1d(diff_t, seq_len)
                .transpose(1, 2)
                .to(frame_feat.dtype)
            )
            p_sq = F.adaptive_avg_pool1d(p_t.pow(2), seq_len)
            p_mu = F.adaptive_avg_pool1d(p_t, seq_len)
            raw_std = (
                (p_sq - p_mu.pow(2))
                .clamp(min=0.0)
                .sqrt()
                .mean(dim=1, keepdim=True)
                .transpose(1, 2)
                .to(frame_feat.dtype)
            )
            win_cos = (
                cross_cos.view(batch_size, 1, 1)
                .expand(-1, seq_len, 1)
                .to(frame_feat.dtype)
            )
            kin_rel_in = torch.cat(
                [
                    frame_feat,
                    prop_feat,
                    frame_cos,
                    prop_norm,
                    raw_rms,
                    raw_diff,
                    raw_std,
                    win_cos,
                ],
                dim=-1,
            )
        else:
            kin_rel_in = torch.cat(
                [frame_feat, prop_feat, frame_cos, prop_norm], dim=-1
            )
        r_kin_logits_f = self.kin_rel_head(kin_rel_in).squeeze(-1)
        r_sem_logits_f = self.sem_rel_head(
            torch.cat(
                [frame_feat, boundary_logits.unsqueeze(-1), frame_cos], dim=-1
            )
        ).squeeze(-1)

        # Unsupervised epistemic OOD score from DINO prototypes + cross_cos.
        dino_win_mean = F.normalize(dino_dense.float().mean(dim=1), dim=-1)
        if bool(self.epistemic_calibrated.item()):
            proto_sim = (
                dino_win_mean @ self.vis_prototypes.float().T
            ).max(dim=-1).values
            vis_ood_dist = (1.0 - proto_sim).clamp(0.0, 2.0)
            z_ood = F.relu(
                (vis_ood_dist - self.ood_dist_mean)
                / self.ood_dist_std.clamp(min=1e-3)
                - 1.0
            )
            z_cc = F.relu(
                (self.cross_cos_mean - cross_cos.float())
                / self.cross_cos_std.clamp(min=1e-3)
                - 1.0
            )
            r_vis_epist_win = torch.exp(
                -float(self.config.epistemic_decay) * (z_ood + z_cc)
            ).clamp(0.05, 1.0)
        else:
            vis_ood_dist = torch.zeros(batch_size, device=device)
            r_vis_epist_win = torch.ones(batch_size, device=device)

        # Peak-based slot selection (1D NMS kernel=3 -> Q ordered slots).
        with torch.no_grad():
            bnd_prob_det = torch.sigmoid(boundary_logits.float())
            pooled = F.max_pool1d(
                bnd_prob_det.unsqueeze(1), kernel_size=3, stride=1, padding=1
            ).squeeze(1)
            is_peak = (bnd_prob_det >= pooled - 1e-7) & (bnd_prob_det > 0.05)
            # Score peaks above non-peaks so top-Q always picks true peaks first.
            rank_score = bnd_prob_det + is_peak.float() * 2.0
            chosen_idx = torch.topk(
                rank_score, k=min(num_q, seq_len), dim=-1
            ).indices
            slot_is_peak = torch.gather(is_peak, 1, chosen_idx)

        # Gather per-slot predictions and reliability tensors with grad intact.
        slot_logits_raw = torch.gather(boundary_logits, 1, chosen_idx)
        inactive_fill = torch.full_like(slot_logits_raw, -8.0)
        pred_conf_logits = torch.where(
            slot_is_peak, slot_logits_raw, inactive_fill
        )
        pred_confidences = torch.sigmoid(pred_conf_logits)

        slot_offsets = torch.gather(boundary_offsets, 1, chosen_idx)
        refined_frames = (
            chosen_idx.to(slot_offsets.dtype) + slot_offsets
        ).clamp(0.0, float(seq_len - 1))
        pred_positions = refined_frames / float(seq_len)

        idx_exp = chosen_idx.unsqueeze(-1).expand(-1, -1, frame_feat.shape[-1])
        decoded_queries = torch.gather(frame_feat, 1, idx_exp)

        log_sigma = torch.gather(log_sigma_frame, 1, chosen_idx)
        sigma = torch.exp(log_sigma)
        r_temp = torch.exp(
            -float(self.config.temp_reliability_alpha) * sigma
        ).clamp(0.0, 1.0)

        r_vis_aleat_logits = torch.gather(r_vis_aleat_logits_f, 1, chosen_idx)
        r_vis_aleat = torch.sigmoid(r_vis_aleat_logits)
        r_vis_epist = (
            r_vis_epist_win.unsqueeze(1)
            .expand(-1, num_q)
            .to(r_vis_aleat.dtype)
        )
        r_vis = (r_vis_aleat * r_vis_epist).clamp(0.0, 1.0)

        r_kin_logits = torch.gather(r_kin_logits_f, 1, chosen_idx)
        r_kin = torch.sigmoid(r_kin_logits)

        r_sem_logits = torch.gather(r_sem_logits_f, 1, chosen_idx)
        r_sem = torch.sigmoid(r_sem_logits)

        return {
            'pred_positions': pred_positions,
            'pred_conf_logits': pred_conf_logits,
            'pred_confidences': pred_confidences,
            'decoded_queries': decoded_queries,
            'log_sigma': log_sigma,
            'sigma': sigma,
            'r_temp': r_temp,
            'r_vis': r_vis,
            'r_vis_aleat': r_vis_aleat,
            'r_vis_aleat_logits': r_vis_aleat_logits,
            'r_vis_epist': r_vis_epist,
            'r_kin': r_kin,
            'r_kin_logits': r_kin_logits,
            'r_sem': r_sem,
            'r_sem_logits': r_sem_logits,
            'vis_embed': vis_emb,
            'prop_embed': prop_emb,
            'cross_cos': cross_cos,
            'vis_ood_dist': vis_ood_dist,
            # Frame-level FACT outputs for Stage-1 supervision.
            'boundary_logits': boundary_logits,
            'boundary_offsets': boundary_offsets,
            'log_sigma_frame': log_sigma_frame,
            'frame_action_logits': fa_logits_layers,
            'action_exist_logits': exist_logits_layers,
            'r_vis_aleat_logits_frame': r_vis_aleat_logits_f,
            'r_kin_logits_frame': r_kin_logits_f,
            'r_sem_logits_frame': r_sem_logits_f,
        }


class DiagnoseFACTCriterion(nn.Module):
    """Stage-1 loss for DiagnoseFACT: FACT segmentation + 4D reliability."""

    def __init__(
        self,
        num_action_queries: int = 10,
        window_size: int = 30,
        laplace_weight: float = 0.25,
        temp_rank_weight: float = 0.50,
        temp_reliability_alpha: float = 10.0,
        reliability_weight: float = 1.0,
        contrastive_weight: float = 0.20,
        contrastive_temperature: float = 0.10,
    ) -> None:
        super().__init__()
        self.fact_criterion = FACTCriterion(
            num_action_queries=num_action_queries,
            window_size=window_size,
        )
        self.window_size = window_size
        self.laplace_weight = laplace_weight
        self.temp_rank_weight = temp_rank_weight
        self.temp_reliability_alpha = temp_reliability_alpha
        self.reliability_weight = reliability_weight
        self.contrastive_weight = contrastive_weight
        self.contrastive_temperature = contrastive_temperature

    def _contrastive_loss(
        self, vis_emb: torch.Tensor, prop_emb: torch.Tensor
    ) -> torch.Tensor:
        """Symmetric InfoNCE aligning window visual and proprio embeddings."""
        bsz = vis_emb.shape[0]
        if bsz < 2:
            return torch.zeros((), device=vis_emb.device)
        logits = (
            torch.matmul(vis_emb.float(), prop_emb.float().T)
            / self.contrastive_temperature
        )
        labels = torch.arange(bsz, device=vis_emb.device)
        return 0.5 * (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.T, labels)
        )

    def compute_stage1_loss(
        self,
        outputs: Dict[str, Any],
        targets: List[Dict[str, torch.Tensor]],
        vis_corrupt_outputs: Optional[Dict[str, Any]] = None,
        vis_corrupt_mask: Optional[torch.Tensor] = None,
        kin_corrupt_outputs: Optional[Dict[str, Any]] = None,
        kin_corrupt_mask: Optional[torch.Tensor] = None,
        kin_corrupt_targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        kin_resilience_weight: float = 0.15,
    ) -> Dict[str, torch.Tensor]:
        """Compute FACT main loss + 4D reliability self-supervision."""
        fact_losses = self.fact_criterion(outputs, targets)
        device = fact_losses['total_loss'].device
        seq_len = outputs['boundary_logits'].shape[1]

        # 1) Heteroscedastic Laplace NLL & R_temp error ranking on slots.
        pred_pos = outputs['pred_positions'].float()
        pred_conf = outputs['pred_confidences'].float().detach()
        log_sigma = outputs['log_sigma'].float()
        sigma = torch.exp(log_sigma)
        r_temp = torch.exp(-self.temp_reliability_alpha * sigma).clamp(0.0, 1.0)

        lap_losses: List[torch.Tensor] = []
        cand_errs: List[torch.Tensor] = []
        cand_rtemp: List[torch.Tensor] = []
        sem_targets = torch.ones_like(outputs['r_sem_logits'].float())

        for b, tgt in enumerate(targets):
            gt_pos = tgt['positions'].to(device=device, dtype=torch.float32)
            cand_idx = torch.nonzero(pred_conf[b] > 0.05, as_tuple=False).squeeze(
                -1
            )
            if len(gt_pos) == 0:
                sem_targets[b, cand_idx] = 0.0
                continue
            if len(cand_idx) == 0:
                continue
            dists = torch.abs(
                pred_pos[b, cand_idx].unsqueeze(1) - gt_pos.unsqueeze(0)
            )
            min_err = dists.min(dim=1).values
            lap = (
                min_err.detach() / sigma[b, cand_idx].clamp(min=1e-4)
                + log_sigma[b, cand_idx]
            )
            lap_losses.append(lap.mean())
            cand_errs.append(min_err.detach())
            cand_rtemp.append(r_temp[b, cand_idx])
            # Semantic reliability target: 1 if within 2 frames (1s), else 0.
            good = (min_err.detach() <= (2.0 / float(seq_len))).float()
            sem_targets[b, cand_idx] = good

        loss_laplace = (
            torch.stack(lap_losses).mean()
            if lap_losses
            else torch.zeros((), device=device)
        )
        loss_temp_rank = torch.zeros((), device=device)
        if cand_errs:
            all_err = torch.cat(cand_errs, dim=0)
            all_rt = torch.cat(cand_rtemp, dim=0)
            if len(all_err) >= 4:
                # Sample pairs to enforce monotonic anti-correlation with error.
                n_e = len(all_err)
                perm = torch.randperm(n_e, device=device)
                err_diff = all_err - all_err[perm]
                rt_diff = all_rt - all_rt[perm]
                valid_pair = err_diff.abs() > (0.5 / float(seq_len))
                if valid_pair.any():
                    sign = torch.sign(err_diff[valid_pair])
                    loss_temp_rank = F.relu(
                        0.05 + sign * rt_diff[valid_pair]
                    ).mean()

        # 2) Semantic reliability supervision (clean slots).
        loss_sem = F.binary_cross_entropy_with_logits(
            outputs['r_sem_logits'].float(), sem_targets
        )

        # 3) Clean visual & kinematic reliability = 1.0.
        r_vis_clean_f = outputs['r_vis_aleat_logits_frame'].float()
        r_kin_clean_f = outputs['r_kin_logits_frame'].float()
        loss_vis_rel = F.binary_cross_entropy_with_logits(
            r_vis_clean_f, torch.ones_like(r_vis_clean_f)
        )
        loss_kin_rel = F.binary_cross_entropy_with_logits(
            r_kin_clean_f, torch.ones_like(r_kin_clean_f)
        )

        # 4) Synthetic visual degradation supervision (corrupted -> 0.0).
        if vis_corrupt_outputs is not None and vis_corrupt_mask is not None:
            vis_c_logits = vis_corrupt_outputs[
                'r_vis_aleat_logits_frame'
            ].float()
            vis_c_tgt = (
                (~vis_corrupt_mask)
                .float()
                .unsqueeze(1)
                .expand_as(vis_c_logits)
            )
            loss_vis_rel = 0.5 * (
                loss_vis_rel
                + F.binary_cross_entropy_with_logits(vis_c_logits, vis_c_tgt)
            )

        # 5) Synthetic kinematic degradation supervision (corrupted -> 0.0).
        loss_kin_resil = torch.zeros((), device=device)
        if kin_corrupt_outputs is not None and kin_corrupt_mask is not None:
            kin_c_logits = kin_corrupt_outputs['r_kin_logits_frame'].float()
            kin_c_tgt = (
                (~kin_corrupt_mask)
                .float()
                .unsqueeze(1)
                .expand_as(kin_c_logits)
            )
            loss_kin_rel = 0.5 * (
                loss_kin_rel
                + F.binary_cross_entropy_with_logits(kin_c_logits, kin_c_tgt)
            )
            if kin_corrupt_targets is not None and kin_resilience_weight > 0.0:
                loss_kin_resil = self.fact_criterion(
                    kin_corrupt_outputs, kin_corrupt_targets
                )['total_loss']

        loss_contrast = self._contrastive_loss(
            outputs['vis_embed'], outputs['prop_embed']
        )
        loss_rel = loss_vis_rel + loss_kin_rel + 0.5 * loss_sem

        total = (
            fact_losses['total_loss']
            + self.laplace_weight * loss_laplace
            + self.temp_rank_weight * loss_temp_rank
            + self.reliability_weight * loss_rel
            + self.contrastive_weight * loss_contrast
            + kin_resilience_weight * loss_kin_resil
        )
        return {
            'total_loss': total,
            'fact_loss': fact_losses['total_loss'],
            'loss_laplace': loss_laplace,
            'loss_temp_rank': loss_temp_rank,
            'loss_vis_rel': loss_vis_rel,
            'loss_kin_rel': loss_kin_rel,
            'loss_sem': loss_sem,
            'loss_contrast': loss_contrast,
        }
