"""Temporal disentanglement primitives for Diagnose-then-Repair (DTR v4).

Addresses four sources of temporal entanglement in robotic trajectory
segmentation without requiring any extra supervision or dataset tuning:
  1. Time-Frequency Entanglement: 3-level fixed orthogonal 1D Haar DWT
     separates low-frequency skill trends from millisecond contact transients.
  2. Cross-Modal Phase Entanglement: bounded deformable temporal offset aligns
     visual state transitions with kinematic events and quantifies E_phase.
  3. Bimanual Asynchronous Entanglement: weight-shared per-arm TCN encoder
     models left/right arms symmetrically, computes asynchronous divergence
     E_bimanual, and unifies single-arm and dual-arm embodiments structurally.
  4. Context & Speed Bias Entanglement: synchronized time-warping (speed
     disentanglement) and physically smoothed kinematic-only counterfactual
     cross-task boundary stitching break memorization of task scripts.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleHaarDWT1d(nn.Module):
    """Fixed orthogonal 3-level 1D Haar discrete wavelet decomposition.

    Decomposes an input sequence (B, C, L) into a low-frequency trend stream
    (cA3) and a projected multi-scale high-frequency transient stream
    (cD1, cD2, cD3) aligned back to length L.
    """

    def __init__(self, channels: int, levels: int = 3):
        """Initialize fixed Haar filters and transient fusion projection."""
        super().__init__()
        self.channels = channels
        self.levels = levels
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        low = torch.tensor([inv_sqrt2, inv_sqrt2], dtype=torch.float32)
        high = torch.tensor([inv_sqrt2, -inv_sqrt2], dtype=torch.float32)
        self.register_buffer('low_filter', low.view(1, 1, 2))
        self.register_buffer('high_filter', high.view(1, 1, 2))

        self.transient_proj = nn.Sequential(
            nn.Conv1d(channels * levels, channels, kernel_size=1),
            nn.GroupNorm(min(8, channels), channels)
            if channels % min(8, channels) == 0
            else nn.Identity(),
            nn.GELU(),
        )
        self.fusion_gate = nn.Sequential(
            nn.Conv1d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decompose (B, C, L) into (fused, trend, transient) streams."""
        orig_len = x.shape[-1]
        c_dim = x.shape[1]
        low_w = self.low_filter.to(dtype=x.dtype, device=x.device).expand(
            c_dim, 1, 2
        )
        high_w = self.high_filter.to(dtype=x.dtype, device=x.device).expand(
            c_dim, 1, 2
        )

        approx = x
        details: List[torch.Tensor] = []
        for _ in range(self.levels):
            if approx.shape[-1] < 2:
                details.append(
                    torch.zeros(
                        x.shape[0],
                        c_dim,
                        orig_len,
                        device=x.device,
                        dtype=x.dtype,
                    )
                )
                continue
            if approx.shape[-1] % 2 == 1:
                approx_pad = F.pad(approx, (0, 1), mode='replicate')
            else:
                approx_pad = approx
            next_a = F.conv1d(approx_pad, low_w, stride=2, groups=c_dim)
            next_d = F.conv1d(approx_pad, high_w, stride=2, groups=c_dim)
            details.append(
                F.interpolate(
                    next_d, size=orig_len, mode='linear', align_corners=False
                )
            )
            approx = next_a

        trend = F.interpolate(
            approx, size=orig_len, mode='linear', align_corners=False
        )
        transient = self.transient_proj(torch.cat(details, dim=1))
        gate = self.fusion_gate(torch.cat([trend, transient], dim=1))
        fused = x + gate * transient + (1.0 - gate) * (trend - x) * 0.25
        return fused, trend, transient


class SharedBimanualTCNEncoder(nn.Module):
    """Weight-shared per-arm TCN encoder for structural 1-arm / 2-arm unification.

    Splits 30D embodiment-agnostic EEF features into left arm (13D), right arm
    (13D), and global coordination (4D). Encodes both arms with the exact same
    1D-TCN weights, masks inactive arms cleanly, computes asynchronous
    divergence E_bimanual, and fuses into a unified task-level sequence.
    """

    def __init__(self, hidden: int = 128, dropout: float = 0.15):
        """Initialize shared arm encoder, global stem, and fusion block."""
        super().__init__()
        self.hidden = hidden
        self.arm_dwt = MultiScaleHaarDWT1d(channels=13, levels=3)
        self.arm_stem = nn.Sequential(
            nn.Conv1d(13, hidden, kernel_size=7, stride=3, padding=3),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, stride=3, padding=2),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.arm_tcn1 = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
            nn.GroupNorm(8, hidden),
        )
        self.arm_tcn2 = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1),
            nn.GroupNorm(8, hidden),
        )

        self.global_stem = nn.Sequential(
            nn.Conv1d(4, hidden // 4, kernel_size=7, stride=3, padding=3),
            nn.GroupNorm(4, hidden // 4),
            nn.GELU(),
            nn.Conv1d(
                hidden // 4, hidden // 4, kernel_size=5, stride=3, padding=2
            ),
            nn.GroupNorm(4, hidden // 4),
            nn.GELU(),
        )
        self.arm_gate = nn.Sequential(
            nn.Conv1d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fuse_proj = nn.Sequential(
            nn.Conv1d(
                hidden * 2 + hidden // 4 + 1, hidden, kernel_size=1
            ),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )

    def _encode_arm(self, arm_seq: torch.Tensor) -> torch.Tensor:
        """Encode a single arm sequence (B, 13, T) -> (B, H, T')."""
        x, _, _ = self.arm_dwt(arm_seq)
        h = self.arm_stem(x)
        h = F.gelu(h + self.arm_tcn1(h))
        h = F.gelu(h + self.arm_tcn2(h))
        return h

    def forward(
        self, kin_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode 30D EEF sequence (B, 30, T) -> (fused_feat, e_bimanual).

        Returns:
            fused_feat: Task-level proprioceptive feature map (B, H, T').
            e_bimanual: Per-step bimanual asynchronous divergence (B, T').
        """
        arm_l = kin_seq[:, :13, :]
        arm_r = kin_seq[:, 13:26, :]
        glob = kin_seq[:, 26:30, :]

        # Active-arm masks from temporal variation (invariant to constant offsets).
        l_active = (arm_l.std(dim=-1).amax(dim=1) > 1e-4).to(kin_seq.dtype)
        r_active = (arm_r.std(dim=-1).amax(dim=1) > 1e-4).to(kin_seq.dtype)
        both_active = (l_active * r_active).view(-1, 1, 1)

        h_l = self._encode_arm(arm_l) * l_active.view(-1, 1, 1)
        h_r = self._encode_arm(arm_r) * r_active.view(-1, 1, 1)
        h_g = self.global_stem(glob)

        # Attention-gated symmetric aggregation across active arms.
        w_l = self.arm_gate(h_l) * l_active.view(-1, 1, 1)
        w_r = self.arm_gate(h_r) * r_active.view(-1, 1, 1)
        denom = (w_l + w_r).clamp(min=1e-4)
        h_agg = (w_l * h_l + w_r * h_r) / denom

        # Bimanual asynchronous divergence (zeroed cleanly for 1-arm robots).
        asym_diff = torch.abs(h_l - h_r) * both_active
        e_bimanual = (
            asym_diff.norm(dim=1, keepdim=True) / math.sqrt(self.hidden)
        )

        fused = self.fuse_proj(
            torch.cat([h_agg, asym_diff, h_g, e_bimanual], dim=1)
        )
        return fused, e_bimanual.squeeze(1)


def apply_synchronized_time_warp(
    proprio_30hz: torch.Tensor,
    dino_dense: torch.Tensor,
    pos_in: torch.Tensor,
    targets: List[Dict[str, torch.Tensor]],
    prob: float = 0.35,
    scale_range: Tuple[float, float] = (0.75, 1.35),
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    List[Dict[str, torch.Tensor]],
]:
    """Synchronously time-warp 30Hz kinematics, 2Hz vision, proposals, and GT.

    Breaks demonstrator speed bias without introducing visual jump-cut
    artifacts. Warps around the window center (0.5) by factor ``s``.
    """
    batch_size = proprio_30hz.shape[0]
    device = proprio_30hz.device
    prop_out = proprio_30hz.clone()
    dino_out = dino_dense.clone()
    pos_out = pos_in.clone()
    tgt_out: List[Dict[str, torch.Tensor]] = []

    warp_flags = torch.rand(batch_size, device=device) < prob
    lo, hi = scale_range
    t_prop = proprio_30hz.shape[1]
    t_dino = dino_dense.shape[1]

    grid_prop_base = torch.linspace(0.0, 1.0, t_prop, device=device)
    grid_dino_base = torch.linspace(0.0, 1.0, t_dino, device=device)

    for i in range(batch_size):
        tgt = targets[i]
        if not bool(warp_flags[i].item()):
            tgt_out.append(tgt)
            continue
        speed = float(
            lo + (hi - lo) * torch.rand(1, device=device).item()
        )
        # Output time u maps to source time: src = 0.5 + (u - 0.5) * speed.
        # A source boundary at p appears at u = 0.5 + (p - 0.5) / speed.
        src_prop = (0.5 + (grid_prop_base - 0.5) * speed).clamp(0.0, 1.0)
        src_dino = (0.5 + (grid_dino_base - 0.5) * speed).clamp(0.0, 1.0)

        g_p = torch.stack(
            [src_prop * 2.0 - 1.0, torch.zeros_like(src_prop)], dim=-1
        ).view(1, 1, t_prop, 2)
        p_sample = F.grid_sample(
            proprio_30hz[i].transpose(0, 1).unsqueeze(0).unsqueeze(2),
            g_p,
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        )
        prop_out[i] = p_sample.squeeze(0).squeeze(1).transpose(0, 1)

        g_d = torch.stack(
            [src_dino * 2.0 - 1.0, torch.zeros_like(src_dino)], dim=-1
        ).view(1, 1, t_dino, 2)
        d_sample = F.grid_sample(
            dino_dense[i].transpose(0, 1).unsqueeze(0).unsqueeze(2),
            g_d,
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        )
        dino_out[i] = d_sample.squeeze(0).squeeze(1).transpose(0, 1)

        pos_out[i] = (0.5 + (pos_in[i] - 0.5) / speed).clamp(0.0, 1.0)

        gt_pos = tgt['positions']
        if len(gt_pos) > 0:
            new_pos = 0.5 + (gt_pos - 0.5) / speed
            valid = (new_pos >= 0.02) & (new_pos <= 0.98)
            kept = new_pos[valid]
            tgt_out.append(
                {
                    'positions': kept,
                    'labels': torch.ones(
                        len(kept), dtype=torch.long, device=device
                    ),
                    'num_boundaries': int(len(kept)),
                }
            )
        else:
            tgt_out.append(tgt)

    return prop_out, dino_out, pos_out, tgt_out


def build_counterfactual_kinematic_stitch_batch(
    proprio_30hz: torch.Tensor,
    targets: List[Dict[str, torch.Tensor]],
    task_ids: Optional[List[int]] = None,
    max_stitched: int = 32,
    blend_half_frames: int = 3,
) -> Optional[Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]]:
    """Build physically smoothed cross-task stitched 30Hz EEF windows.

    Selects pairs (A, B) from different tasks that each contain a real
    boundary (t_A, t_B), takes the pre-boundary segment of A and post-boundary
    segment of B, and smoothly cross-fades across +-3 frames (0.1s) in
    coordinate-invariant EEF kinematic space. Never creates visual jump-cuts.
    """
    batch_size, seq_len, _ = proprio_30hz.shape
    device = proprio_30hz.device
    valid_indices: List[Tuple[int, float]] = []
    for i, tgt in enumerate(targets):
        gt = tgt['positions']
        if len(gt) == 0:
            continue
        # Pick a boundary comfortably inside [0.22, 0.78].
        interior = gt[(gt >= 0.22) & (gt <= 0.78)]
        if len(interior) > 0:
            pick = float(interior[0].item())
            valid_indices.append((i, pick))

    if len(valid_indices) < 2:
        return None

    stitched_props: List[torch.Tensor] = []
    stitched_tgts: List[Dict[str, torch.Tensor]] = []
    perm = torch.randperm(len(valid_indices)).tolist()

    for p_idx in range(0, len(perm) - 1, 2):
        if len(stitched_props) >= max_stitched:
            break
        idx_a, t_a = valid_indices[perm[p_idx]]
        idx_b, t_b = valid_indices[perm[p_idx + 1]]
        if task_ids is not None and task_ids[idx_a] == task_ids[idx_b]:
            continue

        cut_a = int(round(t_a * (seq_len - 1)))
        cut_b = int(round(t_b * (seq_len - 1)))
        # Place stitched boundary at cut_a, taking pre-cut_a from A and
        # post-cut_b from B (shifted to start at cut_a).
        out_seq = proprio_30hz[idx_a].clone()
        rem_len = seq_len - cut_a
        avail_b = seq_len - cut_b
        copy_len = min(rem_len, avail_b)
        if copy_len < 15:
            continue
        out_seq[cut_a : cut_a + copy_len] = proprio_30hz[idx_b][
            cut_b : cut_b + copy_len
        ]
        if copy_len < rem_len:
            out_seq[cut_a + copy_len :] = out_seq[cut_a + copy_len - 1]

        # Short cosine cross-fade around stitch point to eliminate step artifact
        b_lo = max(0, cut_a - blend_half_frames)
        b_hi = min(seq_len, cut_a + blend_half_frames + 1)
        if b_hi - b_lo >= 2:
            alpha = torch.linspace(
                0.0, 1.0, b_hi - b_lo, device=device, dtype=out_seq.dtype
            ).unsqueeze(-1)
            seg_a = proprio_30hz[idx_a][b_lo:b_hi]
            b_start = max(0, cut_b - (cut_a - b_lo))
            b_end = min(seq_len, b_start + (b_hi - b_lo))
            if b_end - b_start == b_hi - b_lo:
                seg_b = proprio_30hz[idx_b][b_start:b_end]
                out_seq[b_lo:b_hi] = (1.0 - alpha) * seg_a + alpha * seg_b

        # Assemble physically consistent boundary labels
        gt_a = targets[idx_a]['positions']
        gt_b = targets[idx_b]['positions']
        kept_a = gt_a[gt_a < (t_a - 0.05)]
        shift = t_a - t_b
        shifted_b = gt_b[gt_b > (t_b + 0.05)] + shift
        shifted_b = shifted_b[(shifted_b > (t_a + 0.05)) & (shifted_b <= 0.97)]
        stitch_pt = torch.tensor([t_a], device=device, dtype=torch.float32)
        merged = torch.sort(torch.cat([kept_a, stitch_pt, shifted_b])).values

        stitched_props.append(out_seq)
        stitched_tgts.append(
            {
                'positions': merged,
                'labels': torch.ones(
                    len(merged), dtype=torch.long, device=device
                ),
                'num_boundaries': int(len(merged)),
            }
        )

    if not stitched_props:
        return None
    return torch.stack(stitched_props, dim=0), stitched_tgts
