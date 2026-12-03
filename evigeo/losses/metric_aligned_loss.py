"""
Component 4 (EviGeo-SSL v2): MAB-Loss — Metric-Aligned mIoU (Soft-Jaccard) &
Double-Verified Hard-Pixel Unsupervised Consistency.

Resolves two structural optimization bottlenecks on Cityscapes:
  1. Pixel-CE vs. Class-mIoU Metric Mismatch: `PresentClassSoftIoULoss` directly optimizes
     the non-decomposable class-balanced Jaccard index across all present classes (giving
     small/thin classes like `pole`, `traffic light`, `rider`, `traffic sign` equal class-level
     gradient share while penalizing both false positives and false negatives).
  2. Supervised-OHEM vs. Unsupervised-Global Denominator Asymmetry: Upstream Cityscapes uses
     OHEM (`min_kept=200000`, top 15.7% hardest pixels) on `loss_x` (`~0.35`) while averaging
     `loss_u` over 100% of pixels (`~0.02`, 85%+ trivial road/sky interiors). Our
     `compute_double_verified_unsup_loss` mines informative hard boundary/small-object pixels
     strictly within the double-verified (classifier + unit-prototype) safe set with an upper
     per-pixel CE guard (`max_ce_cap`) and index-based Top-K quota filling so neither outlier
     pseudo-label errors nor BF16 tie plateaus corrupt hard mining.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PresentClassSoftIoULoss(nn.Module):
    """
    Memory-efficient FP32 differentiable Soft-IoU (Jaccard) loss computed via `scatter_add`
    over classes with at least `min_pixels` valid ground-truth pixels in the batch.
    """

    def __init__(
        self,
        nclass: int = 19,
        ignore_index: int = 255,
        min_pixels: int = 32,
        smooth: float = 1.0,
        min_union_pixels: float = 0.0,
    ) -> None:
        super().__init__()
        self.nclass = int(nclass)
        self.ignore_index = int(ignore_index)
        self.min_pixels = int(min_pixels)
        self.smooth = float(smooth)
        self.min_union_pixels = float(min_union_pixels)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_fp32 = pred.float()
        k = int(pred_fp32.shape[1])
        valid = target.ne(self.ignore_index) & target.ge(0) & target.lt(k)
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return pred_fp32.sum() * 0.0

        probs = F.softmax(pred_fp32, dim=1)
        probs_v = probs.permute(0, 2, 3, 1)[valid]  # (N_val, K)
        target_v = target[valid].long()             # (N_val,)

        counts = torch.bincount(target_v, minlength=k)
        present = counts >= self.min_pixels
        if not bool(present.any().item()):
            present = counts > 0
            if not bool(present.any().item()):
                return pred_fp32.sum() * 0.0

        prob_sum_all = probs_v.sum(dim=0)  # (K,)
        target_prob = probs_v.gather(1, target_v.unsqueeze(1)).squeeze(1)  # (N_val,)
        zeros_k = torch.zeros(k, dtype=torch.float32, device=pred.device)
        inter_all = torch.scatter_add(zeros_k, 0, target_v, target_prob)   # (K,)
        gt_sum_all = counts.to(dtype=torch.float32)                        # (K,)

        # Guard `(prob_sum_all - inter_all)` >= 0 against parallel FP32 reduction rounding
        fp_sum_all = (prob_sum_all - inter_all).clamp_min(0.0)
        union_all = fp_sum_all + gt_sum_all
        if self.min_union_pixels > 0.0:
            denom_present = union_all[present].clamp_min(self.min_union_pixels) + self.smooth
        else:
            denom_present = union_all[present] + self.smooth
        iou_present = (inter_all[present] + self.smooth) / denom_present
        return (1.0 - iou_present).mean()


def compute_double_verified_unsup_loss(
    pixel_loss: torch.Tensor,
    weights: torch.Tensor,
    valid_mask: torch.Tensor,
    double_verified_mask: torch.Tensor,
    *,
    hard_blend: float = 0.30,
    hard_thresh_ce: float = 0.3567,
    min_kept: int = 200000,
    ref_pixels: int = 2 * 798 * 798,
    max_ce_cap: float = 3.5,
    log_damp_global_ce: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Combine standard global valid-pixel normalization with bounded OHEM-matched hard mining
    restricted strictly to double-verified pixels (`double_verified_mask == True` and
    `pixel_loss <= max_ce_cap`).

    Selection & Normalization Rules:
      - All double-verified candidate pixels with unweighted `pixel_loss >= hard_thresh_ce`
        (`-ln(0.70) = 0.3567`) and `pixel_loss <= max_ce_cap` are genuinely hard.
      - If `n_hard >= k_keep` (`k_keep = min(n_cand, eff_min_kept)`), keep ALL `n_hard`
        pixels above `hard_thresh_ce` (never sweeping sub-threshold pixels).
      - If `n_hard < k_keep`, select ALL `n_hard` pixels plus the exact `(k_keep - n_hard)`
        highest-loss remaining candidates via index-based `torch.topk` with deterministic
        spatially uniform tie-breaking (preventing equal-value/BF16 tie plateaus from
        inflating the kept set beyond `k_keep` or biasing ties toward top-row sky pixels).
      - Normalize `loss_hard` by `max(n_selected, eff_min_kept)`, which equals exact `.mean()`
        whenever `n_cand >= eff_min_kept` while preventing gradient spikes when `n_cand << eff_min_kept`
        during early Epoch-0 warmup steps.
    """
    n_val = int(valid_mask.sum().item())
    if n_val == 0:
        zero = pixel_loss.float().sum() * 0.0
        return zero, {"loss_u_global": 0.0, "loss_u_hard": 0.0, "hard_kept_ratio": 0.0}

    pl_fp32 = pixel_loss.float()
    if log_damp_global_ce:
        cap = float(max_ce_cap)
        # C^1 smooth logarithmic damping above `cap`: exact identity for `pl <= cap`,
        # bounded derivative `1 / (1 + pl - cap)` on sharp late-epoch boundary/paste outliers.
        pl_global = torch.where(pl_fp32 <= cap, pl_fp32, cap + torch.log1p((pl_fp32 - cap).clamp_min(0.0)))
    else:
        pl_global = pl_fp32

    w_valid = weights.float() * valid_mask.float()
    loss_global = (pl_global * w_valid).sum() / float(n_val)
    weighted_map = pl_fp32 * w_valid

    eff_blend = float(max(0.0, min(1.0, hard_blend)))
    if eff_blend <= 0.0:
        val_g = float(loss_global.detach().item())
        return loss_global, {"loss_u_global": val_g, "loss_u_hard": val_g, "hard_kept_ratio": 0.0}

    total_px = pixel_loss.numel()
    eff_min_kept = max(
        1,
        int(round(float(min_kept) * (float(total_px) / float(max(1, ref_pixels))))),
    )

    with torch.no_grad():
        det_loss = pixel_loss.detach().float()
        cand_mask = (
            valid_mask
            & double_verified_mask
            & weights.detach().gt(0.0)
            & det_loss.le(float(max_ce_cap))
        )
        n_cand = int(cand_mask.sum().item())

    if n_cand == 0:
        zero_hard = pixel_loss.float().sum() * 0.0
        loss_combined = (1.0 - eff_blend) * loss_global + eff_blend * zero_hard
        val_g = float(loss_global.detach().item())
        return loss_combined, {"loss_u_global": val_g, "loss_u_hard": 0.0, "hard_kept_ratio": 0.0}

    cand_weighted = weighted_map[cand_mask]
    with torch.no_grad():
        cand_det_loss = det_loss[cand_mask]
        hard_above = cand_det_loss.ge(float(hard_thresh_ce))
        n_hard = int(hard_above.sum().item())
        k_keep = min(n_cand, eff_min_kept)

        if n_hard >= k_keep:
            sel_indices = torch.nonzero(hard_above, as_tuple=False).squeeze(-1)
        else:
            idx_seq = torch.arange(n_cand, device=pixel_loss.device, dtype=torch.int64)
            tie_eps = (
                ((idx_seq * 2654435761) % n_cand).to(dtype=torch.float32) / float(n_cand)
            ) * 1.0e-6
            rank_key = cand_det_loss + 10.0 * hard_above.to(dtype=torch.float32) + tie_eps
            sel_indices = torch.topk(rank_key, k=k_keep, largest=True).indices

    n_selected = int(sel_indices.numel())
    hard_denom = float(max(n_selected, eff_min_kept))
    loss_hard = cand_weighted[sel_indices].sum() / hard_denom
    loss_combined = (1.0 - eff_blend) * loss_global + eff_blend * loss_hard

    return loss_combined, {
        "loss_u_global": float(loss_global.detach().item()),
        "loss_u_hard": float(loss_hard.detach().item()),
        "hard_kept_ratio": float(n_selected / float(n_val)),
    }
