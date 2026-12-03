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
     per-pixel CE guard (`max_ce_cap`) so suspected pseudo-label outliers are never amplified.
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
    ) -> None:
        super().__init__()
        self.nclass = int(nclass)
        self.ignore_index = int(ignore_index)
        self.min_pixels = int(min_pixels)
        self.smooth = float(smooth)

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

        union_all = prob_sum_all + gt_sum_all - inter_all
        iou_present = (inter_all[present] + self.smooth) / (union_all[present] + self.smooth)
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
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Combine standard global valid-pixel normalization with bounded OHEM-matched hard mining
    restricted strictly to double-verified pixels (`double_verified_mask == True` and
    `pixel_loss <= max_ce_cap`).

    Args:
        pixel_loss: (B, H, W) non-negative FP32 per-pixel consistency loss (hard or soft CE).
        weights: (B, H, W) FP32 reliability weights in [0, 1].
        valid_mask: (B, H, W) boolean non-ignore mask (`ign != 255`).
        double_verified_mask: (B, H, W) boolean mask of prototype-verified or GT-pasted pixels.
    """
    n_val = int(valid_mask.sum().item())
    if n_val == 0:
        zero = pixel_loss.float().sum() * 0.0
        return zero, {"loss_u_global": 0.0, "loss_u_hard": 0.0, "hard_kept_ratio": 0.0}

    weighted_map = pixel_loss.float() * weights.float() * valid_mask.float()
    loss_global = weighted_map.sum() / float(n_val)

    eff_blend = float(max(0.0, min(1.0, hard_blend)))
    if eff_blend <= 0.0:
        val_g = float(loss_global.detach().item())
        return loss_global, {"loss_u_global": val_g, "loss_u_hard": val_g, "hard_kept_ratio": 0.0}

    with torch.no_grad():
        det_loss = pixel_loss.detach().float()
        cand_mask = (
            valid_mask
            & double_verified_mask
            & weights.detach().gt(0.0)
            & det_loss.le(float(max_ce_cap))
        )
        n_cand = int(cand_mask.sum().item())

    if n_cand < 64:
        val_g = float(loss_global.detach().item())
        return loss_global, {"loss_u_global": val_g, "loss_u_hard": val_g, "hard_kept_ratio": 0.0}

    total_px = pixel_loss.numel()
    eff_min_kept = max(64, int(round(float(min_kept) * (float(total_px) / float(max(1, ref_pixels))))))

    with torch.no_grad():
        cand_scores = weighted_map.detach()[cand_mask]
        k_keep = min(n_cand, eff_min_kept)
        kth_val = float(torch.topk(cand_scores, k=k_keep, largest=True).values[-1].item())
        score_floor = min(float(hard_thresh_ce), kth_val)
        sel_in_cand = cand_scores.ge(score_floor)
        if int(sel_in_cand.sum().item()) == 0:
            sel_in_cand = torch.ones_like(cand_scores, dtype=torch.bool)

    cand_weighted = weighted_map[cand_mask]
    loss_hard = cand_weighted[sel_in_cand].mean()
    loss_combined = (1.0 - eff_blend) * loss_global + eff_blend * loss_hard

    return loss_combined, {
        "loss_u_global": float(loss_global.detach().item()),
        "loss_u_hard": float(loss_hard.detach().item()),
        "hard_kept_ratio": float(int(sel_in_cand.sum().item()) / float(n_val)),
    }
