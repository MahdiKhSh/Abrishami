"""Device-safe, BF16-safe, micro-batch-scaled Online Hard Example Mining (OHEM) loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


CITYSCAPES_CLASS_WEIGHTS = [
    0.8373, 0.9180, 0.8660, 1.0345, 1.0166, 0.9969, 0.9754, 1.0489,
    0.8786, 1.0023, 0.9539, 0.9843, 1.1116, 0.9037, 1.0865, 1.0955,
    1.0865, 1.1529, 1.0507,
]


class SafeProbOhemCrossEntropy2d(nn.Module):
    """
    Corrected OHEM Cross-Entropy Loss addressing AUDIT-HIGH-01 & AUDIT-MED-02:
      1. Explicitly upcasts logits to float32 before softmax/sorting/CE so BF16 autocast
         never quantizes hard-example ranking ties.
      2. Allocates index tensors directly on `pred.device` (zero CPU-to-GPU sync).
      3. Scales `min_kept` proportionally to `(B * H * W) / ref_pixels` when enabled so
         changing micro-batch size preserves the exact 15.70% hard-pixel fraction of
         upstream UniMatch V2 (`200000 / (2 * 798 * 798)`).
      4. Safely returns a zero gradient-connected scalar when all pixels are `ignore_index`.
    """

    def __init__(
        self,
        ignore_index: int = 255,
        reduction: str = "mean",
        thresh: float = 0.7,
        min_kept: int = 200000,
        down_ratio: int = 1,
        use_weight: bool = False,
        scale_min_kept_by_batch: bool = True,
        ref_pixels: int = 2 * 798 * 798,
    ) -> None:
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.reduction = reduction
        self.thresh = float(thresh)
        self.min_kept = int(min_kept)
        self.down_ratio = int(down_ratio)
        self.use_weight = bool(use_weight)
        self.scale_min_kept_by_batch = bool(scale_min_kept_by_batch)
        self.ref_pixels = int(ref_pixels)

        if self.use_weight:
            self.register_buffer("class_weight", torch.tensor(CITYSCAPES_CLASS_WEIGHTS, dtype=torch.float32))
        else:
            self.class_weight = None

    def _effective_min_kept(self, total_pixels: int) -> int:
        if not self.scale_min_kept_by_batch or self.ref_pixels <= 0:
            return self.min_kept
        if total_pixels == self.ref_pixels:
            return self.min_kept
        scaled = int(round(self.min_kept * (float(total_pixels) / float(self.ref_pixels))))
        return max(1, scaled)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_fp32 = pred.float()
        b, c, h, w = pred_fp32.shape
        flat_target = target.reshape(-1).long()
        valid_mask = flat_target.ne(self.ignore_index)
        num_valid = int(valid_mask.sum().item())

        if num_valid == 0:
            return pred_fp32.sum() * 0.0

        eff_min_kept = self._effective_min_kept(b * h * w)
        safe_target = flat_target.masked_fill(~valid_mask, 0)

        with torch.no_grad():
            if eff_min_kept < num_valid:
                prob = F.softmax(pred_fp32.detach(), dim=1).transpose(0, 1).reshape(c, -1)
                prob = prob.masked_fill(~valid_mask.unsqueeze(0), 1.0)
                pixel_indices = torch.arange( safe_target.numel(), device=pred.device, dtype=torch.long )
                mask_prob = prob[safe_target, pixel_indices]

                threshold = self.thresh
                if eff_min_kept > 0:
                    sorted_probs, _ = torch.sort(mask_prob)
                    threshold_idx = min(sorted_probs.numel(), eff_min_kept) - 1
                    dyn_thresh = float(sorted_probs[threshold_idx].item())
                    if dyn_thresh > threshold:
                        threshold = dyn_thresh
                    kept_mask = mask_prob.le(threshold) & valid_mask
                else:
                    kept_mask = valid_mask
            else:
                kept_mask = valid_mask

            if int(kept_mask.sum().item()) == 0:
                kept_mask = valid_mask

            pruned_target = safe_target.masked_fill(~kept_mask, self.ignore_index).reshape(b, h, w)

        return F.cross_entropy(
            pred_fp32,
            pruned_target,
            weight=self.class_weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
        )
