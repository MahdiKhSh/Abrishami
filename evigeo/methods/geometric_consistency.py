"""
Component 2: PGC — Patch-Seam & Chromatic-Geometric Hard Consistency (+ optional RelCutMix).

100% RGB self-contained (zero external pretrained depth models, zero unlabeled GT access):
  1. Attenuates synthetic 14x14 ViT CutMix seam band supervision artifacts
  2. Boosts teacher semantic boundaries co-located with physical RGB Sobel edges
  3. Applies bounded inverse-frequency hard focus on reliable tail-class pixels
  4. Optional `RelCutMix`: selects CutMix donor boxes rich in reliable boundaries/structures
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchGeometricConsistency(nn.Module):
    """Vectorized GPU geometric weighting and optional reliability-guided CutMix."""

    def __init__(self, nclass: int, cfg_pgc: Dict[str, Any]) -> None:
        super().__init__()
        self.nclass = int(nclass)
        self.enabled = bool(cfg_pgc.get("enabled", False))

        self.cutmix_seam_suppress = bool(cfg_pgc.get("cutmix_seam_suppress", True))
        self.seam_radius_px = int(cfg_pgc.get("seam_radius_px", 3))
        self.seam_suppress_alpha = float(cfg_pgc.get("seam_suppress_alpha", 0.75))

        self.chromatic_boundary_boost = bool(cfg_pgc.get("chromatic_boundary_boost", True))
        self.boundary_boost_lambda = float(cfg_pgc.get("boundary_boost_lambda", 0.5))
        self.grad_sigma = float(cfg_pgc.get("grad_sigma", 0.25))

        self.bounded_tail_focus = bool(cfg_pgc.get("bounded_tail_focus", True))
        self.tail_power = float(cfg_pgc.get("tail_power", 0.15))
        self.tail_max_mult = float(cfg_pgc.get("tail_max_mult", 1.5))
        self.normalize_weights = bool(cfg_pgc.get("normalize_weights", True))

        self.reliability_cutmix = bool(cfg_pgc.get("reliability_cutmix", False))
        self.rel_cutmix_candidates = int(cfg_pgc.get("rel_cutmix_candidates", 4))

        # Fixed 3x3 Sobel kernels registered as non-trainable buffers
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        sobel_y = sobel_x.t().contiguous()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer(
            "ema_class_freq",
            torch.full((self.nclass,), 1.0 / float(self.nclass), dtype=torch.float32),
        )

    @torch.no_grad()
    def compute_chromatic_edge_map(self, img_u_w: torch.Tensor) -> torch.Tensor:
        """Compute normalized multi-channel Sobel edge strength in [0, 1] on clean weak image."""
        x = img_u_w.detach().float()
        gx = F.conv2d(x, self.sobel_x, padding=1, groups=3)
        gy = F.conv2d(x, self.sobel_y, padding=1, groups=3)
        grad_mag = torch.sqrt((gx * gx + gy * gy).mean(dim=1) + 1e-8)
        return torch.tanh(grad_mag / max(1e-4, self.grad_sigma)).clamp(0.0, 1.0)

    @torch.no_grad()
    def compute_semantic_boundary_map(self, mask_w: torch.Tensor) -> torch.Tensor:
        """Identify 3x3 morphological semantic label transitions in teacher pseudo-mask."""
        m = mask_w.detach().float().unsqueeze(1)
        dil = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
        ero = -F.max_pool2d(-m, kernel_size=3, stride=1, padding=1)
        return dil.ne(ero).squeeze(1).float()

    @torch.no_grad()
    def compute_cutmix_seam_band(self, cutmix_box: torch.Tensor) -> torch.Tensor:
        """Compute morphological boundary band around synthetic CutMix rectangle."""
        r = max(1, self.seam_radius_px)
        b_float = cutmix_box.detach().float().unsqueeze(1)
        dil = F.max_pool2d(b_float, kernel_size=2 * r + 1, stride=1, padding=r)
        ero = -F.max_pool2d(-b_float, kernel_size=2 * r + 1, stride=1, padding=r)
        return (dil - ero).clamp(0.0, 1.0).squeeze(1)

    @torch.no_grad()
    def maybe_refine_cutmix_boxes(
        self,
        cutmix_box1: torch.Tensor,
        cutmix_box2: torch.Tensor,
        conf_w: torch.Tensor,
        vacuity_w: torch.Tensor,
        sem_bnd_w: torch.Tensor,
        ignore_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Optional Candidate G (`RelCutMix`): when an image in the batch already triggered CutMix
        (`box.sum() > 0`), select among `K` random candidate boxes in `.flip(0)` donor space the
        box maximizing `teacher_reliability * (1 + boundary_density)`. Uses ZERO ground truth!
        """
        if not (self.enabled and self.reliability_cutmix):
            return cutmix_box1, cutmix_box2

        donor_rel = ((conf_w * (1.0 - vacuity_w)) * ignore_mask.ne(255).float()).flip(0)
        donor_bnd = sem_bnd_w.flip(0)
        donor_score_map = donor_rel * (1.0 + donor_bnd)

        b, h, w = cutmix_box1.shape
        out_boxes = []
        for orig_box in (cutmix_box1, cutmix_box2):
            refined = orig_box.clone()
            for idx in range(b):
                if int(orig_box[idx].sum().item()) == 0:
                    continue
                best_score = -1.0
                best_mask = orig_box[idx]
                for _ in range(self.rel_cutmix_candidates):
                    area = np.random.uniform(0.02, 0.40) * h * w
                    ratio = np.random.uniform(0.3, 1.0 / 0.3)
                    cw = min(w, max(14, int(np.sqrt(area / ratio))))
                    ch = min(h, max(14, int(np.sqrt(area * ratio))))
                    x0 = int(np.random.randint(0, max(1, w - cw + 1)))
                    y0 = int(np.random.randint(0, max(1, h - ch + 1)))
                    score = float(donor_score_map[idx, y0 : y0 + ch, x0 : x0 + cw].mean().item())
                    if score > best_score:
                        best_score = score
                        cand = torch.zeros_like(orig_box[idx])
                        cand[y0 : y0 + ch, x0 : x0 + cw] = 1
                        best_mask = cand
                refined[idx] = best_mask
            out_boxes.append(refined)
        return out_boxes[0], out_boxes[1]

    @torch.no_grad()
    def update_teacher_class_freq(self, mask_w: torch.Tensor, ignore_mask: torch.Tensor) -> None:
        valid = ignore_mask.ne(255)
        total = int(valid.sum().item())
        if total <= 0:
            return
        counts = torch.bincount(mask_w[valid], minlength=self.nclass).float()
        freq = (counts / float(total)).clamp_min(1e-6)
        self.ema_class_freq.mul_(0.995).add_(freq * 0.005)

    @torch.no_grad()
    def modulate_weights(
        self,
        *,
        w1: torch.Tensor,
        w2: torch.Tensor,
        img_u_w: torch.Tensor,
        mask_w: torch.Tensor,
        ignore_mask: torch.Tensor,
        mask_cm1: torch.Tensor,
        mask_cm2: torch.Tensor,
        ign_cm1: torch.Tensor,
        ign_cm2: torch.Tensor,
        cutmix_box1: torch.Tensor,
        cutmix_box2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.enabled:
            return w1, w2

        self.update_teacher_class_freq(mask_w, ignore_mask)

        mod1 = torch.ones_like(w1)
        mod2 = torch.ones_like(w2)

        # 1. CutMix synthetic 14x14 patch-seam suppression
        if self.cutmix_seam_suppress:
            seam1 = self.compute_cutmix_seam_band(cutmix_box1)
            seam2 = self.compute_cutmix_seam_band(cutmix_box2)
            mod1 = mod1 * (1.0 - self.seam_suppress_alpha * seam1)
            mod2 = mod2 * (1.0 - self.seam_suppress_alpha * seam2)

        # 2. Chromatic-edge verified semantic boundary boost (CutMixed consistently!)
        if self.chromatic_boundary_boost:
            edge_w = self.compute_chromatic_edge_map(img_u_w)
            sbnd_w = self.compute_semantic_boundary_map(mask_w)
            verified_bnd_w = edge_w * sbnd_w

            vbnd_cm1 = verified_bnd_w.clone()
            vbnd_cm2 = verified_bnd_w.clone()
            vbnd_cm1[cutmix_box1 == 1] = verified_bnd_w.flip(0)[cutmix_box1 == 1]
            vbnd_cm2[cutmix_box2 == 1] = verified_bnd_w.flip(0)[cutmix_box2 == 1]

            mod1 = mod1 * (1.0 + self.boundary_boost_lambda * vbnd_cm1)
            mod2 = mod2 * (1.0 + self.boundary_boost_lambda * vbnd_cm2)

        # 3. Bounded inverse-frequency tail-class focusing (applied ONLY to already reliable pixels)
        if self.bounded_tail_focus:
            med_freq = torch.median(self.ema_class_freq).clamp_min(1e-6)
            cls_mult = torch.clamp(
                (self.ema_class_freq / med_freq).pow(-self.tail_power),
                min=1.0,
                max=self.tail_max_mult,
            )
            mod1 = mod1 * cls_mult[mask_cm1]
            mod2 = mod2 * cls_mult[mask_cm2]

        out1 = w1 * mod1 * ign_cm1.ne(255).float()
        out2 = w2 * mod2 * ign_cm2.ne(255).float()

        # 4. Scale-preserving normalization so global unsupervised gradient scale matches w1/w2
        if self.normalize_weights:
            for orig_w, mod_w in ((w1, out1), (w2, out2)):
                orig_sum = float(orig_w.sum().item())
                mod_sum = float(mod_w.sum().item())
                if orig_sum > 1e-6 and mod_sum > 1e-6:
                    mod_w.mul_(orig_sum / mod_sum)

        return out1, out2
