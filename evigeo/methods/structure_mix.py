"""
Component 2 (EviGeo-SSL v2): SGMix — Structure-Grounded Cross-Stream Rare &
Small-Object Mixing.

Directly breaks the scarce-label confirmation-bias trap (`19` labeled images in pilot,
`186` in full `1/16`) without touching any unlabeled ground truth or external models:
  - Extracts exact 1-pixel ground-truth semantic masks of small/thin safety-critical
    objects (`pole, traffic light, traffic sign, person, rider, motorcycle, bicycle`)
    and rare/ambiguous tail classes (`wall, fence, terrain, truck, bus, train`) from
    the current micro-batch's PERMITTED labeled image `(img_x, mask_x)`.
  - Applies fast GPU-vectorized strong photometric + blur augmentation to the donor
    labeled image before compositing onto Stream 2 (`img_u_s2`), eliminating any
    photometric shortcut while exposing rare/small ground-truth silhouettes to all
    `279` / `2,789` diverse unlabeled street contexts AND Complementary Channel Dropout!
  - Leaves Stream 1 (`img_u_s1`) as pure unlabeled-to-unlabeled CutMix to maximize
    dual-stream perturbation diversity.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Union of Cityscapes Small/Thin [5,6,7,11,12,17,18] and Tail/Ambiguous [3,4,9,12,14,15,16,17]
DEFAULT_TARGET_CLASSES: Tuple[int, ...] = (3, 4, 5, 6, 7, 9, 11, 12, 14, 15, 16, 17, 18)


def _build_gaussian_5x5_kernel() -> torch.Tensor:
    coords = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32)
    g1d = torch.exp(-0.5 * (coords / 1.15) ** 2)
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, 5, 5).repeat(3, 1, 1, 1)


class StructureGroundedMix(nn.Module):
    """GPU-vectorized inverse-frequency ClassMix of permitted labeled structures onto `img_u_s2`."""

    def __init__(self, nclass: int, cfg_sgmix: Dict[str, Any]) -> None:
        super().__init__()
        self.nclass = int(nclass)
        self.enabled = bool(cfg_sgmix.get("enabled", False))
        self.mix_prob = float(cfg_sgmix.get("mix_prob", 0.65))
        self.max_classes_per_sample = int(cfg_sgmix.get("max_classes_per_sample", 4))
        self.min_class_pixels = int(cfg_sgmix.get("min_class_pixels", 64))
        self.max_paste_fraction = float(cfg_sgmix.get("max_paste_fraction", 0.38))
        self.freq_power = float(cfg_sgmix.get("freq_power", 0.5))
        self.photometric_match = bool(cfg_sgmix.get("photometric_match", True))

        target_cls: Sequence[int] = cfg_sgmix.get("target_classes", DEFAULT_TARGET_CLASSES)
        valid_targets = [int(c) for c in target_cls if 0 <= int(c) < self.nclass]
        target_mask = torch.zeros((self.nclass,), dtype=torch.bool)
        for c in valid_targets:
            target_mask[c] = True

        self.register_buffer("target_class_mask", target_mask)
        self.register_buffer(
            "ema_class_freq",
            torch.full((self.nclass,), 1.0 / float(self.nclass), dtype=torch.float32),
        )
        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer("gauss_5x5", _build_gaussian_5x5_kernel())

    @torch.no_grad()
    def update_class_frequencies(self, mask_w: torch.Tensor, ignore_mask: torch.Tensor) -> None:
        if not self.enabled:
            return
        valid = ignore_mask.ne(255) & mask_w.ge(0) & mask_w.lt(self.nclass)
        total = int(valid.sum().item())
        if total <= 0:
            return
        counts = torch.bincount(mask_w[valid], minlength=self.nclass).float()
        freq = (counts / float(total)).clamp_min(1e-6)
        self.ema_class_freq.mul_(0.99).add_(freq * 0.01)

    @torch.no_grad()
    def _apply_strong_photometric_gpu(self, img_norm: torch.Tensor) -> torch.Tensor:
        """Apply fast GPU strong ColorJitter + Grayscale + Blur matching `train_u` strong stream."""
        b = img_norm.shape[0]
        device = img_norm.device
        rgb = (img_norm.detach().float() * self.img_std + self.img_mean).clamp(0.0, 1.0)

        do_jitter = (torch.rand((b, 1, 1, 1), device=device) < 0.8).float()
        # Brightness in [0.6, 1.4]
        b_fac = 1.0 + do_jitter * (torch.empty((b, 1, 1, 1), device=device).uniform_(-0.4, 0.4))
        rgb = (rgb * b_fac).clamp(0.0, 1.0)

        # Contrast in [0.6, 1.4]
        c_fac = 1.0 + do_jitter * (torch.empty((b, 1, 1, 1), device=device).uniform_(-0.4, 0.4))
        spatial_mean = rgb.mean(dim=(1, 2, 3), keepdim=True)
        rgb = ((rgb - spatial_mean) * c_fac + spatial_mean).clamp(0.0, 1.0)

        # Saturation in [0.5, 1.5] & RandomGrayscale (p=0.2)
        gray = 0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]
        s_fac = 1.0 + do_jitter * (torch.empty((b, 1, 1, 1), device=device).uniform_(-0.5, 0.5))
        is_gray = torch.rand((b, 1, 1, 1), device=device) < 0.2
        s_fac = torch.where(is_gray, torch.zeros_like(s_fac), s_fac)
        rgb = ((rgb - gray) * s_fac + gray).clamp(0.0, 1.0)

        # Random 5x5 Gaussian Blur (p=0.5)
        do_blur = torch.rand((b, 1, 1, 1), device=device) < 0.5
        if bool(do_blur.any().item()):
            padded = F.pad(rgb, (2, 2, 2, 2), mode="reflect")
            blurred = F.conv2d(padded, self.gauss_5x5, groups=3)
            rgb = torch.where(do_blur, blurred, rgb)

        return ((rgb - self.img_mean) / self.img_std).to(dtype=img_norm.dtype)

    @torch.no_grad()
    def maybe_mix_stream2(
        self,
        *,
        img_x: torch.Tensor,
        mask_x: torch.Tensor,
        img_u_s2: torch.Tensor,
        mask_cm2: torch.Tensor,
        ign_cm2: torch.Tensor,
        mask_w: torch.Tensor,
        ignore_mask: torch.Tensor,
        ignore_index: int = 255,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """
        Optionally composite rare/small ground-truth object masks from `(img_x, mask_x)`
        onto `(img_u_s2, mask_cm2, ign_cm2)`.

        Returns:
            `(img_u_s2_out, mask_cm2_out, ign_cm2_out, gt_paste_mask2, paste_pixel_ratio)`
        """
        bsz, _, h, w = img_u_s2.shape
        gt_paste_mask2 = torch.zeros((bsz, h, w), dtype=torch.bool, device=img_u_s2.device)
        if not self.enabled or bsz == 0 or img_x.shape[0] != bsz or img_x.shape[-2:] != (h, w):
            return img_u_s2, mask_cm2, ign_cm2, gt_paste_mask2, 0.0

        self.update_class_frequencies(mask_w, ignore_mask)

        total_px = h * w
        max_px = int(self.max_paste_fraction * total_px)
        inv_priority = (self.ema_class_freq.clamp_min(1e-5)).pow(-self.freq_power)

        any_selected = False
        for b_idx in range(bsz):
            if float(torch.rand((), device=img_u_s2.device).item()) >= self.mix_prob:
                continue

            m_x = mask_x[b_idx]
            valid_x = m_x.ne(ignore_index) & m_x.ge(0) & m_x.lt(self.nclass)
            if int(valid_x.sum().item()) < self.min_class_pixels:
                continue

            counts = torch.bincount(m_x[valid_x], minlength=self.nclass)
            eligible = (
                self.target_class_mask
                & counts.ge(self.min_class_pixels)
                & counts.le(int(0.45 * total_px))
            )
            cand_cls = torch.nonzero(eligible, as_tuple=False).squeeze(-1)
            if cand_cls.numel() == 0:
                continue

            # Sample candidate classes without replacement prioritized by inverse frequency
            n_pick = min(int(cand_cls.numel()), self.max_classes_per_sample)
            probs = inv_priority[cand_cls]
            probs = probs / probs.sum().clamp_min(1e-8)
            sampled_rel = torch.multinomial(probs, num_samples=n_pick, replacement=False)
            chosen_classes = cand_cls[sampled_rel]

            sample_paste = torch.zeros((h, w), dtype=torch.bool, device=img_u_s2.device)
            acc_px = 0
            for c_id in chosen_classes.tolist():
                c_px = int(counts[c_id].item())
                if acc_px > 0 and (acc_px + c_px) > max_px:
                    continue
                sample_paste |= m_x.eq(c_id)
                acc_px += c_px
                if acc_px >= max_px:
                    break

            if acc_px >= self.min_class_pixels:
                gt_paste_mask2[b_idx] = sample_paste
                any_selected = True

        if not any_selected:
            return img_u_s2, mask_cm2, ign_cm2, gt_paste_mask2, 0.0

        donor_img = self._apply_strong_photometric_gpu(img_x) if self.photometric_match else img_x.detach()
        paste_3c = gt_paste_mask2.unsqueeze(1).expand_as(img_u_s2)

        img_u_s2_out = torch.where(paste_3c, donor_img, img_u_s2)
        mask_cm2_out = torch.where(gt_paste_mask2, mask_x, mask_cm2)
        ign_cm2_out = torch.where(gt_paste_mask2, torch.zeros_like(ign_cm2), ign_cm2)
        paste_ratio = float(gt_paste_mask2.sum().item() / float(bsz * total_px))
        return img_u_s2_out, mask_cm2_out, ign_cm2_out, gt_paste_mask2, paste_ratio
