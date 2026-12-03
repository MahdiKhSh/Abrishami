"""
Component 1 (EviGeo-SSL v2): DPR — Dual-Space Prototype Reliability, Recovery &
De-Biased Boundary Distillation.

Replaces EviGeo v1's detached Dirichlet vacuity gate (which suffered an unreachable
`vacuity <= 0.35` recovery threshold under `clamp(max=20)` and multiplied confident
weights below 1.0) with a calibration-free, parameter-free Dual-Space Oracle:

  1. Ground-Truth & Teacher Anchored Unit-Sphere Prototype Bank (`M` in R^{K x D}):
     Maintains L2-normalized class centroids in DPT's high-resolution (`456x456`)
     penultimate feature space (`path_1`), supervised on labeled crops via a spherical
     cosine margin loss (`loss_proto_x`) to prevent scarce-label decoder overfitting.
  2. Zero-Suppression Class-Adaptive Recovery:
     Preserves full baseline weight `1.0` on confident pixels (`conf >= tau_base`) while
     recovering boundary, thin-object (`pole`, `traffic light`, `sign`, `bicycle`), and
     tail-class (`rider`, `fence`, `wall`, `terrain`, `motorcycle`) pixels in
     `[tau_c, tau_base)` whenever unit-norm prototype geometry confirms the class, PLUS
     explicit soft supervision on prototype-rescued thin boundaries!
  3. De-Biased Soft-Target Boundary Refinement:
     Blends linear classifier probabilities with frequency-unbiased prototype probabilities
     and temperature sharpening (`T_sharp = 0.5`) selectively on boundary and recovered
     pixels to prevent majority-class (`building`/`road`) erosion of thin foregrounds.

Strictly zero access to unlabeled ground-truth annotations and zero inference overhead.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from evigeo.engine.stabilizer import safe_l2_normalize


def compute_morphological_boundary(mask: torch.Tensor) -> torch.Tensor:
    """Identify 3x3 semantic label transitions on a 2D integer pseudo-mask `(B, H, W)`."""
    m = mask.detach().float().unsqueeze(1)
    dil = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-m, kernel_size=3, stride=1, padding=1)
    return dil.ne(ero).squeeze(1)


class DualSpacePrototypeReliability(nn.Module):
    """
    Maintains unit-hypersphere class prototypes on DPT `path_1` features (`D = 128` for Base)
    and computes dual-space verified pixel weights + selective soft boundary distillation.
    """

    def __init__(
        self,
        nclass: int,
        feat_dim: int,
        cfg_dpr: Dict[str, Any],
        cfg_stab: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.nclass = int(nclass)
        self.feat_dim = int(feat_dim)
        self.enabled = bool(cfg_dpr.get("enabled", False))

        stab = cfg_stab or {}
        self.stab_enabled = bool(stab.get("enabled", False))
        self.norm_floor = float(stab.get("norm_floor", 0.35)) if self.stab_enabled else 0.0
        self.min_proto_valid_px = int(stab.get("min_proto_valid_px", 2048)) if self.stab_enabled else 1
        self.erode_ignore_border = bool(stab.get("erode_proto_ignore_border", True)) if self.stab_enabled else False

        self.proto_temp = float(cfg_dpr.get("proto_temp", 0.10))
        self.labeled_proto_momentum = float(cfg_dpr.get("labeled_proto_momentum", 0.98))
        self.teacher_proto_momentum = float(cfg_dpr.get("teacher_proto_momentum", 0.995))
        self.teacher_proto_conf_min = float(cfg_dpr.get("teacher_proto_conf_min", 0.97))
        self.min_labeled_px = int(cfg_dpr.get("min_labeled_px", 4))
        self.min_teacher_px = int(cfg_dpr.get("min_teacher_px", 16))
        self.sup_proto_weight = float(cfg_dpr.get("sup_proto_weight", 0.10))

        self.tau_base = float(cfg_dpr.get("tau_base", 0.95))
        self.tau_recover_base = float(cfg_dpr.get("tau_recover_base", 0.80))
        self.tau_min = float(cfg_dpr.get("tau_min", 0.68))
        self.class_gamma = float(cfg_dpr.get("class_gamma", 0.35))
        self.ema_class_momentum = float(cfg_dpr.get("ema_class_momentum", 0.99))
        self.min_recover_weight = float(cfg_dpr.get("min_recover_weight", 0.55))
        self.warmup_epochs = int(cfg_dpr.get("warmup_epochs", 2))

        self.contradiction_temper_epoch = int(cfg_dpr.get("contradiction_temper_epoch", 15))
        self.contradiction_proto_prob_max = float(cfg_dpr.get("contradiction_proto_prob_max", 0.15))
        self.contradiction_weight = float(cfg_dpr.get("contradiction_weight", 0.65))

        self.use_debiased_soft_targets = bool(cfg_dpr.get("use_debiased_soft_targets", True))
        self.proto_blend_beta = float(cfg_dpr.get("proto_blend_beta", 0.25))
        self.sharpen_temp = float(cfg_dpr.get("sharpen_temp", 0.50))
        self.proto_top2_min_prob = float(cfg_dpr.get("proto_top2_min_prob", 0.15))
        self.rescue_min_clf_prob = float(cfg_dpr.get("rescue_min_clf_prob", 0.25))
        self.rescue_min_fused_prob = float(cfg_dpr.get("rescue_min_fused_prob", 0.55))

        self.register_buffer(
            "prototypes",
            torch.zeros((self.nclass, self.feat_dim), dtype=torch.float32),
        )
        self.register_buffer(
            "proto_initialized",
            torch.zeros((self.nclass,), dtype=torch.bool),
        )
        self.register_buffer(
            "ema_class_conf",
            torch.full((self.nclass,), self.tau_base, dtype=torch.float32),
        )

    @torch.no_grad()
    def update_prototypes_from_labeled(
        self,
        feat_x: torch.Tensor,
        mask_x: torch.Tensor,
        ignore_index: int = 255,
    ) -> None:
        """Update unit-sphere prototypes from PERMITTED labeled crop features `(B, D, H_f, W_f)`."""
        if not self.enabled:
            return
        feat_norm = F.normalize(feat_x.detach().float(), p=2, dim=1, eps=1e-8)
        h_f, w_f = feat_norm.shape[-2:]
        mask_low = F.interpolate(
            mask_x.unsqueeze(1).float(),
            size=(h_f, w_f),
            mode="nearest",
        ).squeeze(1).long()

        # Identify 3x3 interior pure pixels at 456x456 when plentiful; fall back to all valid pixels for thin classes
        valid_low = mask_low.ne(ignore_index) & mask_low.ge(0) & mask_low.lt(self.nclass)
        if int(valid_low.sum().item()) == 0:
            return
        m_max = F.max_pool2d(
            torch.where(valid_low, mask_low, torch.full_like(mask_low, -1)).float().unsqueeze(1),
            kernel_size=3,
            stride=1,
            padding=1,
        ).squeeze(1)
        m_min = -F.max_pool2d(
            -torch.where(valid_low, mask_low, torch.full_like(mask_low, 1000)).float().unsqueeze(1),
            kernel_size=3,
            stride=1,
            padding=1,
        ).squeeze(1)
        pure_low = valid_low & m_max.eq(m_min)

        feat_flat = feat_norm.permute(0, 2, 3, 1).reshape(-1, self.feat_dim)
        mask_flat = mask_low.reshape(-1)
        pure_flat = pure_low.reshape(-1)

        for cls_idx in range(self.nclass):
            cls_pure = pure_flat & mask_flat.eq(cls_idx)
            if int(cls_pure.sum().item()) >= 16:
                sel = cls_pure
            else:
                sel = valid_low.reshape(-1) & mask_flat.eq(cls_idx)
            cnt = int(sel.sum().item())
            if cnt < self.min_labeled_px:
                continue

            raw_mean = feat_flat[sel].mean(dim=0)
            if float(raw_mean.norm(p=2).item()) < 1e-8:
                continue
            mean_vec = F.normalize(raw_mean, p=2, dim=0, eps=1e-8)
            if not bool(self.proto_initialized[cls_idx].item()):
                self.prototypes[cls_idx].copy_(mean_vec)
                self.proto_initialized[cls_idx] = True
            else:
                updated = F.normalize(
                    self.labeled_proto_momentum * self.prototypes[cls_idx]
                    + (1.0 - self.labeled_proto_momentum) * mean_vec,
                    p=2,
                    dim=0,
                    eps=1e-8,
                )
                self.prototypes[cls_idx].copy_(updated)

    @torch.no_grad()
    def update_prototypes_from_teacher(
        self,
        feat_w: torch.Tensor,
        mask_w: torch.Tensor,
        conf_w: torch.Tensor,
        ignore_mask: torch.Tensor,
    ) -> None:
        """Conservatively adapt initialized prototypes to high-certainty unlabeled teacher pixels."""
        if not self.enabled:
            return
        feat_norm = F.normalize(feat_w.detach().float(), p=2, dim=1, eps=1e-8)
        h_f, w_f = feat_norm.shape[-2:]

        reliable_px = conf_w.ge(self.teacher_proto_conf_min) & ignore_mask.ne(255)
        if int(reliable_px.sum().item()) == 0:
            return

        rel_low = F.interpolate(reliable_px.unsqueeze(1).float(), size=(h_f, w_f), mode="nearest").squeeze(1) > 0.5
        mask_low = F.interpolate(mask_w.unsqueeze(1).float(), size=(h_f, w_f), mode="nearest").squeeze(1).long()

        feat_flat = feat_norm.permute(0, 2, 3, 1).reshape(-1, self.feat_dim)
        rel_flat = rel_low.reshape(-1)
        mask_flat = mask_low.reshape(-1)

        for cls_idx in range(self.nclass):
            if not bool(self.proto_initialized[cls_idx].item()):
                continue
            sel = rel_flat & mask_flat.eq(cls_idx)
            if int(sel.sum().item()) < self.min_teacher_px:
                continue
            raw_mean = feat_flat[sel].mean(dim=0)
            if float(raw_mean.norm(p=2).item()) < 1e-8:
                continue
            mean_vec = F.normalize(raw_mean, p=2, dim=0, eps=1e-8)
            updated = F.normalize(
                self.teacher_proto_momentum * self.prototypes[cls_idx]
                + (1.0 - self.teacher_proto_momentum) * mean_vec,
                p=2,
                dim=0,
                eps=1e-8,
            )
            self.prototypes[cls_idx].copy_(updated)

    def compute_supervised_proto_loss(
        self,
        feat_x: torch.Tensor,
        mask_x: torch.Tensor,
        ignore_index: int = 255,
    ) -> torch.Tensor:
        """Spherical cosine cross-entropy structuring `path_1` features around `sg(prototypes)`."""
        if not self.enabled or self.sup_proto_weight <= 0.0:
            return feat_x.float().sum() * 0.0
        if int(self.proto_initialized.sum().item()) < 2:
            return feat_x.float().sum() * 0.0

        feat_norm = safe_l2_normalize(feat_x, dim=1, norm_floor=self.norm_floor, eps=1.0e-8)
        h_f, w_f = feat_norm.shape[-2:]
        mask_low = F.interpolate(
            mask_x.unsqueeze(1).float(),
            size=(h_f, w_f),
            mode="nearest",
        ).squeeze(1).long()

        valid_low = mask_low.ne(ignore_index) & mask_low.ge(0) & mask_low.lt(self.nclass)
        if self.erode_ignore_border:
            ign_border = (
                F.max_pool2d(
                    mask_low.eq(ignore_index).unsqueeze(1).float(),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ).squeeze(1)
                > 0.5
            )
            valid_low = valid_low & (~ign_border)
        safe_idx = mask_low.clamp(0, self.nclass - 1)
        has_proto = valid_low & self.proto_initialized[safe_idx]
        n_has_proto = int(has_proto.sum().item())
        if n_has_proto == 0:
            return feat_x.float().sum() * 0.0

        target_low = torch.where(has_proto, mask_low, torch.full_like(mask_low, ignore_index))
        cos_logits = torch.einsum("bdhw,kd->bkhw", feat_norm, self.prototypes.detach()) / max(1e-4, self.proto_temp)
        uninit_view = (~self.proto_initialized).view(1, self.nclass, 1, 1)
        cos_logits = cos_logits.masked_fill(uninit_view, -1.0e4)
        if self.stab_enabled and self.min_proto_valid_px > 1:
            ce_sum = F.cross_entropy(cos_logits, target_low, ignore_index=ignore_index, reduction="sum")
            return ce_sum / float(max(n_has_proto, self.min_proto_valid_px))
        return F.cross_entropy(cos_logits, target_low, ignore_index=ignore_index)

    @torch.no_grad()
    def get_class_recovery_thresholds(self) -> torch.Tensor:
        """Compute bounded class-relative recovery floor `tau_k in [tau_min, tau_base]`."""
        max_c = self.ema_class_conf.max().clamp_min(1e-6)
        rel = (self.ema_class_conf / max_c).clamp(0.0, 1.0) ** self.class_gamma
        return torch.clamp(self.tau_recover_base * rel, min=self.tau_min, max=self.tau_base)

    @torch.no_grad()
    def extract_teacher_signals(
        self,
        pred_u_w: torch.Tensor,
        feat_u_w: torch.Tensor,
        ignore_mask: torch.Tensor,
        epoch: int,
        update_stats: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute FP32 teacher confidence, prototype agreement (evaluated consistently wrt
        `mask_w` after boundary de-biasing), boundary rescue flags, and compact BF16 `q_w`.
        """
        out_h, out_w = pred_u_w.shape[-2:]
        prob_w = F.softmax(pred_u_w.detach().float(), dim=1)
        conf_raw_w, mask_raw_w = prob_w.max(dim=1)
        entropy_w = (
            -(prob_w * torch.log(prob_w.clamp_min(1e-8))).sum(dim=1) / math.log(float(self.nclass))
        ).clamp(0.0, 1.0)
        sem_bnd_w = compute_morphological_boundary(mask_raw_w)

        if update_stats and self.enabled:
            valid = ignore_mask.ne(255)
            if int(valid.sum().item()) > 0:
                valid_mask_w = mask_raw_w[valid]
                valid_conf_w = conf_raw_w[valid]
                for cls_idx in range(self.nclass):
                    cls_sel = valid_mask_w.eq(cls_idx)
                    if int(cls_sel.sum().item()) > 16:
                        cls_mean = valid_conf_w[cls_sel].mean()
                        self.ema_class_conf[cls_idx] = (
                            self.ema_class_momentum * self.ema_class_conf[cls_idx]
                            + (1.0 - self.ema_class_momentum) * cls_mean
                        )
            self.update_prototypes_from_teacher(feat_u_w, mask_raw_w, conf_raw_w, ignore_mask)

        n_init = int(self.proto_initialized.sum().item())
        if self.enabled and n_init >= 2:
            feat_norm = F.normalize(feat_u_w.detach().float(), p=2, dim=1, eps=1e-8)
            proto_logits_low = torch.einsum("bdhw,kd->bkhw", feat_norm, self.prototypes) / max(
                1e-4, self.proto_temp
            )
            uninit_view = (~self.proto_initialized).view(1, self.nclass, 1, 1)
            proto_logits_low = proto_logits_low.masked_fill(uninit_view, -1.0e4)
            proto_logits = F.interpolate(
                proto_logits_low,
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=True,
            )
            prob_proto_w = F.softmax(proto_logits, dim=1)
            proto_mask_w = prob_proto_w.argmax(dim=1)
            raw_cls_init = self.proto_initialized[mask_raw_w]

            if self.use_debiased_soft_targets:
                ramp = (
                    min(1.0, float(epoch + 1) / float(self.warmup_epochs + 1))
                    if self.warmup_epochs > 0 and epoch < self.warmup_epochs
                    else 1.0
                )
                eff_beta = self.proto_blend_beta * ramp
                blend_gate = raw_cls_init.unsqueeze(1).float() * eff_beta
                p_fused = (1.0 - blend_gate) * prob_w + blend_gate * prob_proto_w
                q_sharp = p_fused.clamp_min(1e-8).pow(1.0 / max(0.1, self.sharpen_temp))
                q_norm = q_sharp / q_sharp.sum(dim=1, keepdim=True).clamp_min(1e-8)

                refine_zone = sem_bnd_w | conf_raw_w.lt(self.tau_base)
                cand_mask_w = torch.where(refine_zone, p_fused.argmax(dim=1), mask_raw_w)

                # Accept class-flip (`cand_mask_w != mask_raw_w`) ONLY when unit-prototype agrees,
                # classifier already assigned meaningful support (`>= rescue_min_clf_prob`),
                # and unsharpened fused probability is decisive (`>= rescue_min_fused_prob`).
                clf_prob_cand = prob_w.gather(1, cand_mask_w.unsqueeze(1)).squeeze(1)
                fused_prob_cand = p_fused.gather(1, cand_mask_w.unsqueeze(1)).squeeze(1)
                bnd_rescue_w = (
                    cand_mask_w.ne(mask_raw_w)
                    & proto_mask_w.eq(cand_mask_w)
                    & clf_prob_cand.ge(self.rescue_min_clf_prob)
                    & fused_prob_cand.ge(self.rescue_min_fused_prob)
                )
                mask_refined_w = torch.where(
                    cand_mask_w.eq(mask_raw_w) | bnd_rescue_w,
                    cand_mask_w,
                    mask_raw_w,
                )
                conf_eff_w = torch.where(bnd_rescue_w, fused_prob_cand, conf_raw_w)
                q_w_bf16 = q_norm.to(dtype=torch.bfloat16)
            else:
                mask_refined_w = mask_raw_w
                bnd_rescue_w = torch.zeros_like(sem_bnd_w, dtype=torch.bool)
                conf_eff_w = conf_raw_w
                q_w_bf16 = prob_w.to(dtype=torch.bfloat16)

            # Evaluate prototype agreement and support consistently wrt `mask_refined_w`
            ref_cls_init = self.proto_initialized[mask_refined_w]
            proto_agree_w = torch.where(
                ref_cls_init,
                proto_mask_w.eq(mask_refined_w),
                conf_raw_w.ge(self.tau_base),
            )
            consensus_agree_w = mask_refined_w.eq(mask_raw_w) & proto_agree_w
            proto_target_prob_w = prob_proto_w.gather(1, mask_refined_w.unsqueeze(1)).squeeze(1)
            top2_vals = prob_proto_w.topk(min(2, self.nclass), dim=1).values[:, -1]
            proto_top2_w = (
                ref_cls_init
                & proto_target_prob_w.ge(top2_vals - 1e-6)
                & proto_target_prob_w.ge(self.proto_top2_min_prob)
            )
        else:
            proto_agree_w = conf_raw_w.ge(self.tau_base)
            consensus_agree_w = proto_agree_w.clone()
            proto_target_prob_w = conf_raw_w.clone()
            proto_top2_w = proto_agree_w.clone()
            bnd_rescue_w = torch.zeros_like(sem_bnd_w, dtype=torch.bool)
            mask_refined_w = mask_raw_w
            conf_eff_w = conf_raw_w
            q_w_bf16 = prob_w.to(dtype=torch.bfloat16)

        return {
            "conf_w": conf_eff_w,
            "mask_w": mask_refined_w,
            "entropy_w": entropy_w,
            "sem_bnd_w": sem_bnd_w.float(),
            "proto_agree_w": proto_agree_w,
            "consensus_agree_w": consensus_agree_w,
            "bnd_rescue_w": bnd_rescue_w,
            "proto_top2_w": proto_top2_w,
            "proto_target_prob_w": proto_target_prob_w,
            "q_w_bf16": q_w_bf16,
        }

    def compute_stream_weights_and_pixel_loss(
        self,
        *,
        epoch: int,
        pred_u_s: torch.Tensor,
        mask_cm: torch.Tensor,
        conf_cm: torch.Tensor,
        sem_bnd_cm: torch.Tensor,
        proto_agree_cm: torch.Tensor,
        proto_top2_cm: torch.Tensor,
        proto_target_prob_cm: torch.Tensor,
        q_cm_bf16: torch.Tensor,
        ign_cm: torch.Tensor,
        gt_paste_mask: torch.Tensor,
        consensus_agree_cm: Optional[torch.Tensor] = None,
        bnd_rescue_cm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """
        Compute per-pixel reliability weights `w` (guaranteed zero suppression of confident
        pixels in early/mid training!), per-pixel hybrid soft/hard CE loss `pixel_loss`,
        and `double_verified` mask for safe hard-pixel mining.
        """
        valid = ign_cm.ne(255) & mask_cm.ge(0) & mask_cm.lt(self.nclass)
        safe_mask_cm = torch.where(valid, mask_cm, torch.zeros_like(mask_cm))
        logits_fp32 = pred_u_s.float()
        hard_ce = F.cross_entropy(logits_fp32, safe_mask_cm, reduction="none")

        if consensus_agree_cm is None:
            consensus_agree_cm = proto_agree_cm
        if bnd_rescue_cm is None:
            bnd_rescue_cm = torch.zeros_like(valid)

        if not self.enabled:
            w_base = torch.where(gt_paste_mask, torch.ones_like(conf_cm), conf_cm.ge(self.tau_base).float()) * valid.float()
            dv = (gt_paste_mask | conf_cm.ge(self.tau_base)) & valid
            n_v = max(1, int(valid.sum().item()))
            return w_base, hard_ce, dv, {
                "mask_accept_ratio": float((w_base > 0.0).sum().item() / n_v),
                "recovered_pixel_ratio": 0.0,
                "proto_agree_ratio": float((proto_agree_cm & valid).sum().item() / n_v),
                "num_initialized_protos": float(int(self.proto_initialized.sum().item())),
            }

        with torch.no_grad():
            cls_taus = self.get_class_recovery_thresholds()  # (K,)
            tau_map = cls_taus[safe_mask_cm]

            # Tier 1: High-confidence baseline regime (weight = 1.0; gently tempered only on late severe contradiction)
            strict_mask = conf_cm.ge(self.tau_base) & valid
            w_strict = strict_mask.float()
            if epoch >= self.contradiction_temper_epoch and int(self.proto_initialized.sum().item()) >= 2:
                severe_contradict = (
                    strict_mask
                    & (~proto_agree_cm)
                    & proto_target_prob_cm.lt(self.contradiction_proto_prob_max)
                )
                w_strict = torch.where(
                    severe_contradict,
                    torch.full_like(w_strict, self.contradiction_weight),
                    w_strict,
                )

            # Tier 2: Prototype-verified boundary/small-object/tail recovery + rescued thin boundaries
            proto_verified = proto_agree_cm | (proto_top2_cm & sem_bnd_cm.gt(0.5))
            std_recover = (
                valid
                & conf_cm.ge(tau_map)
                & conf_cm.lt(self.tau_base)
                & proto_verified
            )
            rescue_recover = valid & bnd_rescue_cm & (~strict_mask)
            recover_mask = std_recover | rescue_recover

            rel_pos = ((conf_cm - tau_map) / (self.tau_base - tau_map + 1e-6)).clamp(0.0, 1.0)
            w_rec_raw = torch.where(
                std_recover,
                self.min_recover_weight + (1.0 - self.min_recover_weight) * rel_pos,
                torch.full_like(conf_cm, self.min_recover_weight),
            )

            ramp = (
                min(1.0, float(epoch + 1) / float(self.warmup_epochs + 1))
                if self.warmup_epochs > 0 and epoch < self.warmup_epochs
                else 1.0
            )
            w_rec = recover_mask.float() * w_rec_raw * ramp

            w_total = torch.maximum(w_strict, w_rec)
            # Exact ground-truth SGMix pixels always receive weight 1.0
            w_total = torch.where(gt_paste_mask & valid, torch.ones_like(w_total), w_total) * valid.float()

            # Restrict hard-mining double_verified pool to true classifier+prototype consensus or SGMix GT
            double_verified = (
                gt_paste_mask
                | ((strict_mask | std_recover) & consensus_agree_cm)
            ) & valid

            # Selective soft distillation on uncertain/boundary/rescued non-GT pixels
            soft_zone = (
                self.use_debiased_soft_targets
                and int(self.proto_initialized.sum().item()) >= 2
            )
            if soft_zone:
                soft_mask = (
                    valid
                    & (~gt_paste_mask)
                    & w_total.gt(0.0)
                    & (conf_cm.lt(self.tau_base) | sem_bnd_cm.gt(0.5) | rescue_recover)
                )
            else:
                soft_mask = torch.zeros_like(valid)

        if int(soft_mask.sum().item()) > 0:
            logits_sel = logits_fp32.permute(0, 2, 3, 1)[soft_mask]      # (N_s, K)
            q_sel = q_cm_bf16.permute(0, 2, 3, 1)[soft_mask].float()     # (N_s, K)
            log_p_sel = F.log_softmax(logits_sel, dim=-1)
            soft_ce_vals = -(q_sel * log_p_sel).sum(dim=-1)
            pixel_loss = hard_ce.clone()
            pixel_loss[soft_mask] = soft_ce_vals
        else:
            pixel_loss = hard_ce

        n_val = max(1, int(valid.sum().item()))
        stats = {
            "mask_accept_ratio": float((w_total > 0.0).sum().item() / n_val),
            "recovered_pixel_ratio": float((recover_mask & (~gt_paste_mask)).sum().item() / n_val),
            "proto_agree_ratio": float((proto_agree_cm & valid).sum().item() / n_val),
            "num_initialized_protos": float(int(self.proto_initialized.sum().item())),
        }
        return w_total, pixel_loss, double_verified, stats
