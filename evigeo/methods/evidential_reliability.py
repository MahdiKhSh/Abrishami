"""
Component 1 (Primary Innovation): EADR — Evidential-Agreement Distributional Reliability.

Combines:
  1. Auxiliary FP32 Dirichlet Evidential Vacuity (`u_vac = K / sum(alpha_k)`)
  2. Bounded Class-Relative Saturation-Aware Thresholding (`[tau_min, tau_max]`)
  3. Zero-Cost Dual-Stream Complementary JSD Agreement (`pred_u_s1` vs `pred_u_s2` on aligned pixels)

Strictly zero access to unlabeled ground-truth annotations.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_dirichlet_evidential_loss(
    alpha_l: torch.Tensor,
    target_l: torch.Tensor,
    ignore_index: int = 255,
    kl_weight: float = 0.02,
) -> torch.Tensor:
    """
    FP32 Bayes risk of expected Cross-Entropy under Dir(alpha) + non-target KL penalty.

    Args:
        alpha_l: (B, K, H, W) concentration tensor >= 1.0.
        target_l: (B, H, W) ground-truth class indices on PERMITTED labeled batch.
    """
    alpha_fp32 = alpha_l.float()
    b, k, h, w = alpha_fp32.shape
    flat_target = target_l.reshape(-1).long()
    valid = flat_target.ne(ignore_index)

    if int(valid.sum().item()) == 0:
        return alpha_fp32.sum() * 0.0

    alpha_perm = alpha_fp32.permute(0, 2, 3, 1).reshape(-1, k)
    alpha_v = alpha_perm[valid].clamp_min(1.0)
    y_v = flat_target[valid]
    one_hot = F.one_hot(y_v, num_classes=k).float()

    strength = alpha_v.sum(dim=-1, keepdim=True)
    # Expected cross-entropy under Dirichlet(alpha): sum_c y_c * (digamma(S) - digamma(alpha_c))
    bayes_ce = torch.sum(one_hot * (torch.digamma(strength) - torch.digamma(alpha_v)), dim=-1).mean()

    if kl_weight <= 0.0:
        return bayes_ce

    # Remove non-misleading target evidence: alpha_tilde = y + (1 - y) * alpha
    alpha_tilde = one_hot + (1.0 - one_hot) * alpha_v
    s_tilde = alpha_tilde.sum(dim=-1, keepdim=True)
    k_float = float(k)

    kl_term = (
        torch.lgamma(s_tilde.squeeze(-1))
        - math.lgamma(k_float)
        - torch.sum(torch.lgamma(alpha_tilde), dim=-1)
        + torch.sum((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(s_tilde)), dim=-1)
    )
    kl_loss = kl_term.clamp_min(0.0).mean()
    return bayes_ce + float(kl_weight) * kl_loss


def compute_dual_stream_jsd_agreement(
    pred_u_s1: torch.Tensor,
    pred_u_s2: torch.Tensor,
    cutmix_box1: torch.Tensor,
    cutmix_box2: torch.Tensor,
    fallback_certainty1: torch.Tensor,
    fallback_certainty2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Compute zero-forward-cost detached JSD agreement between UniMatch V2's dual complementary
    views wherever `cutmix_box1 == cutmix_box2` (~80% of all batch pixels!).

    Returns:
        agree1: (B, H, W) in [0, 1] for stream 1
        agree2: (B, H, W) in [0, 1] for stream 2
        mean_jsd_aligned: scalar diagnostic JSD on aligned pixels
    """
    with torch.no_grad():
        p1 = F.softmax(pred_u_s1.detach().float(), dim=1).clamp_min(1e-8)
        p2 = F.softmax(pred_u_s2.detach().float(), dim=1).clamp_min(1e-8)
        m = 0.5 * (p1 + p2)

        kl1 = torch.sum(p1 * (torch.log(p1) - torch.log(m)), dim=1)
        kl2 = torch.sum(p2 * (torch.log(p2) - torch.log(m)), dim=1)
        norm_jsd = (0.5 * (kl1 + kl2) / math.log(2.0)).clamp(0.0, 1.0)
        mutual_agree = (1.0 - norm_jsd).clamp(0.0, 1.0)

        aligned = cutmix_box1.eq(cutmix_box2)
        if int(aligned.sum().item()) > 0:
            mean_jsd = float(norm_jsd[aligned].mean().item())
        else:
            mean_jsd = 0.0

        agree1 = torch.where(aligned, mutual_agree, fallback_certainty1.clamp(0.0, 1.0))
        agree2 = torch.where(aligned, mutual_agree, fallback_certainty2.clamp(0.0, 1.0))
        return agree1, agree2, mean_jsd


class EADRReliabilityModule(nn.Module):
    """
    Maintains online EMA class confidence statistics (teacher-only, zero unlabeled GT)
    and computes calibrated pixel reliability weights for both unlabeled streams.
    """

    def __init__(self, nclass: int, cfg_eadr: Dict[str, Any]) -> None:
        super().__init__()
        self.nclass = int(nclass)
        self.enabled = bool(cfg_eadr.get("enabled", False))
        self.use_dirichlet_head = bool(cfg_eadr.get("use_dirichlet_head", True))
        self.use_class_adaptive_thresh = bool(cfg_eadr.get("use_class_adaptive_thresh", True))
        self.use_dual_view_agreement = bool(cfg_eadr.get("use_dual_view_agreement", True))

        self.tau_base = float(cfg_eadr.get("tau_base", 0.95))
        self.tau_min = float(cfg_eadr.get("tau_min", 0.82))
        self.tau_max = float(cfg_eadr.get("tau_max", 0.95))
        self.class_gamma = float(cfg_eadr.get("class_gamma", 0.25))
        self.ema_momentum = float(cfg_eadr.get("ema_class_momentum", 0.995))

        self.vacuity_strict_max = float(cfg_eadr.get("vacuity_strict_max", 0.65))
        self.vacuity_recover_max = float(cfg_eadr.get("vacuity_recover_max", 0.35))
        self.agreement_recover_min = float(cfg_eadr.get("agreement_recover_min", 0.82))

        self.entropy_exp = float(cfg_eadr.get("entropy_exp", 0.5))
        self.vacuity_exp = float(cfg_eadr.get("vacuity_exp", 0.5))
        self.agreement_exp = float(cfg_eadr.get("agreement_exp", 0.5))
        self.warmup_epochs = int(cfg_eadr.get("warmup_epochs", 2))

        self.register_buffer(
            "ema_class_conf",
            torch.full((self.nclass,), self.tau_base, dtype=torch.float32),
        )

    @torch.no_grad()
    def extract_teacher_signals(
        self,
        pred_u_w: torch.Tensor,
        alpha_u_w: Optional[torch.Tensor],
        ignore_mask: torch.Tensor,
        update_stats: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Extract FP32 pseudo-labels, confidence, normalized entropy, and Dirichlet vacuity."""
        prob_w = F.softmax(pred_u_w.detach().float(), dim=1)
        conf_w, mask_w = prob_w.max(dim=1)
        entropy_w = (
            -(prob_w * torch.log(prob_w.clamp_min(1e-8))).sum(dim=1) / math.log(float(self.nclass))
        ).clamp(0.0, 1.0)

        if self.use_dirichlet_head and alpha_u_w is not None:
            strength_w = alpha_u_w.detach().float().sum(dim=1).clamp_min(float(self.nclass))
            vacuity_w = (float(self.nclass) / strength_w).clamp(0.0, 1.0)
        else:
            vacuity_w = entropy_w.clone()

        if update_stats and self.enabled:
            valid = ignore_mask.ne(255)
            if int(valid.sum().item()) > 0:
                valid_mask_w = mask_w[valid]
                valid_conf_w = conf_w[valid]
                for cls_idx in range(self.nclass):
                    cls_sel = valid_mask_w.eq(cls_idx)
                    if int(cls_sel.sum().item()) > 16:
                        cls_mean = valid_conf_w[cls_sel].mean()
                        self.ema_class_conf[cls_idx] = (
                            self.ema_momentum * self.ema_class_conf[cls_idx]
                            + (1.0 - self.ema_momentum) * cls_mean
                        )

        return {
            "conf_w": conf_w,
            "mask_w": mask_w,
            "entropy_w": entropy_w,
            "vacuity_w": vacuity_w,
        }

    @torch.no_grad()
    def get_class_thresholds(self) -> torch.Tensor:
        if not self.use_class_adaptive_thresh:
            return torch.full_like(self.ema_class_conf, self.tau_base)
        max_c = self.ema_class_conf.max().clamp_min(1e-6)
        rel = (self.ema_class_conf / max_c).clamp(0.0, 1.0) ** self.class_gamma
        return torch.clamp(self.tau_base * rel, min=self.tau_min, max=self.tau_max)

    @torch.no_grad()
    def compute_stream_weights(
        self,
        *,
        epoch: int,
        mask_cm1: torch.Tensor,
        conf_cm1: torch.Tensor,
        ent_cm1: torch.Tensor,
        vac_cm1: torch.Tensor,
        ign_cm1: torch.Tensor,
        mask_cm2: torch.Tensor,
        conf_cm2: torch.Tensor,
        ent_cm2: torch.Tensor,
        vac_cm2: torch.Tensor,
        ign_cm2: torch.Tensor,
        pred_u_s1: torch.Tensor,
        pred_u_s2: torch.Tensor,
        cutmix_box1: torch.Tensor,
        cutmix_box2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Compute reliability pixel weights `w1, w2` in [0, 1] and rich diagnostic telemetry.
        """
        valid1 = ign_cm1.ne(255)
        valid2 = ign_cm2.ne(255)

        base_w1 = (conf_cm1.ge(self.tau_base) & valid1).float()
        base_w2 = (conf_cm2.ge(self.tau_base) & valid2).float()

        if self.use_dual_view_agreement:
            agree1, agree2, mean_jsd = compute_dual_stream_jsd_agreement(
                pred_u_s1=pred_u_s1,
                pred_u_s2=pred_u_s2,
                cutmix_box1=cutmix_box1,
                cutmix_box2=cutmix_box2,
                fallback_certainty1=1.0 - ent_cm1,
                fallback_certainty2=1.0 - ent_cm2,
            )
        else:
            agree1 = torch.ones_like(conf_cm1)
            agree2 = torch.ones_like(conf_cm2)
            mean_jsd = 0.0

        if not self.enabled:
            stats = {
                "mask_accept_ratio": float(base_w1.sum().item() / max(1, int(valid1.sum().item()))),
                "mean_vacuity": float(vac_cm1[valid1].mean().item()) if int(valid1.sum().item()) > 0 else 0.0,
                "mean_entropy": float(ent_cm1[valid1].mean().item()) if int(valid1.sum().item()) > 0 else 0.0,
                "mean_dual_jsd": mean_jsd,
            }
            return base_w1, base_w2, stats

        cls_tau = self.get_class_thresholds()  # (K,)
        tau_map1 = cls_tau[mask_cm1]
        tau_map2 = cls_tau[mask_cm2]

        # Regime 1: High softmax confidence gated by upper vacuity cap (blocks overconfident OOD/noise)
        strict1 = conf_cm1.ge(self.tau_base) & vac_cm1.le(self.vacuity_strict_max)
        strict2 = conf_cm2.ge(self.tau_base) & vac_cm2.le(self.vacuity_strict_max)

        # Regime 2: Boundary/tail recovery in [tau_c, tau_base) verified by BOTH low vacuity & dual agreement
        recover1 = (
            conf_cm1.ge(tau_map1)
            & conf_cm1.lt(self.tau_base)
            & vac_cm1.le(self.vacuity_recover_max)
            & agree1.ge(self.agreement_recover_min)
        )
        recover2 = (
            conf_cm2.ge(tau_map2)
            & conf_cm2.lt(self.tau_base)
            & vac_cm2.le(self.vacuity_recover_max)
            & agree2.ge(self.agreement_recover_min)
        )

        accept1 = (strict1 | recover1) & valid1
        accept2 = (strict2 | recover2) & valid2

        cont1 = (
            ((1.0 - ent_cm1).clamp(0.0, 1.0) ** self.entropy_exp)
            * ((1.0 - vac_cm1).clamp(0.0, 1.0) ** self.vacuity_exp)
            * (agree1.clamp(0.0, 1.0) ** self.agreement_exp)
        )
        cont2 = (
            ((1.0 - ent_cm2).clamp(0.0, 1.0) ** self.entropy_exp)
            * ((1.0 - vac_cm2).clamp(0.0, 1.0) ** self.vacuity_exp)
            * (agree2.clamp(0.0, 1.0) ** self.agreement_exp)
        )

        eadr_w1 = accept1.float() * cont1
        eadr_w2 = accept2.float() * cont2

        # Smooth warm-up over initial epochs for stability on small labeled subsets
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            alpha_warm = float(epoch + 1) / float(self.warmup_epochs + 1)
            w1 = (1.0 - alpha_warm) * base_w1 + alpha_warm * eadr_w1
            w2 = (1.0 - alpha_warm) * base_w2 + alpha_warm * eadr_w2
        else:
            w1, w2 = eadr_w1, eadr_w2

        n_val1 = max(1, int(valid1.sum().item()))
        per_cls_accept: Dict[int, float] = {}
        if int(valid1.sum().item()) > 0:
            v_m = mask_cm1[valid1]
            v_a = accept1[valid1].float()
            for c_idx in range(self.nclass):
                sel = v_m.eq(c_idx)
                if int(sel.sum().item()) > 0:
                    per_cls_accept[c_idx] = round(float(v_a[sel].mean().item()), 4)

        stats = {
            "mask_accept_ratio": float(accept1.sum().item() / n_val1),
            "recovered_pixel_ratio": float((recover1 & valid1).sum().item() / n_val1),
            "mean_vacuity": float(vac_cm1[valid1].mean().item()) if int(valid1.sum().item()) > 0 else 0.0,
            "mean_entropy": float(ent_cm1[valid1].mean().item()) if int(valid1.sum().item()) > 0 else 0.0,
            "mean_dual_jsd": mean_jsd,
            "per_class_accept": per_cls_accept,
        }
        return w1, w2, stats
