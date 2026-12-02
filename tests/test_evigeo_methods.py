"""Mathematical verification tests for EADR, PGC, SafeOHEM, and TerminalHeadGradHarmonizer."""

from __future__ import annotations

import torch
import torch.nn as nn

from evigeo.losses.safe_ohem import SafeProbOhemCrossEntropy2d
from evigeo.methods.evidential_reliability import (
    EADRReliabilityModule,
    compute_dirichlet_evidential_loss,
    compute_dual_stream_jsd_agreement,
)
from evigeo.methods.geometric_consistency import PatchGeometricConsistency
from evigeo.methods.grad_harmonizer import TerminalHeadGradHarmonizer


def test_dirichlet_evidential_loss_analytical_properties() -> None:
    # 1. Uniform Dir(1_K) must have EXACT zero KL penalty, positive finite Bayes CE
    alpha_uniform = torch.ones((2, 19, 16, 16), dtype=torch.float32, requires_grad=True)
    target = torch.zeros((2, 16, 16), dtype=torch.long)
    l_no_kl = compute_dirichlet_evidential_loss(alpha_uniform, target, kl_weight=0.0)
    l_with_kl = compute_dirichlet_evidential_loss(alpha_uniform, target, kl_weight=1.0)
    assert torch.isfinite(l_with_kl)
    assert torch.allclose(l_no_kl, l_with_kl, atol=1e-5), "Uniform Dir(1) must yield exact 0 KL divergence!"

    # 2. All-ignore mask (255) must return finite 0.0 without NaN
    all_ign = torch.full((2, 16, 16), 255, dtype=torch.long)
    l_ign = compute_dirichlet_evidential_loss(alpha_uniform, all_ign, kl_weight=0.5)
    assert float(l_ign.item()) == 0.0
    l_ign.backward()
    assert alpha_uniform.grad is not None and torch.isfinite(alpha_uniform.grad).all()


def test_dual_stream_jsd_agreement_bounds_and_detachment() -> None:
    z1 = torch.zeros((2, 4, 8, 8), requires_grad=True)
    z1_data = z1.clone().detach()
    z1_data[:, 0] = 20.0
    z2_same = z1_data.clone().requires_grad_(True)
    z2_opp = torch.zeros((2, 4, 8, 8), requires_grad=True)
    z2_opp_data = z2_opp.clone().detach()
    z2_opp_data[:, 1] = 20.0

    box = torch.zeros((2, 8, 8), dtype=torch.long)
    fb = torch.full((2, 8, 8), 0.5)

    ag_same, _, jsd_same = compute_dual_stream_jsd_agreement(z1_data, z2_same, box, box, fb, fb)
    assert jsd_same < 1e-4
    assert torch.allclose(ag_same, torch.ones_like(ag_same), atol=1e-4)
    assert ag_same.requires_grad is False

    ag_opp, _, jsd_opp = compute_dual_stream_jsd_agreement(z1_data, z2_opp_data, box, box, fb, fb)
    assert jsd_opp > 0.99
    assert torch.all(ag_opp < 0.01)


def test_eadr_recovers_low_vacuity_and_rejects_high_vacuity() -> None:
    mod = EADRReliabilityModule(
        19,
        {
            "enabled": True,
            "use_dirichlet_head": True,
            "use_class_adaptive_thresh": True,
            "use_dual_view_agreement": True,
            "tau_base": 0.95,
            "tau_min": 0.80,
            "tau_max": 0.95,
            "vacuity_strict_max": 0.50,
            "vacuity_recover_max": 0.30,
            "agreement_recover_min": 0.85,
            "warmup_epochs": 0,
        },
    )
    # Force class 12 ('rider') adaptive threshold down toward 0.84 via lower EMA confidence
    mod.ema_class_conf.fill_(0.98)
    mod.ema_class_conf[12] = 0.60
    taus = mod.get_class_thresholds()
    assert 0.80 <= float(taus[12].item()) < 0.95

    mask = torch.full((1, 4, 4), 12, dtype=torch.long)
    ign = torch.zeros((1, 4, 4), dtype=torch.long)
    ent = torch.full((1, 4, 4), 0.10)

    # Pixel (0,0): conf=0.90 (<0.95!), low vacuity=0.15, high dual agreement -> RECOVERED (>0)!
    # Pixel (0,1): conf=0.98 (>0.95!), HIGH vacuity=0.85 (OOD overconfidence) -> REJECTED (==0)!
    conf = torch.full((1, 4, 4), 0.90)
    conf[0, 0, 1] = 0.98
    vac = torch.full((1, 4, 4), 0.15)
    vac[0, 0, 1] = 0.85

    s_logits = torch.zeros((1, 19, 4, 4))
    s_logits[:, 12] = 10.0  # Strong mutual agreement between s1 and s2
    box = torch.zeros((1, 4, 4), dtype=torch.long)

    w1, _, _ = mod.compute_stream_weights(
        epoch=5,
        mask_cm1=mask,
        conf_cm1=conf,
        ent_cm1=ent,
        vac_cm1=vac,
        ign_cm1=ign,
        mask_cm2=mask,
        conf_cm2=conf,
        ent_cm2=ent,
        vac_cm2=vac,
        ign_cm2=ign,
        pred_u_s1=s_logits,
        pred_u_s2=s_logits,
        cutmix_box1=box,
        cutmix_box2=box,
    )
    assert float(w1[0, 0, 0].item()) > 0.0, "Low-vacuity + high-agreement rider pixel should be recovered!"
    assert float(w1[0, 0, 1].item()) == 0.0, "High-vacuity overconfident pixel should be rejected!"


def test_pgc_seam_suppression_and_scale_preservation() -> None:
    pgc = PatchGeometricConsistency(
        19,
        {
            "enabled": True,
            "cutmix_seam_suppress": True,
            "seam_radius_px": 2,
            "seam_suppress_alpha": 0.75,
            "chromatic_boundary_boost": True,
            "bounded_tail_focus": True,
            "normalize_weights": True,
        },
    )
    w = torch.ones((2, 32, 32), dtype=torch.float32)
    img = torch.randn((2, 3, 32, 32))
    mask = torch.randint(0, 19, (2, 32, 32))
    ign = torch.zeros((2, 32, 32), dtype=torch.long)
    box = torch.zeros((2, 32, 32), dtype=torch.long)
    box[:, 8:24, 8:24] = 1

    out1, out2 = pgc.modulate_weights(
        w1=w,
        w2=w,
        img_u_w=img,
        mask_w=mask,
        ignore_mask=ign,
        mask_cm1=mask,
        mask_cm2=mask,
        ign_cm1=ign,
        ign_cm2=ign,
        cutmix_box1=box,
        cutmix_box2=box,
    )
    assert torch.allclose(out1.sum(), w.sum(), rtol=1e-4)
    assert torch.isfinite(out1).all() and torch.isfinite(out2).all()


def test_safe_ohem_and_terminal_grad_harmonizer() -> None:
    ohem = SafeProbOhemCrossEntropy2d(ignore_index=255, thresh=0.7, min_kept=200000, ref_pixels=1273608)
    assert ohem._effective_min_kept(1273608) == 200000
    assert ohem._effective_min_kept(636804) == 100000  # Exact 50% scaling for micro-batch=1!

    pred = torch.randn(2, 19, 16, 16, requires_grad=True)
    all_ign = torch.full((2, 16, 16), 255, dtype=torch.long)
    loss_zero = ohem(pred, all_ign)
    assert float(loss_zero.item()) == 0.0

    # Gradient conflict harmonizer analytical test: opposing losses -> cos = -1.0 -> damped scale
    head = nn.Conv2d(8, 4, kernel_size=1)
    feat = torch.randn(2, 8, 4, 4, requires_grad=True)
    out = head(feat)
    l_sup = out.sum()
    l_unsup = -out.sum()

    gh = TerminalHeadGradHarmonizer({"enabled": True, "monitor_only": False, "conflict_damping_eta": 0.4, "min_unlabeled_scale": 0.5})
    scale, stats = gh.compute_scale_and_telemetry(l_sup, l_unsup, list(head.parameters()))
    assert abs(stats["head_grad_cos"] - (-1.0)) < 1e-4
    assert abs(scale - 0.6) < 1e-4
