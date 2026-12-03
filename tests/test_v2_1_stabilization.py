"""
Unit tests for EviGeo-SSL v2.1 Gradient Explosion Forensics & Defense-in-Depth Stabilization.
NOTE: Execute ONLY on the remote Ubuntu A100 server (`pytest tests/test_v2_1_stabilization.py -v`).
"""

from __future__ import annotations

import math
import os
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from evigeo.checkpoint_manager import CheckpointManager
from evigeo.config_schema import compute_config_hash, load_experiment_config
from evigeo.engine.stabilizer import BoundedGradHook, OptimizationStabilizer, safe_l2_normalize
from evigeo.losses.metric_aligned_loss import (
    PresentClassSoftIoULoss,
    compute_double_verified_unsup_loss,
)
from evigeo.methods.feature_distillation import HighResFeatureDistillation
from evigeo.methods.prototype_reliability import DualSpacePrototypeReliability
from evigeo.models.evigeo_dpt import AsymmetricFeaturePredictor, EviGeoDPT, MODEL_CONFIGS


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_safe_l2_normalize_eliminates_near_zero_jacobian_explosion() -> None:
    # 1. Pathological near-zero vector (||v|| ~ 1e-7) where standard F.normalize explodes by ~1e7
    v_legacy = torch.zeros((1, 16, 2, 2), dtype=torch.float32)
    v_legacy[0, 0, 0, 0] = 1.0e-7
    v_legacy.requires_grad_(True)

    target_dir = torch.zeros((1, 16, 2, 2), dtype=torch.float32)
    target_dir[0, 1, 0, 0] = 1.0  # orthogonal target -> maximal angular gradient

    u_leg = F.normalize(v_legacy, p=2, dim=1, eps=1.0e-8)
    loss_leg = -(u_leg * target_dir).sum() / 0.10  # / proto_temp = 0.10
    loss_leg.backward()
    leg_grad_norm = float(v_legacy.grad.norm().item())
    assert leg_grad_norm > 1.0e6, "Sanity check: legacy F.normalize must exhibit >1e6 Jacobian blow-up!"

    # 2. V2.1 safe_l2_normalize(norm_floor=0.35) bounds the exact same pathological case to <= 1 / (0.10 * 0.35) ~ 28.6
    v_safe = v_legacy.detach().clone().requires_grad_(True)
    u_safe = safe_l2_normalize(v_safe, dim=1, norm_floor=0.35, eps=1.0e-8)
    loss_safe = -(u_safe * target_dir).sum() / 0.10
    loss_safe.backward()
    safe_grad_norm = float(v_safe.grad.norm().item())
    assert math.isfinite(safe_grad_norm) and safe_grad_norm < 30.0

    # 3. Healthy interior vector (||v|| ~ 10.0) retains near-exact unit projection
    v_healthy = torch.randn((2, 32, 4, 4), dtype=torch.float32) * (10.0 / math.sqrt(32.0))
    u_ref = F.normalize(v_healthy, p=2, dim=1, eps=1.0e-8)
    u_v21 = safe_l2_normalize(v_healthy, dim=1, norm_floor=0.35, eps=1.0e-8)
    cos_align = (u_ref * u_v21).sum(dim=1).mean()
    assert float(cos_align.item()) > 0.999


def test_asymmetric_feature_predictor_prevents_destructive_residual_cancellation() -> None:
    pred = AsymmetricFeaturePredictor(in_features=16, hidden_dim=8, max_residual_ratio=0.70)
    # Force adversarial weights that try to output -10 * x (cancelling x + delta -> 0 at a boundary)
    with torch.no_grad():
        nn.init.normal_(pred.proj_in.weight, std=2.0)
        nn.init.normal_(pred.proj_out.weight, std=5.0)

    x = torch.ones((2, 16, 8, 8), dtype=torch.float32, requires_grad=True)
    sink: dict[str, float] = {}
    hook = BoundedGradHook(
        enabled=True,
        max_tensor_grad_norm=0.15,
        max_pixel_grad_norm=0.01,
        telemetry_sink=sink,
        telemetry_key="gn_in_feat_u",
    )
    out = pred(x, bridge_hook=hook)
    x_norm = torch.linalg.vector_norm(x.detach(), ord=2, dim=1)
    out_norm = torch.linalg.vector_norm(out.detach(), ord=2, dim=1)
    # Reverse triangle inequality: ||x + delta|| >= (1 - 0.70) ||x|| = 0.30 ||x||
    assert bool((out_norm >= 0.299 * x_norm).all().item())

    # Inject huge upstream loss gradient and verify bridge_hook caps gradient entering `x` (`path_1`)
    (out.sum() * 500.0).backward()
    assert "gn_in_feat_u" in sink and sink["gn_in_feat_u"] > 1.0
    assert x.grad is not None and float(x.grad.norm().item()) <= 0.1501


def test_dpr_and_feat_distill_tiny_denominator_and_border_stability() -> None:
    stab_cfg = {
        "enabled": True,
        "norm_floor": 0.35,
        "min_proto_valid_px": 2048,
        "erode_proto_ignore_border": True,
        "min_distill_weight_sum": 2048.0,
        "sgmix_dilate_px": 15,
        "ignore_dilate_px": 7,
    }
    dpr = DualSpacePrototypeReliability(
        nclass=19,
        feat_dim=16,
        cfg_dpr={"enabled": True, "proto_temp": 0.10, "sup_proto_weight": 0.10},
        cfg_stab=stab_cfg,
    )
    with torch.no_grad():
        dpr.prototypes[0, 0] = 1.0
        dpr.prototypes[1, 1] = 1.0
        dpr.proto_initialized[0] = True
        dpr.proto_initialized[1] = True

    # Heavy ignore=255 crop with only a tiny 4x4 valid island and near-zero dead features
    feat_x = (torch.randn((1, 16, 32, 32)) * 1.0e-6).requires_grad_(True)
    mask_x = torch.full((1, 32, 32), 255, dtype=torch.long)
    mask_x[0, 10:14, 10:14] = 1  # only 16 pixels before border erosion, 4 interior pixels after erosion!

    loss_p = dpr.compute_supervised_proto_loss(feat_x, mask_x, ignore_index=255)
    assert torch.isfinite(loss_p)
    loss_p.backward()
    assert feat_x.grad is not None and torch.isfinite(feat_x.grad).all()
    assert float(feat_x.grad.norm().item()) < 0.5, "Tiny-island + dead-feature proto grad must remain strictly bounded!"

    fd = HighResFeatureDistillation(
        {"enabled": True, "loss_weight": 0.15, "boundary_focus": 1.5, "warmup_epochs": 0},
        cfg_stab=stab_cfg,
    )
    ps1 = (torch.randn((2, 16, 16, 16)) * 1.0e-6).requires_grad_(True)
    ps2 = (torch.randn((2, 16, 16, 16)) * 1.0e-6).requires_grad_(True)
    fw = torch.randn((2, 16, 16, 16))
    box = torch.zeros((2, 32, 32), dtype=torch.long)
    ign = torch.full((2, 32, 32), 255, dtype=torch.long)
    ign[:, 12:20, 12:20] = 0  # tiny unignored patch
    sbnd = torch.ones((2, 32, 32))
    ent = torch.ones((2, 32, 32))
    gt_p2 = torch.zeros((2, 32, 32), dtype=torch.bool)
    gt_p2[:, 14:16, 14:16] = True

    l_fd, _ = fd.compute_loss(
        pfeat_u_s1=ps1,
        pfeat_u_s2=ps2,
        feat_u_w=fw,
        cutmix_box1=box,
        cutmix_box2=box,
        ign_cm1=ign,
        ign_cm2=ign,
        sem_bnd_w=sbnd,
        entropy_w=ent,
        gt_paste_mask2=gt_p2,
    )
    l_fd.backward()
    assert ps1.grad is not None and float(ps1.grad.norm().item()) < 0.5


def test_soft_iou_union_floor_and_log_damped_global_unsup_ce() -> None:
    loss_iou = PresentClassSoftIoULoss(
        nclass=19, ignore_index=255, min_pixels=32, smooth=1.0, min_union_pixels=128.0
    )
    logits = torch.zeros((1, 19, 32, 32), requires_grad=True)
    target = torch.full((1, 32, 32), 255, dtype=torch.long)
    target[0, :4, :8] = 5  # 32-pixel grazed pole fragment
    val = loss_iou(logits, target)
    val.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Verify C^1 smooth log-damping above max_ce_cap=3.5 on global unsupervised loss
    pix = torch.tensor([[[1.0, 3.5, 25.0]]], dtype=torch.float32, requires_grad=True)
    w = torch.ones_like(pix)
    valid = torch.ones((1, 1, 3), dtype=torch.bool)
    dv = torch.ones((1, 1, 3), dtype=torch.bool)
    l_u, _ = compute_double_verified_unsup_loss(
        pix, w, valid, dv, hard_blend=0.0, max_ce_cap=3.5, log_damp_global_ce=True
    )
    expected = (1.0 + 3.5 + (3.5 + math.log1p(25.0 - 3.5))) / 3.0
    assert abs(float(l_u.item()) - expected) < 1.0e-5
    l_u.backward()
    # Gradient at pl=25.0 is damped by 1 / (1 + 21.5) = 1 / 22.5 compared to pl <= 3.5!
    assert abs(float(pix.grad[0, 0, 2].item()) / float(pix.grad[0, 0, 0].item()) - (1.0 / 22.5)) < 1.0e-5


def test_optimization_stabilizer_preserves_healthy_steps_and_caps_675_spikes() -> None:
    spec = MODEL_CONFIGS["small"]
    net = EviGeoDPT(
        encoder_size="small",
        nclass=19,
        features=int(spec["features"]),
        out_channels=list(spec["out_channels"]),
        enable_feat_predictor=True,
    )
    # Give weights realistic unit scale so AGC thresholds reflect real training
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.ndim >= 2 and not name.endswith("proj_out.weight"):
                p.normal_(0.0, 0.05)

    stab = OptimizationStabilizer({"enabled": True, "grad_ema_init": 9.5})

    # 1. Healthy step (grad_norm ~ 9.0): ZERO global clipping (clip_coef == 1.0 when distributed cleanly)
    for p in net.parameters():
        if p.requires_grad:
            p.grad = p.detach().clone() * 0.002
    # Scale exact total norm to 9.0
    cur_sq = sum(float(p.grad.float().norm().item()) ** 2 for p in net.parameters() if p.grad is not None)
    scale_9 = 9.0 / math.sqrt(cur_sq)
    for p in net.parameters():
        if p.grad is not None:
            p.grad.mul_(scale_9)

    ok_1, tel_1 = stab.inspect_and_stabilize_gradients(net)
    assert ok_1 is True and tel_1["step_skipped"] is False
    assert abs(tel_1["grad_norm_pre"] - 9.0) < 1e-2
    assert abs(tel_1["grad_norm_post"] - 9.0) < 1e-2
    assert tel_1["clip_coef"] == 1.0

    # 2. Epoch 53/54-scale spike (grad_norm = 675.6): must be cleanly bounded <= 22.0!
    for p in net.parameters():
        if p.grad is not None:
            p.grad.mul_(675.6 / 9.0)
    ok_2, tel_2 = stab.inspect_and_stabilize_gradients(net)
    assert ok_2 is True and tel_2["is_spike"] is True
    assert tel_2["grad_norm_pre"] > 670.0
    assert tel_2["grad_norm_post"] <= 22.01

    # 3. Spike-shielded & late-horizon EMA decay (strictly validation-free)
    ema_normal, scale_normal = stab.compute_effective_ema_decay(
        global_opt_step=1850, epoch=53, target_epochs=60, base_ema_cap=0.996, pre_clip_grad_norm=9.2
    )
    ema_spike, scale_spike = stab.compute_effective_ema_decay(
        global_opt_step=1850, epoch=53, target_epochs=60, base_ema_cap=0.996, pre_clip_grad_norm=675.6
    )
    assert scale_normal == 1.0 and ema_normal > 0.996
    assert scale_spike == 0.20 and (1.0 - ema_spike) < 0.25 * (1.0 - ema_normal)

    # 4. Non-finite (NaN) backward gradient guard -> cleanly skips step!
    next(p for p in net.parameters() if p.requires_grad).grad.fill_(float("nan"))
    ok_nan, tel_nan = stab.inspect_and_stabilize_gradients(net)
    assert ok_nan is False and tel_nan["step_skipped"] is True
    assert int(stab.nonfinite_skips.item()) == 1


def test_external_seed_checkpoint_isolation_and_config_hashes(tmp_path) -> None:
    p06_cfg = load_experiment_config(
        os.path.join(REPO_ROOT, "configs", "experiments", "p06_pilot10_evigeo_v2_base_1_16.yaml")
    )
    c01_cfg = load_experiment_config(
        os.path.join(REPO_ROOT, "configs", "experiments", "c01_cont_ep51_unchanged_v2.yaml")
    )
    c02_cfg = load_experiment_config(
        os.path.join(REPO_ROOT, "configs", "experiments", "c02_cont_ep51_stabilized_v2_1.yaml")
    )
    p10_cfg = load_experiment_config(
        os.path.join(REPO_ROOT, "configs", "experiments", "p10_pilot10_evigeo_v2_1_stabilized_base_1_16.yaml")
    )
    f10_cfg = load_experiment_config(
        os.path.join(REPO_ROOT, "configs", "experiments", "f10_full_evigeo_v2_1_stabilized_base_1_16.yaml")
    )
    assert p06_cfg["research"]["stabilization"]["enabled"] is False
    assert c01_cfg["research"]["stabilization"]["enabled"] is False
    assert c02_cfg["research"]["stabilization"]["enabled"] is True
    assert p10_cfg["research"]["stabilization"]["enabled"] is True
    assert f10_cfg["research"]["stabilization"]["enabled"] is True

    # Test isolated continuation loading from P06 Epoch-51 checkpoint into separate C02 folder
    src_dir = tmp_path / "P06_src"
    dst_dir = tmp_path / "C02_dst"
    spec = MODEL_CONFIGS["small"]
    m_src = EviGeoDPT(
        encoder_size="small", nclass=19, features=int(spec["features"]),
        out_channels=list(spec["out_channels"]), enable_feat_predictor=True,
    )
    opt_src = torch.optim.AdamW(m_src.parameters(), lr=1e-4)
    mgr_src = CheckpointManager(
        save_dir=str(src_dir),
        config=p06_cfg,
        config_sha256=compute_config_hash(p06_cfg),
        labeled_split_sha256="split_l_ok",
        unlabeled_split_sha256="split_u_ok",
        init_backbone_sha256="bb_ok",
        env_metadata={},
    )
    mgr_src.save_epoch(
        epoch=51,
        global_opt_step=1820,
        model=m_src,
        model_ema=m_src,
        optimizer=opt_src,
        grad_scaler=None,
        student_miou=65.490,
        ema_miou=65.050,
        best_student_miou=65.490,
        best_ema_miou=65.050,
        best_student_epoch=51,
        best_ema_epoch=51,
        is_best_student=True,
        is_best_ema=True,
        is_milestone=True,
    )
    assert os.path.isfile(os.path.join(str(src_dir), "epoch_051.pth"))

    m_dst = EviGeoDPT(
        encoder_size="small", nclass=19, features=int(spec["features"]),
        out_channels=list(spec["out_channels"]), enable_feat_predictor=True,
        feat_pred_max_residual_ratio=0.70,
    )
    opt_dst = torch.optim.AdamW(m_dst.parameters(), lr=1e-4)
    mgr_dst = CheckpointManager(
        save_dir=str(dst_dir),
        config=c02_cfg,
        config_sha256=compute_config_hash(c02_cfg),
        labeled_split_sha256="split_l_ok",
        unlabeled_split_sha256="split_u_ok",
        init_backbone_sha256="bb_ok",
        env_metadata={},
    )
    loaded = mgr_dst.load_external_seed_checkpoint(
        seed_ckpt_path=mgr_src.best_student_path,
        model=m_dst,
        model_ema=m_dst,
        optimizer=opt_dst,
        grad_scaler=None,
    )
    assert int(loaded["epoch"]) == 51
    assert loaded["_is_external_seed"] is True
    assert not os.path.exists(mgr_dst.latest_path), "Loading external seed must not pollute save_dir before epoch end!"

    # Mismatched split SHA-256 MUST be rejected
    mgr_bad_split = CheckpointManager(
        save_dir=str(tmp_path / "bad"),
        config=c02_cfg,
        config_sha256=compute_config_hash(c02_cfg),
        labeled_split_sha256="WRONG_SPLIT_HASH",
        unlabeled_split_sha256="split_u_ok",
        init_backbone_sha256="bb_ok",
        env_metadata={},
    )
    with pytest.raises(RuntimeError, match="Data split mismatch"):
        mgr_bad_split.load_external_seed_checkpoint(
            seed_ckpt_path=mgr_src.best_student_path,
            model=m_dst,
            model_ema=m_dst,
            optimizer=opt_dst,
            grad_scaler=None,
        )
