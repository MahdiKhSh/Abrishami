"""Mathematical, architectural, and resume verification tests for EviGeo-SSL v2 (ProtoGeo-SSL)."""

from __future__ import annotations

import os
import pytest
import torch
import torch.nn as nn

from evigeo.checkpoint_manager import CheckpointManager, load_checkpoint_for_eval
from evigeo.config_schema import DEFAULT_CONFIG, compute_config_hash, load_experiment_config, validate_config
from evigeo.losses.metric_aligned_loss import (
    PresentClassSoftIoULoss,
    compute_double_verified_unsup_loss,
)
from evigeo.methods.feature_distillation import HighResFeatureDistillation
from evigeo.methods.prototype_reliability import DualSpacePrototypeReliability
from evigeo.methods.structure_mix import StructureGroundedMix
from evigeo.models.evigeo_dpt import AsymmetricFeaturePredictor, EviGeoDPT, MODEL_CONFIGS


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_present_class_soft_iou_analytical_and_gradients() -> None:
    loss_fn = PresentClassSoftIoULoss(nclass=19, ignore_index=255, min_pixels=8, smooth=1.0)

    # 1. Near-perfect logits -> Soft-IoU loss near 0 (including BF16 input stability)
    target = torch.zeros((2, 16, 16), dtype=torch.long)
    target[:, 0:4, 0:4] = 6  # small 'traffic light' region (16 px per sample = 32 px >= min_pixels)
    logits_perf = torch.full((2, 19, 16, 16), -20.0, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        logits_perf[:, 0] = 20.0
        logits_perf[:, 0, 0:4, 0:4] = -20.0
        logits_perf[:, 6, 0:4, 0:4] = 20.0
    l_perf = loss_fn(logits_perf, target)
    assert l_perf.dtype == torch.float32
    assert torch.isfinite(l_perf) and float(l_perf.item()) < 1e-4

    # 2. Small class receives substantial gradient alongside dominant road class
    logits_rand = torch.zeros((2, 19, 16, 16), requires_grad=True)
    l_rand = loss_fn(logits_rand, target)
    l_rand.backward()
    assert logits_rand.grad is not None and torch.isfinite(logits_rand.grad).all()
    grad_small_px = float(logits_rand.grad[:, 6, 0:4, 0:4].abs().mean().item())
    grad_large_px = float(logits_rand.grad[:, 0, 4:, 4:].abs().mean().item())
    assert grad_small_px > grad_large_px, "Per-pixel Soft-IoU gradient must emphasize small class over vast background!"

    # 3. All-ignore (255) safety
    logits_ign = torch.randn((2, 19, 8, 8), requires_grad=True)
    all_ign = torch.full((2, 8, 8), 255, dtype=torch.long)
    l_ign = loss_fn(logits_ign, all_ign)
    assert float(l_ign.item()) == 0.0
    l_ign.backward()
    assert logits_ign.grad is not None and torch.isfinite(logits_ign.grad).all()


def test_double_verified_unsup_loss_caps_outliers_and_mines_hard() -> None:
    # Case A: Exact 512-pixel analytical test with equal-value tie plateau + outlier exclusion
    #   432 easy pixels @ CE = 0.01
    #    72 hard pixels @ CE = 1.20 (>= hard_thresh_ce = 0.3567)
    #     8 outliers    @ CE = 9.00 (> max_ce_cap = 3.5 -> excluded from hard mining!)
    # With min_kept = 80, ref_pixels = 512:
    #   Must select ALL 72 hard pixels + EXACTLY 8 top-fill easy pixels = 80 pixels!
    #   Expected loss_u_hard = (72 * 1.20 + 8 * 0.01) / 80 = 86.48 / 80 = 1.081
    data = torch.full((2, 16, 16), 0.01, dtype=torch.float32)
    data[:, 2:8, 2:8] = 1.20   # 2 * 6 * 6 = 72 pixels
    data[:, 10:12, 10:12] = 9.00  # 2 * 2 * 2 = 8 pixels
    pix_in = data.clone().requires_grad_(True)

    weights = torch.ones((2, 16, 16), dtype=torch.float32)
    valid = torch.ones((2, 16, 16), dtype=torch.bool)
    dv = torch.ones((2, 16, 16), dtype=torch.bool)

    loss_comb, stats = compute_double_verified_unsup_loss(
        pix_in,
        weights,
        valid,
        dv,
        hard_blend=0.35,
        hard_thresh_ce=0.3567,
        min_kept=80,
        ref_pixels=512,
        max_ce_cap=3.5,
    )
    assert torch.isfinite(loss_comb)
    assert abs(stats["loss_u_global"] - 0.3178125) < 1e-6
    assert abs(stats["loss_u_hard"] - 1.081) < 1e-5, f"Expected exact 1.081 hard loss, got {stats['loss_u_hard']}"
    assert abs(stats["hard_kept_ratio"] - (80.0 / 512.0)) < 1e-6, (
        f"Expected exact 80/512=0.15625 kept ratio on tie plateau, got {stats['hard_kept_ratio']}"
    )

    loss_comb.backward()
    assert pix_in.grad is not None and torch.isfinite(pix_in.grad).all()
    # Outliers MUST receive zero hard-mining gradient (only global 0.65 / 512)
    expected_outlier_grad = 0.65 / 512.0
    expected_hard_grad = (0.65 / 512.0) + (0.35 / 80.0)
    assert torch.allclose(pix_in.grad[:, 10:12, 10:12], torch.full((2, 2, 2), expected_outlier_grad), atol=1e-7)
    assert torch.allclose(pix_in.grad[:, 2:8, 2:8], torch.full((2, 6, 6), expected_hard_grad), atol=1e-7)

    # Case B: Abundant hard pixels (n_hard = 120 > min_kept = 80) -> keeps ALL 120 hard pixels, 0 easy, 0 outliers
    data_abundant = torch.full((2, 16, 16), 0.01, dtype=torch.float32)
    data_abundant[:, 0:15, 0:4] = 1.50  # 2 * 15 * 4 = 120 hard pixels
    data_abundant[:, 15, 0:4] = 9.00    # 2 * 1 * 4 = 8 outlier pixels
    pix_ab = data_abundant.requires_grad_(True)
    _, stats_ab = compute_double_verified_unsup_loss(
        pix_ab,
        weights,
        valid,
        dv,
        hard_blend=0.35,
        hard_thresh_ce=0.3567,
        min_kept=80,
        ref_pixels=512,
        max_ce_cap=3.5,
    )
    assert abs(stats_ab["hard_kept_ratio"] - (120.0 / 512.0)) < 1e-6
    assert abs(stats_ab["loss_u_hard"] - 1.50) < 1e-5

    # Case C: Sparse early-step verified pool (n_cand = 10 << min_kept = 80) -> normalized by eff_min_kept=80 (no spike!)
    dv_sparse = torch.zeros((2, 16, 16), dtype=torch.bool)
    dv_sparse[0, 0, :10] = True
    pix_sp = torch.ones((2, 16, 16), dtype=torch.float32, requires_grad=True)
    _, stats_sp = compute_double_verified_unsup_loss(
        pix_sp,
        weights,
        valid,
        dv_sparse,
        hard_blend=0.35,
        hard_thresh_ce=0.3567,
        min_kept=80,
        ref_pixels=512,
        max_ce_cap=3.5,
    )
    assert abs(stats_sp["loss_u_hard"] - (10.0 / 80.0)) < 1e-6

    # Case D: BF16 all-zero tie plateau + empty valid/candidate masks
    bf16_zeros = torch.zeros((2, 16, 16), dtype=torch.bfloat16, requires_grad=True)
    l_bf16, stats_bf16 = compute_double_verified_unsup_loss(
        bf16_zeros,
        weights,
        valid,
        dv,
        hard_blend=0.35,
        hard_thresh_ce=0.3567,
        min_kept=80,
        ref_pixels=512,
        max_ce_cap=3.5,
    )
    assert l_bf16.dtype == torch.float32 and float(l_bf16.item()) == 0.0
    assert abs(stats_bf16["hard_kept_ratio"] - (80.0 / 512.0)) < 1e-6

    empty_valid = torch.zeros((2, 16, 16), dtype=torch.bool)
    l_empty, stats_empty = compute_double_verified_unsup_loss(bf16_zeros, weights, empty_valid, dv)
    assert float(l_empty.item()) == 0.0 and stats_empty["hard_kept_ratio"] == 0.0


def test_dpr_zero_suppression_prototype_recovery_and_pole_rescue() -> None:
    dpr = DualSpacePrototypeReliability(
        nclass=19,
        feat_dim=32,
        cfg_dpr={
            "enabled": True,
            "proto_temp": 0.10,
            "min_labeled_px": 2,
            "sup_proto_weight": 0.10,
            "tau_base": 0.95,
            "tau_recover_base": 0.80,
            "tau_min": 0.68,
            "min_recover_weight": 0.55,
            "warmup_epochs": 0,
            "use_debiased_soft_targets": True,
            "proto_blend_beta": 0.30,
            "sharpen_temp": 0.50,
        },
    )

    # Construct orthogonal unit prototypes for class 2 ('building') and class 5 ('pole')
    feat_x = torch.zeros((1, 32, 8, 8), requires_grad=True)
    fx_data = feat_x.detach().clone()
    fx_data[:, 0, :4, :] = 5.0  # class 2 along dim 0
    fx_data[:, 1, 4:, :] = 5.0  # class 5 along dim 1
    feat_x_in = fx_data.requires_grad_(True)

    mask_x = torch.full((1, 16, 16), 2, dtype=torch.long)
    mask_x[:, 8:, :] = 5

    dpr.update_prototypes_from_labeled(feat_x_in, mask_x)
    assert bool(dpr.proto_initialized[2].item()) and bool(dpr.proto_initialized[5].item())
    assert not bool(dpr.proto_initialized[16].item())  # 'train' unseen -> remains False
    assert torch.allclose(dpr.prototypes[2].norm(p=2), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(dpr.prototypes[5].norm(p=2), torch.tensor(1.0), atol=1e-5)

    # Supervised spherical prototype loss must be finite & differentiable
    l_proto = dpr.compute_supervised_proto_loss(feat_x_in, mask_x)
    assert torch.isfinite(l_proto) and float(l_proto.item()) >= 0.0
    l_proto.backward()
    assert feat_x_in.grad is not None and torch.isfinite(feat_x_in.grad).all()

    # Test boundary pole rescue & zero-suppression recovery on unlabeled weak view:
    logits_w = torch.full((1, 19, 16, 16), -15.0)
    logits_w[:, 2, :8, :] = 6.0  # confident building
    logits_w[:, 5, 9:, :] = 1.6  # sub-threshold pole (conf ~ 0.832 < 0.95)
    logits_w[:, 2, 9:, :] = 0.0
    # Eroded boundary row 8: classifier slightly prefers building (0.525 vs 0.475)
    logits_w[:, 2, 8, :] = 0.10
    logits_w[:, 5, 8, :] = 0.00

    feat_u_w = torch.zeros((1, 32, 8, 8))
    feat_u_w[:, 0, :4, :] = 5.0
    feat_u_w[:, 1, 4:, :] = 5.0  # rows 8..15 at 16x16 map to strong pole prototype
    ign = torch.zeros((1, 16, 16), dtype=torch.long)
    ign[0, 15, 15] = 255  # verify ignore pixel handling

    sig = dpr.extract_teacher_signals(logits_w, feat_u_w, ign, epoch=3, update_stats=True)
    # Row 8 must be rescued from building (2) to pole (5) AND marked as bnd_rescue_w
    assert bool((sig["mask_w"][0, 8, :] == 5).all().item()), "Prototype de-biasing failed to rescue thin pole edge!"
    assert bool(sig["bnd_rescue_w"][0, 8, :].all().item())
    assert bool(sig["proto_agree_w"][0, 8, :].all().item())

    pred_s = torch.randn((1, 19, 16, 16), dtype=torch.bfloat16, requires_grad=True)
    gt_paste = torch.zeros((1, 16, 16), dtype=torch.bool)
    mask_with_ign = sig["mask_w"].clone()
    mask_with_ign[0, 15, 15] = 255  # verify 255 in mask_cm never triggers index error

    w, pix_l, dv, stats = dpr.compute_stream_weights_and_pixel_loss(
        epoch=3,
        pred_u_s=pred_s,
        mask_cm=mask_with_ign,
        conf_cm=sig["conf_w"],
        sem_bnd_cm=sig["sem_bnd_w"],
        proto_agree_cm=sig["proto_agree_w"],
        proto_top2_cm=sig["proto_top2_w"],
        proto_target_prob_cm=sig["proto_target_prob_w"],
        q_cm_bf16=sig["q_w_bf16"],
        ign_cm=ign,
        gt_paste_mask=gt_paste,
        consensus_agree_cm=sig["consensus_agree_w"],
        bnd_rescue_cm=sig["bnd_rescue_w"],
    )
    # 1. Zero-suppression check: confident building interior retains exact weight 1.0
    assert torch.allclose(w[0, 0, :], torch.ones_like(w[0, 0, :]))
    # 2. Rescued boundary row 8 receives non-zero soft supervision (w == 0.55) but stays out of hard-mining dv!
    assert torch.allclose(w[0, 8, :], torch.full_like(w[0, 8, :], 0.55), atol=1e-5)
    assert not bool(dv[0, 8, :].any().item())
    # 3. Sub-threshold consensus pole interior (row 12) is recovered AND double-verified!
    assert bool((w[0, 12, :] >= 0.55).all().item())
    assert bool(dv[0, 12, :].all().item())
    # 4. Ignored pixel (15, 15) has exact 0.0 weight and False dv
    assert float(w[0, 15, 15].item()) == 0.0 and not bool(dv[0, 15, 15].item())
    assert stats["recovered_pixel_ratio"] > 0.0

    (pix_l * w).mean().backward()
    assert pred_s.grad is not None and torch.isfinite(pred_s.grad).all()


def test_sgmix_zero_unlabeled_leakage_and_paste_invariants() -> None:
    sgmix = StructureGroundedMix(
        nclass=19,
        cfg_sgmix={
            "enabled": True,
            "mix_prob": 1.0,
            "max_classes_per_sample": 2,
            "min_class_pixels": 16,
            "max_paste_fraction": 0.40,
            "photometric_match": True,
        },
    )
    img_x = torch.randn((2, 3, 32, 32), dtype=torch.bfloat16)
    mask_x = torch.zeros((2, 32, 32), dtype=torch.long)  # road (0) -> non-target!
    mask_x[:, 4:12, 4:12] = 12  # rider (12) -> 64 px target class!

    img_u_s2 = torch.randn((2, 3, 32, 32), dtype=torch.bfloat16)
    mask_cm2 = torch.full((2, 32, 32), 2, dtype=torch.long)
    ign_cm2 = torch.full((2, 32, 32), 255, dtype=torch.long)
    mask_w = torch.zeros((2, 32, 32), dtype=torch.long)
    ign_w = torch.zeros((2, 32, 32), dtype=torch.long)

    s2_out, m2_out, ign2_out, gt_paste2, ratio = sgmix.maybe_mix_stream2(
        img_x=img_x,
        mask_x=mask_x,
        img_u_s2=img_u_s2,
        mask_cm2=mask_cm2,
        ign_cm2=ign_cm2,
        mask_w=mask_w,
        ignore_mask=ign_w,
    )
    assert s2_out.dtype == torch.bfloat16
    assert ratio > 0.0
    assert bool(gt_paste2[:, 4:12, 4:12].all().item())
    assert not bool(gt_paste2[:, 20:, 20:].any().item()), "Non-target road pixels must never be pasted!"
    assert bool((m2_out[gt_paste2] == 12).all().item())
    assert bool((ign2_out[gt_paste2] == 0).all().item())
    assert torch.isfinite(s2_out.float()).all()


def test_hr_feat_distill_identity_init_and_seam_masking() -> None:
    pred_head = AsymmetricFeaturePredictor(in_features=32, hidden_dim=16)
    x = torch.randn((2, 32, 16, 16), requires_grad=True)
    y = pred_head(x)
    # Zero-initialized output conv guarantees exact identity startup at Step 0
    assert torch.allclose(y, x, atol=1e-6)

    fd = HighResFeatureDistillation(
        {"enabled": True, "loss_weight": 0.15, "boundary_focus": 1.5, "warmup_epochs": 2}
    )
    assert abs(fd.get_effective_weight(0) - 0.05) < 1e-6
    assert abs(fd.get_effective_weight(2) - 0.15) < 1e-6

    f_s1 = pred_head(torch.randn((2, 32, 16, 16), dtype=torch.bfloat16, requires_grad=True))
    f_s2 = pred_head(torch.randn((2, 32, 16, 16), dtype=torch.bfloat16, requires_grad=True))
    f_w = torch.randn((2, 32, 16, 16), dtype=torch.bfloat16)
    box1 = torch.zeros((2, 28, 28), dtype=torch.long)
    box1[:, 8:20, 8:20] = 1
    box2 = torch.zeros((2, 28, 28), dtype=torch.long)
    ign = torch.zeros((2, 28, 28), dtype=torch.long)
    sbnd = torch.zeros((2, 28, 28))
    ent = torch.full((2, 28, 28), 0.2)
    gt_p2 = torch.zeros((2, 28, 28), dtype=torch.bool)
    gt_p2[:, :6, :6] = True

    loss_fd, cos_v = fd.compute_loss(
        pfeat_u_s1=f_s1,
        pfeat_u_s2=f_s2,
        feat_u_w=f_w,
        cutmix_box1=box1,
        cutmix_box2=box2,
        ign_cm1=ign,
        ign_cm2=ign,
        sem_bnd_w=sbnd,
        entropy_w=ent,
        gt_paste_mask2=gt_p2,
    )
    assert loss_fd.dtype == torch.float32
    assert torch.isfinite(loss_fd) and float(loss_fd.item()) >= 0.0
    assert -1.0 <= cos_v <= 1.0
    loss_fd.backward()
    assert pred_head.proj_out.weight.grad is not None and torch.isfinite(pred_head.proj_out.weight.grad).all()

    # All-ignore mask must return exact 0.0 connected to autograd
    all_ign = torch.full((2, 28, 28), 255, dtype=torch.long)
    loss_ign, _ = fd.compute_loss(
        pfeat_u_s1=f_s1,
        pfeat_u_s2=f_s2,
        feat_u_w=f_w,
        cutmix_box1=box1,
        cutmix_box2=box2,
        ign_cm1=all_ign,
        ign_cm2=all_ign,
        sem_bnd_w=sbnd,
        entropy_w=ent,
        gt_paste_mask2=gt_p2,
    )
    assert float(loss_ign.item()) == 0.0


def test_evigeo_v2_configs_and_eval_checkpoint_compatibility(tmp_path) -> None:
    p06_cfg = load_experiment_config(
        os.path.join(REPO_ROOT, "configs", "experiments", "p06_pilot10_evigeo_v2_base_1_16.yaml")
    )
    f06_cfg = load_experiment_config(
        os.path.join(REPO_ROOT, "configs", "experiments", "f06_full_evigeo_v2_base_1_16.yaml")
    )
    assert p06_cfg["research"]["method_variant"] == "evigeo_v2"
    assert p06_cfg["stop_at_epoch"] == 60
    assert p06_cfg["schedule_epochs"] == 180
    assert p06_cfg["seed"] == 2026
    assert f06_cfg["research"]["method_variant"] == "evigeo_v2"
    assert f06_cfg["epochs"] == 180

    # Baseline purity guard must also block accidental v2 module activation
    bad_v2_on_baseline = {
        **DEFAULT_CONFIG,
        "research": {
            **DEFAULT_CONFIG["research"],
            "method_variant": "baseline",
            "dpr": {**DEFAULT_CONFIG["research"]["dpr"], "enabled": True},
        },
    }
    with pytest.raises(ValueError, match="cannot enable active research modules"):
        validate_config(bad_v2_on_baseline)

    # Verify EviGeoDPT with feat_predictor saves cleanly and loads into pure 0-overhead eval DPT
    spec = MODEL_CONFIGS["small"]
    train_net = EviGeoDPT(
        encoder_size="small",
        nclass=19,
        features=int(spec["features"]),
        out_channels=list(spec["out_channels"]),
        enable_feat_predictor=True,
    )
    eval_net = EviGeoDPT(
        encoder_size="small",
        nclass=19,
        features=int(spec["features"]),
        out_channels=list(spec["out_channels"]),
        enable_feat_predictor=False,
    )
    mgr = CheckpointManager(
        save_dir=str(tmp_path),
        config=p06_cfg,
        config_sha256=compute_config_hash(p06_cfg),
        labeled_split_sha256="l_sha",
        unlabeled_split_sha256="u_sha",
        init_backbone_sha256="b_sha",
        env_metadata={},
    )
    opt = torch.optim.AdamW(train_net.parameters(), lr=1e-4)
    mgr.save_epoch(
        epoch=0,
        global_opt_step=35,
        model=train_net,
        model_ema=train_net,
        optimizer=opt,
        grad_scaler=None,
        student_miou=63.5,
        ema_miou=64.2,
        best_student_miou=63.5,
        best_ema_miou=64.2,
        best_student_epoch=0,
        best_ema_epoch=0,
        is_best_student=True,
        is_best_ema=True,
    )
    meta, branch = load_checkpoint_for_eval(eval_net, mgr.best_ema_path, target_branch="ema")
    assert branch == "model_ema"
    assert abs(float(meta["best_ema_miou"]) - 64.2) < 1e-4
