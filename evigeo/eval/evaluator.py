"""
GPU-accelerated Cityscapes evaluator computing:
  - Exact sliding-window mIoU & per-class IoU (100% parity with upstream `supervised.evaluate`)
  - Boundary IoU (morphological transition band)
  - Autonomous-driving Small/Thin-Object mIoU & Rare/Ambiguous Tail mIoU
  - Expected Calibration Error (ECE) & Risk-Coverage Curve (pseudo-label precision vs coverage)
  - Full K x K Confusion Matrix
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from util.classes import CLASSES


CITYSCAPES_SMALL_THIN_INDICES = [5, 6, 7, 11, 12, 17, 18]  # pole, t-light, t-sign, person, rider, moto, bike
CITYSCAPES_TAIL_AMBIG_INDICES = [3, 4, 9, 12, 14, 15, 16, 17]  # wall, fence, terrain, rider, truck, bus, train, moto
RISK_COVERAGE_THRESHOLDS = [0.0, 0.50, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99]


def _extract_valid_boundary_mask(
    mask: torch.Tensor,
    ignore_index: int = 255,
    dilation_px: int = 3,
) -> torch.Tensor:
    """
    Identify ground-truth semantic transition band of radius `dilation_px`,
    excluding transitions caused solely by `ignore_index=255` borders.
    """
    valid = mask.ne(ignore_index)
    if int(valid.sum().item()) == 0:
        return torch.zeros_like(valid)

    k = 2 * dilation_px + 1
    m_for_max = torch.where(valid, mask, torch.full_like(mask, -1)).float().unsqueeze(1)
    m_for_min = torch.where(valid, mask, torch.full_like(mask, 1000)).float().unsqueeze(1)

    local_max = F.max_pool2d(m_for_max, kernel_size=k, stride=1, padding=dilation_px).squeeze(1)
    local_min = (-F.max_pool2d(-m_for_min, kernel_size=k, stride=1, padding=dilation_px)).squeeze(1)

    return valid & local_max.ge(0) & local_min.lt(1000) & local_max.ne(local_min)


@torch.no_grad()
def evaluate_segmentation(
    model: nn.Module,
    loader,
    cfg: Dict[str, Any],
    device: Optional[torch.device] = None,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluate segmentation model on all validation images (no DistributedSampler duplicate padding).
    """
    t0 = time.time()
    was_training = model.training
    model.eval()

    if device is None:
        device = next(model.parameters()).device

    nclass = int(cfg["nclass"])
    ignore_index = int(cfg.get("ignore_index", 255))
    eval_cfg = cfg.get("eval", {})
    mode = str(eval_cfg.get("eval_mode", "sliding_window" if cfg["dataset"] == "cityscapes" else "original"))
    multiplier = eval_cfg.get("multiplier", 14)
    compute_bnd = bool(eval_cfg.get("compute_boundary_iou", True))
    bnd_px = int(eval_cfg.get("boundary_dilation_px", 3))
    compute_cal = bool(eval_cfg.get("compute_calibration", True))
    n_bins = int(eval_cfg.get("ece_bins", 15))

    conf_mat = torch.zeros((nclass, nclass), dtype=torch.int64, device=device)
    bnd_conf_mat = torch.zeros((nclass, nclass), dtype=torch.int64, device=device)

    bin_total = torch.zeros(n_bins, dtype=torch.int64, device=device)
    bin_correct = torch.zeros(n_bins, dtype=torch.int64, device=device)
    bin_conf_sum = torch.zeros(n_bins, dtype=torch.float64, device=device)

    rc_kept = torch.zeros(len(RISK_COVERAGE_THRESHOLDS), dtype=torch.int64, device=device)
    rc_correct = torch.zeros(len(RISK_COVERAGE_THRESHOLDS), dtype=torch.int64, device=device)
    total_valid_pixels = 0

    amp_enabled = bool(use_amp and device.type == "cuda" and amp_dtype != torch.float32)

    for b_idx, (img, mask, _id) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break

        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True).long()

        if mode == "sliding_window":
            grid = int(cfg["crop_size"])
            bsz, _, h, w = img.shape
            prob_sum = torch.zeros((bsz, nclass, h, w), dtype=torch.float32, device=device)
            count_map = torch.zeros((bsz, 1, h, w), dtype=torch.float32, device=device)

            row = 0
            while row < h:
                col = 0
                while col < w:
                    crop_in = img[:, :, row : row + grid, col : col + grid]
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        logits_tile = model(crop_in)
                    prob_sum[:, :, row : row + grid, col : col + grid] += F.softmax(logits_tile.float(), dim=1)
                    count_map[:, :, row : row + grid, col : col + grid] += 1.0
                    if col == w - grid:
                        break
                    col = min(col + int(grid * 2 / 3), w - grid)
                if row == h - grid:
                    break
                row = min(row + int(grid * 2 / 3), h - grid)

            probs = prob_sum / count_map.clamp_min(1.0)
        elif mode == "original":
            ori_h, ori_w = img.shape[-2:]
            inp = img
            if multiplier is not None:
                if multiplier == 512:
                    new_h, new_w = 512, 512
                else:
                    new_h = int(ori_h / multiplier + 0.5) * multiplier
                    new_w = int(ori_w / multiplier + 0.5) * multiplier
                inp = F.interpolate(img, (new_h, new_w), mode="bilinear", align_corners=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(inp)
            logits_fp32 = logits.float()
            if multiplier is not None:
                logits_fp32 = F.interpolate(logits_fp32, (ori_h, ori_w), mode="bilinear", align_corners=True)
            probs = F.softmax(logits_fp32, dim=1)
        else:
            raise ValueError(f"Unsupported evaluation mode='{mode}'")

        conf, pred = probs.max(dim=1)
        valid = mask.ne(ignore_index) & mask.ge(0) & mask.lt(nclass)
        n_val = int(valid.sum().item())
        if n_val == 0:
            continue
        total_valid_pixels += n_val

        gt_v = mask[valid]
        pr_v = pred[valid]
        cf_v = conf[valid]

        flat_pairs = gt_v * nclass + pr_v
        conf_mat += torch.bincount(flat_pairs, minlength=nclass * nclass).reshape(nclass, nclass)

        if compute_bnd:
            bnd_mask = _extract_valid_boundary_mask(mask, ignore_index=ignore_index, dilation_px=bnd_px) & valid
            if int(bnd_mask.sum().item()) > 0:
                bnd_pairs = mask[bnd_mask] * nclass + pred[bnd_mask]
                bnd_conf_mat += torch.bincount(bnd_pairs, minlength=nclass * nclass).reshape(nclass, nclass)

        if compute_cal:
            correct_v = pr_v.eq(gt_v)
            bin_idx = torch.clamp((cf_v * n_bins).long(), 0, n_bins - 1)
            bin_total += torch.bincount(bin_idx, minlength=n_bins)
            bin_correct += torch.bincount(bin_idx, weights=correct_v.float(), minlength=n_bins).long()
            bin_conf_sum += torch.bincount(bin_idx, weights=cf_v.double(), minlength=n_bins)

            for t_i, tau in enumerate(RISK_COVERAGE_THRESHOLDS):
                sel = cf_v.ge(tau)
                rc_kept[t_i] += sel.sum()
                rc_correct[t_i] += (correct_v & sel).sum()

    if was_training:
        model.train()

    cm_np = conf_mat.cpu().numpy().astype(np.float64)
    intersection = np.diag(cm_np)
    union = cm_np.sum(axis=1) + cm_np.sum(axis=0) - intersection
    iou_class = intersection / (union + 1e-10) * 100.0
    miou = float(np.mean(iou_class))

    cls_names = CLASSES.get(cfg["dataset"], [f"class_{i}" for i in range(nclass)])
    per_class_dict = {cls_names[i]: round(float(iou_class[i]), 3) for i in range(nclass)}

    small_obj_miou = None
    tail_miou = None
    if cfg["dataset"] == "cityscapes" and nclass == 19:
        small_obj_miou = round(float(np.mean(iou_class[CITYSCAPES_SMALL_THIN_INDICES])), 3)
        tail_miou = round(float(np.mean(iou_class[CITYSCAPES_TAIL_AMBIG_INDICES])), 3)

    boundary_miou = None
    if compute_bnd:
        bcm_np = bnd_conf_mat.cpu().numpy().astype(np.float64)
        b_inter = np.diag(bcm_np)
        b_union = bcm_np.sum(axis=1) + bcm_np.sum(axis=0) - b_inter
        present = b_union > 0
        boundary_miou = (
            round(float(np.mean((b_inter[present] / (b_union[present] + 1e-10)) * 100.0)), 3)
            if np.any(present)
            else 0.0
        )

    ece = None
    risk_coverage: List[Dict[str, float]] = []
    if compute_cal and total_valid_pixels > 0:
        bt = bin_total.cpu().numpy().astype(np.float64)
        bc = bin_correct.cpu().numpy().astype(np.float64)
        bs = bin_conf_sum.cpu().numpy().astype(np.float64)
        non_empty = bt > 0
        ece_val = 0.0
        if np.any(non_empty):
            acc_b = bc[non_empty] / bt[non_empty]
            conf_b = bs[non_empty] / bt[non_empty]
            ece_val = float(np.sum((bt[non_empty] / float(total_valid_pixels)) * np.abs(acc_b - conf_b)) * 100.0)
        ece = round(ece_val, 4)

        rk_np = rk_arr = rc_kept.cpu().numpy().astype(np.float64)
        rc_np = rc_correct.cpu().numpy().astype(np.float64)
        del rk_arr
        for t_i, tau in enumerate(RISK_COVERAGE_THRESHOLDS):
            kept_n = rk_np[t_i]
            cov = float(kept_n / float(total_valid_pixels))
            prec = float(rc_np[t_i] / kept_n) if kept_n > 0 else 1.0
            risk_coverage.append(
                {
                    "threshold": tau,
                    "coverage": round(cov, 5),
                    "precision": round(prec, 5),
                    "selective_risk": round(1.0 - prec, 5),
                }
            )

    return {
        "mIoU": round(miou, 4),
        "iou_class_list": [round(float(x), 4) for x in iou_class.tolist()],
        "per_class_iou": per_class_dict,
        "boundary_mIoU": boundary_miou,
        "small_obj_mIoU": small_obj_miou,
        "tail_mIoU": tail_miou,
        "ece_percent": ece,
        "risk_coverage": risk_coverage,
        "confusion_matrix": conf_mat.cpu().tolist(),
        "total_valid_pixels": total_valid_pixels,
        "eval_duration_sec": round(time.time() - t0, 2),
    }
