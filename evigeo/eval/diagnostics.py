"""
Pre-training & post-training scientific diagnostics on permitted validation / labeled data.
STRICTLY operates on the official validation set (NEVER touching unlabeled training ground-truth!).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from util.classes import CLASSES


@torch.no_grad()
def run_validation_pseudo_label_diagnostics(
    teacher_model: nn.Module,
    student_model: Optional[nn.Module],
    val_loader,
    cfg: Dict[str, Any],
    device: torch.device,
    conf_thresh: float = 0.95,
    max_images: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluate pseudo-label precision, coverage, class-wise acceptance rate, and Teacher-Student
    disagreement on the permitted validation set (500 images).
    """
    teacher_model.eval()
    if student_model is not None:
        student_model.eval()

    nclass = int(cfg["nclass"])
    ignore_index = int(cfg.get("ignore_index", 255))
    grid = int(cfg["crop_size"])
    cls_names = CLASSES.get(cfg["dataset"], [f"class_{i}" for i in range(nclass)])

    cls_gt_total = np.zeros(nclass, dtype=np.int64)
    cls_pred_total = np.zeros(nclass, dtype=np.int64)
    cls_accepted_total = np.zeros(nclass, dtype=np.int64)
    cls_accepted_correct = np.zeros(nclass, dtype=np.int64)

    ts_disagree_pixels = 0
    total_valid = 0

    for idx, (img, mask, _id) in enumerate(val_loader):
        if max_images is not None and idx >= max_images:
            break

        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True).long()
        bsz, _, h, w = img.shape

        def _sliding_probs(net: nn.Module) -> torch.Tensor:
            acc = torch.zeros((bsz, nclass, h, w), dtype=torch.float32, device=device)
            cnt = torch.zeros((bsz, 1, h, w), dtype=torch.float32, device=device)
            r = 0
            while r < h:
                c = 0
                while c < w:
                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=(device.type == "cuda"),
                    ):
                        out = net(img[:, :, r : r + grid, c : c + grid])
                    acc[:, :, r : r + grid, c : c + grid] += F.softmax(out.float(), dim=1)
                    cnt[:, :, r : r + grid, c : c + grid] += 1.0
                    if c == w - grid:
                        break
                    c = min(c + int(grid * 2 / 3), w - grid)
                if r == h - grid:
                    break
                r = min(r + int(grid * 2 / 3), h - grid)
            return acc / cnt.clamp_min(1.0)

        probs_t = _sliding_probs(teacher_model)
        conf_t, pred_t = probs_t.max(dim=1)
        valid = mask.ne(ignore_index) & mask.ge(0) & mask.lt(nclass)
        n_v = int(valid.sum().item())
        if n_v == 0:
            continue
        total_valid += n_v

        if student_model is not None:
            probs_s = _sliding_probs(student_model)
            pred_s = probs_s.argmax(dim=1)
            ts_disagree_pixels += int((pred_t[valid].ne(pred_s[valid])).sum().item())

        gt_v = mask[valid]
        pr_v = pred_t[valid]
        cf_v = conf_t[valid]
        acc_mask = cf_v.ge(conf_thresh)

        for c_i in range(nclass):
            cls_gt_total[c_i] += int(gt_v.eq(c_i).sum().item())
            pred_c = pr_v.eq(c_i)
            cls_pred_total[c_i] += int(pred_c.sum().item())
            accepted_c = pred_c & acc_mask
            cls_accepted_total[c_i] += int(accepted_c.sum().item())
            cls_accepted_correct[c_i] += int((accepted_c & gt_v.eq(c_i)).sum().item())

    per_class_diag: Dict[str, Dict[str, float]] = {}
    for c_i in range(nclass):
        p_tot = max(1, int(cls_pred_total[c_i]))
        a_tot = int(cls_accepted_total[c_i])
        g_tot = max(1, int(cls_gt_total[c_i]))
        per_class_diag[cls_names[c_i]] = {
            "acceptance_rate_given_pred": round(float(a_tot / p_tot), 4),
            "pseudo_precision_at_thresh": round(float(cls_accepted_correct[c_i] / max(1, a_tot)), 4)
            if a_tot > 0
            else 0.0,
            "gt_recall_at_thresh": round(float(cls_accepted_correct[c_i] / g_tot), 4),
            "gt_pixel_share": round(float(cls_gt_total[c_i] / max(1, total_valid)), 5),
        }

    overall_accept = float(cls_accepted_total.sum() / max(1, total_valid))
    overall_precision = float(cls_accepted_correct.sum() / max(1, cls_accepted_total.sum()))

    return {
        "conf_thresh": conf_thresh,
        "overall_acceptance_coverage": round(overall_accept, 5),
        "overall_pseudo_label_precision": round(overall_precision, 5),
        "teacher_student_disagreement_rate": round(float(ts_disagree_pixels / max(1, total_valid)), 5)
        if student_model is not None
        else None,
        "per_class_diagnostics": per_class_diag,
    }
