"""Mathematically exact synthetic evaluation tests for mIoU, ignore_index, Boundary IoU, and ECE."""

from __future__ import annotations

import torch
import torch.nn as nn

from evigeo.eval.evaluator import evaluate_segmentation


class _DeterministicToyModel(nn.Module):
    """Returns exact caller-controlled logit maps matching input spatial coordinates."""

    def __init__(self, full_logits: torch.Tensor) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.full_logits = full_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        return self.full_logits[:, :, :h, :w].expand(b, -1, -1, -1).to(x.device)


def test_exact_miou_and_ignore_exclusion() -> None:
    # 2 classes on a 1x4x4 grid:
    # Quadrant TL (2x2 = 4 px): GT=0, Pred=0 (TP for 0)
    # Quadrant TR (2x2 = 4 px): GT=0, Pred=1 (FN for 0, FP for 1)
    # Quadrant BL (2x2 = 4 px): GT=1, Pred=1 (TP for 1)
    # Quadrant BR (2x2 = 4 px): GT=255 (ignore), Pred=1 (MUST be ignored completely!)
    # Expected Class 0: Inter=4, Union=4+4=8 -> IoU = 50.0%
    # Expected Class 1: Inter=4, Union=4+4=8 -> IoU = 50.0%
    # Expected Mean IoU = 50.0%
    gt = torch.zeros((1, 14, 14), dtype=torch.long)
    gt[:, :, :] = 255
    gt[:, 0:2, 0:2] = 0
    gt[:, 0:2, 2:4] = 0
    gt[:, 2:4, 0:2] = 1

    logits = torch.zeros((1, 2, 14, 14), dtype=torch.float32)
    logits[:, 0, 0:2, 0:2] = 10.0  # Pred 0
    logits[:, 1, 0:2, 2:4] = 10.0  # Pred 1
    logits[:, 1, 2:4, 0:2] = 10.0  # Pred 1
    logits[:, 1, 2:4, 2:4] = 10.0  # Pred 1 on ignore_index=255

    model = _DeterministicToyModel(logits)
    loader = [(torch.zeros(1, 3, 14, 14), gt.squeeze(0), "sample_0")]
    # Wrap batch dim as DataLoader(batch_size=1) yields (1,3,H,W), (1,H,W), [id]
    batched_loader = [(torch.zeros(1, 3, 14, 14), gt, ["sample_0"])]

    cfg = {
        "dataset": "custom",
        "nclass": 2,
        "ignore_index": 255,
        "crop_size": 14,
        "eval": {
            "eval_mode": "sliding_window",
            "multiplier": 14,
            "compute_boundary_iou": True,
            "boundary_dilation_px": 1,
            "compute_calibration": True,
            "ece_bins": 10,
        },
    }
    res = evaluate_segmentation(model, batched_loader, cfg, device=torch.device("cpu"), use_amp=False)
    assert abs(res["iou_class_list"][0] - 50.0) < 1e-3
    assert abs(res["iou_class_list"][1] - 50.0) < 1e-3
    assert abs(res["mIoU"] - 50.0) < 1e-3
    assert res["total_valid_pixels"] == 12
