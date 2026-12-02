"""
Optional Candidate B Module: Lightweight Slow-EMA Temporal Disagreement Gate.

Off by default (`temporal_anchor.enabled: False`) unless pilot diagnostics indicate additional
confirmation-bias benefit beyond zero-forward-pass `EADR` dual-stream agreement.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class SlowEMATemporalAnchor(nn.Module):
    """Maintains an optional slow-moving historical teacher anchor (`decay=0.9992`)."""

    def __init__(self, base_teacher: nn.Module, cfg_ta: Dict[str, Any]) -> None:
        super().__init__()
        self.enabled = bool(cfg_ta.get("enabled", False))
        self.slow_decay = float(cfg_ta.get("slow_ema_decay", 0.9992))
        self.disagreement_penalty = float(cfg_ta.get("disagreement_penalty", 0.3))
        if self.enabled:
            self.anchor_model: Optional[nn.Module] = deepcopy(base_teacher)
            self.anchor_model.eval()
            for p in self.anchor_model.parameters():
                p.requires_grad_(False)
        else:
            self.anchor_model = None

    @torch.no_grad()
    def update(self, student_model: nn.Module) -> None:
        if not self.enabled or self.anchor_model is None:
            return
        for p_s, p_a in zip(student_model.parameters(), self.anchor_model.parameters()):
            p_a.copy_(p_a * self.slow_decay + p_s.detach() * (1.0 - self.slow_decay))

    @torch.no_grad()
    def compute_temporal_factor(self, img_u_w: torch.Tensor, mask_w: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.anchor_model is None:
            return torch.ones_like(mask_w, dtype=torch.float32)
        pred_hist = self.anchor_model(img_u_w)
        mask_hist = pred_hist.argmax(dim=1)
        agree = mask_hist.eq(mask_w)
        return torch.where(
            agree,
            torch.ones_like(mask_w, dtype=torch.float32),
            torch.full_like(mask_w, 1.0 - self.disagreement_penalty, dtype=torch.float32),
        )
