"""
Component 3: DecGradProj — Sub-Millisecond Terminal-Head Gradient Conflict Harmonization.

Inspired by POS (Sun et al., ICCV 2025), redesigned to avoid dual full-ViT backward passes:
  - Extracts exact supervised & unsupervised gradients wrt ONLY the terminal 1x1 classification
    layer (`head.scratch.output_conv[2]`, 2,451 scalars) via localized `torch.autograd.grad`.
  - Cost: < 0.2 ms, 0 extra ViT backward passes, 0 extra VRAM.
  - Supports `monitor_only=True` for pure zero-perturbation baseline conflict diagnostics!
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn


class TerminalHeadGradHarmonizer(nn.Module):
    """Monitors and optionally damps destructive classifier-head gradient conflicts."""

    def __init__(self, cfg_gh: Dict[str, Any]) -> None:
        super().__init__()
        self.enabled = bool(cfg_gh.get("enabled", False))
        self.monitor_only = bool(cfg_gh.get("monitor_only", False))
        self.conflict_damping_eta = float(cfg_gh.get("conflict_damping_eta", 0.5))
        self.min_unlabeled_scale = float(cfg_gh.get("min_unlabeled_scale", 0.5))
        self.ema_smoothing = float(cfg_gh.get("ema_smoothing", 0.9))

        self.register_buffer("ema_cos_sim", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def compute_scale_and_telemetry(
        self,
        loss_sup: torch.Tensor,
        loss_unsup: torch.Tensor,
        terminal_params: Sequence[nn.Parameter],
    ) -> Tuple[float, Dict[str, Any]]:
        if not self.enabled or len(terminal_params) == 0:
            return 1.0, {"head_grad_cos": None, "unsup_conflict_scale": 1.0}

        if not (loss_sup.requires_grad and loss_unsup.requires_grad):
            return 1.0, {"head_grad_cos": 0.0, "unsup_conflict_scale": 1.0}

        grads_x = torch.autograd.grad(
            loss_sup,
            terminal_params,
            retain_graph=True,
            allow_unused=True,
        )
        grads_u = torch.autograd.grad(
            loss_unsup,
            terminal_params,
            retain_graph=True,
            allow_unused=True,
        )

        gx_list = [g.detach().float().reshape(-1) for g in grads_x if g is not None]
        gu_list = [g.detach().float().reshape(-1) for g in grads_u if g is not None]
        if not gx_list or not gu_list:
            return 1.0, {"head_grad_cos": 0.0, "unsup_conflict_scale": 1.0}

        vec_x = torch.cat(gx_list)
        vec_u = torch.cat(gu_list)
        nx = torch.linalg.vector_norm(vec_x)
        nu = torch.linalg.vector_norm(vec_u)

        if float(nx.item()) < 1e-12 or float(nu.item()) < 1e-12:
            cos_val = 0.0
        else:
            cos_val = float(torch.clamp(torch.dot(vec_x, vec_u) / (nx * nu + 1e-12), -1.0, 1.0).item())

        with torch.no_grad():
            if not bool(self.initialized.item()):
                self.ema_cos_sim.fill_(cos_val)
                self.initialized.fill_(True)
            else:
                self.ema_cos_sim.mul_(self.ema_smoothing).add_(cos_val * (1.0 - self.ema_smoothing))
            smoothed_cos = float(self.ema_cos_sim.item())

        if self.monitor_only or smoothed_cos >= 0.0:
            scale = 1.0
        else:
            scale = max(self.min_unlabeled_scale, 1.0 + self.conflict_damping_eta * smoothed_cos)

        return scale, {
            "head_grad_cos": round(cos_val, 5),
            "head_grad_cos_ema": round(smoothed_cos, 5),
            "unsup_conflict_scale": round(scale, 4),
        }
