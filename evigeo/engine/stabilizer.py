"""
Optimization & EMA Stabilization Engine for EviGeo-SSL v2.1 (`evigeo/engine/stabilizer.py`).

Provides defense-in-depth against late-epoch ViT + unnormalized-DPT gradient explosions
while preserving 100% of EviGeo-SSL v2's healthy learning dynamics (`coef = 1.0` on normal steps):

  1. Full Pre-Clip & Post-Clip Per-Module Gradient Telemetry (`backbone`, `decoder`,
     `classifier`, `aux_predictor`), plus optional spike-triggered per-loss attribution.
  2. Non-Finite (`NaN`/`Inf`) Backward Gradient Guard: zeroes corrupted gradients and
     cleanly skips both `optimizer.step()` and `EMA` assimilation.
  3. Parameter-Wise Adaptive Gradient Clipping (AGC, Brock et al. ICML 2021): caps any
     single rogue weight tensor (`||G_W||_F > lambda_agc * ||W||_F`) locally BEFORE global
     norm aggregation so a localized border/patch singularity cannot crush healthy gradients
     in other layers or trigger an AdamW `m_t / sqrt(v_t)` variance-mismatch jump.
  4. EMA-Tracked Spike-Aware Global Gradient Clipping: dynamically sets
     `G_clip = min(hard_clip, max(floor_clip, spike_mult * ema_grad_norm))` so normal steps
     (`grad_norm ~ 7–15`) experience ZERO clipping (`clip_coef = 1.0`), while `50–675` spikes
     are smoothly bounded.
  5. Spike-Shielded & Late-Horizon Scheduled EMA Teacher Assimilation (100% validation-free):
     shields `model_ema` from transient student gradient shocks and smoothly tightens EMA
     averaging in the final quarter of the training horizon.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def safe_l2_normalize(
    x: torch.Tensor,
    dim: int = 1,
    norm_floor: float = 0.0,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """
    Smooth norm-floored L2 projection `x / sqrt(||x||_2^2 + norm_floor^2)`.

    - When `norm_floor <= 0.0`: exact `F.normalize(x, p=2, dim=dim, eps=eps)` (legacy V2 parity).
    - When `norm_floor > 0.0`: eliminates the `1 / ||x||_2` (`10^8`) Jacobian singularity on
      dead/zero-padded/cancelled DPT feature pixels while remaining within `<0.05%` of unit norm
      for normal interior features (`||x||_2 ~ 5–15`).
    """
    xf = x.float()
    if norm_floor <= 0.0:
        return torch.nn.functional.normalize(xf, p=2, dim=dim, eps=eps)
    sq_norm = (xf * xf).sum(dim=dim, keepdim=True)
    denom = torch.sqrt(sq_norm + float(norm_floor * norm_floor)).clamp_min(eps)
    return xf / denom


class BoundedGradHook:
    """
    Bounds both the total Frobenius norm and per-pixel L2 norm of auxiliary feature-space
    gradients (`loss_proto_x` / `loss_feat`) entering shared DPT `path_1` features, while
    recording exact pre-hook gradient norms into `telemetry_sink` when provided.
    When `enabled=False`, acts as a pure read-only observer (`grad` is returned untouched).
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_tensor_grad_norm: float = 0.15,
        max_pixel_grad_norm: float = 0.01,
        telemetry_sink: Optional[Dict[str, float]] = None,
        telemetry_key: str = "",
    ) -> None:
        self.enabled = bool(enabled)
        self.max_tensor_norm = float(max_tensor_grad_norm)
        self.max_pixel_norm = float(max_pixel_grad_norm)
        self.telemetry_sink = telemetry_sink
        self.telemetry_key = telemetry_key

    def __call__(self, grad: torch.Tensor) -> Optional[torch.Tensor]:
        gf = grad.detach().float()
        is_fin = bool(torch.isfinite(gf).all().item())
        if self.telemetry_sink is not None and self.telemetry_key:
            val = float(torch.linalg.vector_norm(gf).item()) if is_fin else float("nan")
            self.telemetry_sink[self.telemetry_key] = self.telemetry_sink.get(self.telemetry_key, 0.0) + val

        if not self.enabled:
            return None  # Pure read-only probe: zero modification to autograd tensor

        if not is_fin:
            return torch.zeros_like(grad)

        modified = False
        out = grad.float()
        if self.max_pixel_norm > 0.0 and out.ndim >= 2:
            px_norm = torch.linalg.vector_norm(out, ord=2, dim=1, keepdim=True).clamp_min(1.0e-12)
            if bool((px_norm > self.max_pixel_norm).any().item()):
                out = out * torch.clamp(self.max_pixel_norm / px_norm, max=1.0)
                modified = True

        if self.max_tensor_norm > 0.0:
            tot_norm = float(torch.linalg.vector_norm(out).item())
            if tot_norm > self.max_tensor_norm:
                out = out * (self.max_tensor_norm / (tot_norm + 1.0e-12))
                modified = True

        return out.to(dtype=grad.dtype) if modified else None


class OptimizationStabilizer(nn.Module):
    """
    Stateful optimizer & EMA guardian (saved inside `research_state` for exact checkpoint resume).
    """

    def __init__(self, cfg_stab: Dict[str, Any]) -> None:
        super().__init__()
        self.enabled = bool(cfg_stab.get("enabled", False))

        # Parameter-wise AGC thresholds (only applied to >=2D weight matrices/convs when enabled)
        self.use_agc = bool(cfg_stab.get("use_agc", True))
        self.agc_clip_backbone = float(cfg_stab.get("agc_clip_backbone", 0.04))
        self.agc_clip_decoder = float(cfg_stab.get("agc_clip_decoder", 0.08))
        self.agc_eps = float(cfg_stab.get("agc_eps", 1.0e-3))

        # Global EMA-adaptive spike clipping
        self.use_adaptive_global_clip = bool(cfg_stab.get("use_adaptive_global_clip", True))
        self.grad_ema_momentum = float(cfg_stab.get("grad_ema_momentum", 0.98))
        self.grad_ema_init = float(cfg_stab.get("grad_ema_init", 9.0))
        self.grad_ema_min = float(cfg_stab.get("grad_ema_min", 6.0))
        self.grad_ema_max = float(cfg_stab.get("grad_ema_max", 16.0))
        self.spike_clip_mult = float(cfg_stab.get("spike_clip_mult", 2.0))
        self.global_clip_floor = float(cfg_stab.get("global_clip_floor", 16.0))
        self.global_clip_ceiling = float(cfg_stab.get("global_clip_ceiling", 22.0))

        # Extreme pathological spike skip guard (e.g., > 500x or NaN/Inf)
        self.skip_nonfinite_steps = bool(cfg_stab.get("skip_nonfinite_steps", True))
        self.extreme_abort_norm = float(cfg_stab.get("extreme_abort_norm", 0.0))  # 0 = clip rather than skip

        # Spike-shielded & step-scheduled EMA assimilation (strictly validation-free!)
        self.use_spike_shielded_ema = bool(cfg_stab.get("use_spike_shielded_ema", True))
        self.ema_spike_thresh_mult = float(cfg_stab.get("ema_spike_thresh_mult", 2.5))
        self.ema_spike_damping = float(cfg_stab.get("ema_spike_damping", 0.20))
        self.use_late_ema_tightening = bool(cfg_stab.get("use_late_ema_tightening", True))
        self.late_ema_start_frac = float(cfg_stab.get("late_ema_start_frac", 0.70))
        self.late_ema_decay_cap = float(cfg_stab.get("late_ema_decay_cap", 0.9975))

        # Forensic telemetry trigger threshold (logs detailed breakdown on spikes even when disabled!)
        self.forensic_spike_warn_norm = float(cfg_stab.get("forensic_spike_warn_norm", 25.0))

        self.register_buffer("ema_grad_norm", torch.tensor(self.grad_ema_init, dtype=torch.float32))
        self.register_buffer("grad_ema_initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("nonfinite_skips", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("spike_clips", torch.tensor(0, dtype=torch.int64))

    @torch.no_grad()
    def _compute_module_grad_norms(self, raw_net: nn.Module) -> Dict[str, float]:
        """Compute exact FP32 L2 gradient norms partitioned by architectural submodule."""
        sq_total = 0.0
        sq_backbone = 0.0
        sq_decoder = 0.0
        sq_classifier = 0.0
        sq_aux = 0.0
        has_nonfinite = False

        for name, p in raw_net.named_parameters():
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            if not bool(torch.isfinite(g).all().item()):
                has_nonfinite = True
                break
            gn = float(torch.linalg.vector_norm(g).item())
            gn_sq = gn * gn
            sq_total += gn_sq

            if name.startswith("backbone."):
                sq_backbone += gn_sq
            elif name.startswith(("feat_predictor.", "aux_evi_head.")):
                sq_aux += gn_sq
            else:
                sq_decoder += gn_sq
                if name.startswith("head.scratch.output_conv."):
                    sq_classifier += gn_sq

        if has_nonfinite:
            return {
                "finite": 0.0,
                "total": float("nan"),
                "backbone": float("nan"),
                "decoder": float("nan"),
                "classifier": float("nan"),
                "aux": float("nan"),
            }

        return {
            "finite": 1.0,
            "total": math.sqrt(sq_total),
            "backbone": math.sqrt(sq_backbone),
            "decoder": math.sqrt(sq_decoder),
            "classifier": math.sqrt(sq_classifier),
            "aux": math.sqrt(sq_aux),
        }

    @torch.no_grad()
    def _apply_parameter_agc(self, raw_net: nn.Module) -> Tuple[int, float]:
        """Apply unit/parameter-wise Adaptive Gradient Clipping on >=2D weight tensors."""
        n_clipped = 0
        min_scale = 1.0
        for name, p in raw_net.named_parameters():
            if p.grad is None or p.ndim < 2:
                continue
            # Do not apply weight-relative AGC to zero-initialized proj_out when weight norm is ~0
            p_norm = float(torch.linalg.vector_norm(p.detach().float()).item())
            if p_norm < self.agc_eps and name.endswith("proj_out.weight"):
                max_g = self.agc_clip_decoder * 0.5
            else:
                lam = self.agc_clip_backbone if name.startswith("backbone.") else self.agc_clip_decoder
                max_g = lam * max(p_norm, self.agc_eps)

            g_norm = float(torch.linalg.vector_norm(p.grad.detach().float()).item())
            if g_norm > max_g and g_norm > 0.0:
                scale = max_g / (g_norm + 1.0e-12)
                p.grad.mul_(scale)
                n_clipped += 1
                if scale < min_scale:
                    min_scale = scale
        return n_clipped, min_scale

    @torch.no_grad()
    def inspect_and_stabilize_gradients(
        self,
        raw_net: nn.Module,
        legacy_grad_clip: Optional[float] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Inspect per-module pre-clip gradients, optionally apply V2.1 AGC + adaptive spike clipping
        (or legacy `grad_clip_norm` when `self.enabled=False`), and report post-clip norms.

        Returns:
            `(should_step_optimizer, telemetry_dict)`
        """
        pre = self._compute_module_grad_norms(raw_net)
        is_finite = pre["finite"] > 0.5
        pre_total = pre["total"]

        if not is_finite:
            if self.enabled and self.skip_nonfinite_steps:
                self.nonfinite_skips.add_(1)
                return False, {
                    "grad_finite": False,
                    "step_skipped": True,
                    "grad_norm_pre": None,
                    "grad_norm_post": 0.0,
                    "grad_norm_backbone": None,
                    "grad_norm_decoder": None,
                    "grad_norm_classifier": None,
                    "grad_norm_aux": None,
                    "agc_clipped_tensors": 0,
                    "clip_coef": 0.0,
                    "is_spike": True,
                }

        # Passive forensic mode (`stabilization.enabled == False`): preserve exact V2 behavior!
        if not self.enabled:
            post_total = pre_total
            clip_coef = 1.0
            if legacy_grad_clip is not None and is_finite:
                torch.nn.utils.clip_grad_norm_(raw_net.parameters(), float(legacy_grad_clip))
                post_check = self._compute_module_grad_norms(raw_net)
                post_total = post_check["total"]
                clip_coef = min(1.0, post_total / max(1.0e-12, pre_total))
            return True, {
                "grad_finite": is_finite,
                "step_skipped": False,
                "grad_norm_pre": round(pre_total, 4) if is_finite else None,
                "grad_norm_post": round(post_total, 4) if is_finite else None,
                "grad_norm_backbone": round(pre["backbone"], 4) if is_finite else None,
                "grad_norm_decoder": round(pre["decoder"], 4) if is_finite else None,
                "grad_norm_classifier": round(pre["classifier"], 4) if is_finite else None,
                "grad_norm_aux": round(pre["aux"], 4) if is_finite else None,
                "agc_clipped_tensors": 0,
                "clip_coef": round(clip_coef, 5),
                "is_spike": bool(is_finite and pre_total >= self.forensic_spike_warn_norm),
            }

        # Active V2.1 Stabilization Mode
        if self.extreme_abort_norm > 0.0 and pre_total > self.extreme_abort_norm:
            self.nonfinite_skips.add_(1)
            return False, {
                "grad_finite": True,
                "step_skipped": True,
                "grad_norm_pre": round(pre_total, 4),
                "grad_norm_post": 0.0,
                "grad_norm_backbone": round(pre["backbone"], 4),
                "grad_norm_decoder": round(pre["decoder"], 4),
                "grad_norm_classifier": round(pre["classifier"], 4),
                "grad_norm_aux": round(pre["aux"], 4),
                "agc_clipped_tensors": 0,
                "clip_coef": 0.0,
                "is_spike": True,
            }

        cur_mu = float(self.ema_grad_norm.item())
        dynamic_thresh = min(
            self.global_clip_ceiling,
            max(self.global_clip_floor, self.spike_clip_mult * cur_mu),
        )
        is_spike = pre_total > dynamic_thresh

        agc_count = 0
        if self.use_agc:
            agc_count, _ = self._apply_parameter_agc(raw_net)

        mid = self._compute_module_grad_norms(raw_net) if agc_count > 0 else pre
        mid_total = mid["total"]

        if self.use_adaptive_global_clip and mid_total > dynamic_thresh:
            scale = dynamic_thresh / (mid_total + 1.0e-12)
            for p in raw_net.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
            post_total = mid_total * scale
            self.spike_clips.add_(1)
        else:
            post_total = mid_total

        # Update healthy gradient norm EMA strictly from non-spike or post-stabilized range
        obs_for_ema = min(pre_total, dynamic_thresh)
        if not bool(self.grad_ema_initialized.item()):
            clamped_init = max(self.grad_ema_min, min(self.grad_ema_max, obs_for_ema))
            self.ema_grad_norm.fill_(clamped_init)
            self.grad_ema_initialized.fill_(True)
        elif not is_spike:
            updated_mu = self.grad_ema_momentum * cur_mu + (1.0 - self.grad_ema_momentum) * obs_for_ema
            self.ema_grad_norm.fill_(max(self.grad_ema_min, min(self.grad_ema_max, updated_mu)))

        clip_coef = min(1.0, post_total / max(1.0e-12, pre_total))
        return True, {
            "grad_finite": True,
            "step_skipped": False,
            "grad_norm_pre": round(pre_total, 4),
            "grad_norm_post": round(post_total, 4),
            "grad_norm_backbone": round(pre["backbone"], 4),
            "grad_norm_decoder": round(pre["decoder"], 4),
            "grad_norm_classifier": round(pre["classifier"], 4),
            "grad_norm_aux": round(pre["aux"], 4),
            "grad_clip_thresh": round(dynamic_thresh, 4),
            "agc_clipped_tensors": agc_count,
            "clip_coef": round(clip_coef, 5),
            "is_spike": bool(is_spike or agc_count > 0),
        }

    @torch.no_grad()
    def compute_effective_ema_decay(
        self,
        *,
        global_opt_step: int,
        epoch: int,
        target_epochs: int,
        base_ema_cap: float,
        pre_clip_grad_norm: Optional[float],
    ) -> Tuple[float, float]:
        """
        Compute effective `(ema_ratio, student_assim_scale)` using ONLY internal step/gradient
        signals (strictly zero validation feedback!).
        """
        std_ema = min(1.0 - 1.0 / float(global_opt_step + 1), float(base_ema_cap))
        if not self.enabled:
            return std_ema, 1.0

        eff_cap = float(base_ema_cap)
        if self.use_late_ema_tightening and target_epochs > 4:
            frac = float(epoch) / float(max(1, target_epochs - 1))
            if frac > self.late_ema_start_frac:
                prog = min(1.0, (frac - self.late_ema_start_frac) / max(1.0e-6, 1.0 - self.late_ema_start_frac))
                # Cosine smooth ramp from base_ema_cap (0.996) -> late_ema_decay_cap (0.998)
                cosine_w = 0.5 * (1.0 - math.cos(math.pi * prog))
                eff_cap = base_ema_cap + cosine_w * (self.late_ema_decay_cap - base_ema_cap)

        ema_ratio = min(1.0 - 1.0 / float(global_opt_step + 1), eff_cap)

        assim_scale = 1.0
        if self.use_spike_shielded_ema and pre_clip_grad_norm is not None and math.isfinite(pre_clip_grad_norm):
            cur_mu = float(self.ema_grad_norm.item())
            if pre_clip_grad_norm > self.ema_spike_thresh_mult * cur_mu:
                assim_scale = self.ema_spike_damping
                one_minus = (1.0 - ema_ratio) * assim_scale
                ema_ratio = 1.0 - one_minus

        return ema_ratio, assim_scale


def compute_forensic_per_loss_grad_norms(
    loss_terms: Dict[str, torch.Tensor],
    shared_params: Sequence[nn.Parameter],
) -> Dict[str, float]:
    """
    On rare high-gradient forensic events (`pre_norm >= warn_norm`), optionally measure exact
    per-loss gradient norms wrt terminal/decoder probe parameters via `autograd.grad`.
    """
    out: Dict[str, float] = {}
    if not shared_params:
        return out
    for name, l_tensor in loss_terms.items():
        if not isinstance(l_tensor, torch.Tensor) or not l_tensor.requires_grad:
            out[name] = 0.0
            continue
        grads = torch.autograd.grad(
            l_tensor,
            shared_params,
            retain_graph=True,
            allow_unused=True,
        )
        sq = 0.0
        for g in grads:
            if g is not None:
                gn = float(torch.linalg.vector_norm(g.detach().float()).item())
                sq += gn * gn
        out[name] = round(math.sqrt(sq), 4)
    return out
