"""
EviGeoDPT segmentation architecture:
  - 100% state_dict compatible with official UniMatch V2 (`backbone.*` and `head.*`)
  - Fixes AUDIT-CRIT-04 (Complementary Dropout micro-batch truncation & hardcoded .cuda())
  - Exposes penultimate decoder features (`path_1`) at zero redundant compute
  - Optional training-only FP32 Auxiliary Dirichlet Evidential Head (`aux_evi_head`, 0 inference cost)
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbone.dinov2 import DINOv2
from model.semseg.dpt import DPTHead
from evigeo.models.dinov3_backbone import DINOv3Adapter


MODEL_CONFIGS: Dict[str, Dict[str, Union[str, int, list[int]]]] = {
    "small": {"encoder_size": "small", "features": 64, "out_channels": [48, 96, 192, 384]},
    "base": {"encoder_size": "base", "features": 128, "out_channels": [96, 192, 384, 768]},
    "large": {"encoder_size": "large", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "giant": {"encoder_size": "giant", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


class AuxiliaryDirichletHead(nn.Module):
    """
    Lightweight FP32 auxiliary concentration head predicting pixel-wise Dirichlet parameters
    alpha_k = softplus(clamp(z_k, -10, 20)) + 1.0 from penultimate DPT features.
    Discarded during standard inference -> ZERO inference parameter or latency overhead.
    """

    def __init__(
        self,
        in_features: int,
        nclass: int,
        hidden_dim: int = 64,
        feat_grad_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.feat_grad_scale = float(feat_grad_scale)
        self.net = nn.Sequential(
            nn.Conv2d(in_features, hidden_dim, kernel_size=3, stride=1, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, nclass, kernel_size=1, stride=1, padding=0, bias=True),
        )

    def forward(self, dec_feat: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        # Controlled gradient bridge: 0.0 = pure stop-gradient into DPT features (protects OHEM!)
        if self.feat_grad_scale <= 0.0:
            x = dec_feat.detach().float()
        elif self.feat_grad_scale < 1.0:
            s = self.feat_grad_scale
            x = (dec_feat * s + dec_feat.detach() * (1.0 - s)).float()
        else:
            x = dec_feat.float()

        raw_logits = self.net(x)
        raw_logits = F.interpolate(raw_logits, size=out_hw, mode="bilinear", align_corners=True)
        evidence = F.softplus(torch.clamp(raw_logits, min=-10.0, max=20.0))
        alpha = evidence + 1.0
        return alpha


class AsymmetricFeaturePredictor(nn.Module):
    """
    Lightweight training-only residual bottleneck predictor (`D -> hidden -> D`) mapping
    strongly-perturbed student `path_1` features (`456x456`) to clean EMA teacher `path_1`
    space (`HR-FeatDistill` in EviGeo-SSL v2).
    Zero-initialized output projection starts as exact identity `x + 0` at Step 0 and is
    unused during `eval()` -> ZERO inference parameter or latency overhead.
    """

    def __init__(
        self,
        in_features: int = 128,
        hidden_dim: int = 64,
        max_residual_ratio: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.max_residual_ratio = float(max_residual_ratio) if max_residual_ratio is not None else None
        self.proj_in = nn.Conv2d(in_features, hidden_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.act = nn.GELU()
        self.proj_out = nn.Conv2d(hidden_dim, in_features, kernel_size=1, stride=1, padding=0, bias=True)
        nn.init.zeros_(self.proj_out.weight)
        if self.proj_out.bias is not None:
            nn.init.zeros_(self.proj_out.bias)

    def forward(
        self,
        dec_feat: torch.Tensor,
        bridge_hook: Optional[object] = None,
    ) -> torch.Tensor:
        x_in = dec_feat.view_as(dec_feat)
        if bridge_hook is not None and x_in.requires_grad:
            x_in.register_hook(bridge_hook)  # type: ignore[arg-type]
        x = x_in.float()
        delta = self.proj_out(self.act(self.proj_in(x)))
        if self.max_residual_ratio is not None and self.max_residual_ratio > 0.0:
            # Bound ||delta||_2 <= rho * ||x||_2 so ||x + delta||_2 >= (1 - rho)||x||_2 (prevents x + delta -> 0)
            x_norm = torch.linalg.vector_norm(x.detach(), ord=2, dim=1, keepdim=True).clamp_min(1.0e-4)
            d_norm = torch.linalg.vector_norm(delta, ord=2, dim=1, keepdim=True).clamp_min(1.0e-8)
            max_d = self.max_residual_ratio * x_norm
            delta = delta * torch.clamp(max_d / d_norm, max=1.0)
        return x + delta


class EviGeoDPT(nn.Module):
    """
    Unified DPT segmentor preserving exact upstream `backbone.*` and `head.*` weight hierarchy.
    """

    INTERMEDIATE_LAYER_IDX = {
        "small": [2, 5, 8, 11],
        "base": [2, 5, 8, 11],
        "large": [4, 11, 17, 23],
        "giant": [9, 19, 29, 39],
    }

    def __init__(
        self,
        encoder_size: str = "base",
        nclass: int = 19,
        features: int = 128,
        out_channels: Sequence[int] = (96, 192, 384, 768),
        use_bn: bool = False,
        backbone_family: str = "dinov2",
        comp_drop_mode: str = "independent_bernoulli",
        comp_drop_prob: float = 0.5,
        enable_evi_head: bool = False,
        evi_hidden_dim: int = 64,
        evi_feat_grad_scale: float = 0.0,
        enable_feat_predictor: bool = False,
        feat_pred_hidden_dim: int = 64,
        feat_pred_max_residual_ratio: Optional[float] = None,
        freeze_unused_mask_token: bool = True,
    ) -> None:
        super().__init__()
        self.encoder_size = encoder_size
        self.nclass = int(nclass)
        self.features_dim = int(features)
        self.backbone_family = backbone_family
        self.comp_drop_mode = comp_drop_mode
        self.comp_drop_prob = float(comp_drop_prob)
        self.enable_evi_head = bool(enable_evi_head)
        self.enable_feat_predictor = bool(enable_feat_predictor)

        if backbone_family == "dinov2":
            self.patch_size = 14
            self.backbone = DINOv2(model_name=encoder_size)
        elif backbone_family == "dinov3":
            self.patch_size = 16
            self.backbone = DINOv3Adapter(model_name=encoder_size)
        else:
            raise ValueError(f"Unsupported backbone_family='{backbone_family}'")

        if freeze_unused_mask_token and hasattr(self.backbone, "mask_token"):
            self.backbone.mask_token.requires_grad_(False)

        self.head = DPTHead(
            nclass=self.nclass,
            in_channels=self.backbone.embed_dim,
            features=features,
            use_bn=use_bn,
            out_channels=list(out_channels),
        )

        # Freeze unused deepest DPT skip branch.
        self.head.scratch.refinenet4.resConfUnit1.requires_grad_(False)

        if self.enable_evi_head:
            self.aux_evi_head: Optional[AuxiliaryDirichletHead] = AuxiliaryDirichletHead(
                in_features=features,
                nclass=self.nclass,
                hidden_dim=evi_hidden_dim,
                feat_grad_scale=evi_feat_grad_scale,
            )
        else:
            self.aux_evi_head = None

        if self.enable_feat_predictor:
            self.feat_predictor: Optional[AsymmetricFeaturePredictor] = AsymmetricFeaturePredictor(
                in_features=features,
                hidden_dim=feat_pred_hidden_dim,
                max_residual_ratio=feat_pred_max_residual_ratio,
            )
        else:
            self.feat_predictor = None

    def lock_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def get_terminal_classifier_params(self) -> list[nn.Parameter]:
        """Return parameters of the final 1x1 classification conv (`head.scratch.output_conv[2]`)."""
        return [p for p in self.head.scratch.output_conv[2].parameters() if p.requires_grad]

    def _apply_complementary_dropout(
        self,
        features: Tuple[torch.Tensor, ...],
    ) -> Tuple[torch.Tensor, ...]:
        """
        Apply channel-wise Complementary Dropout across dual strong streams `(x_s1, x_s2)`.
        Fixes AUDIT-CRIT-04 (`int(bs // 2 * 0.5) == 0` when `B_u == 1` and hardcoded `.cuda()`).
        """
        bs_total, _, dim = features[0].shape
        if bs_total % 2 != 0:
            raise ValueError(f"comp_drop=True expects even batch size 2*B_u, got {bs_total}")
        half_bs = bs_total // 2
        device = features[0].device
        dtype = features[0].dtype

        # Sample binary channel mask M in {0, 2} and complementary (2 - M)
        bern = torch.bernoulli(torch.full((half_bs, dim), 0.5, device=device, dtype=torch.float32))
        mask1 = bern * 2.0
        mask2 = 2.0 - mask1

        if self.comp_drop_mode == "legacy_batch_quota" and half_bs >= 2:
            num_kept = int(half_bs * (1.0 - self.comp_drop_prob))
            kept_idx = torch.randperm(half_bs, device=device)[:num_kept]
            mask1[kept_idx, :] = 1.0
            mask2[kept_idx, :] = 1.0
        else:
            # Micro-batch invariant Bernoulli per sample: exact expectation (1 - p) for ANY B_u >= 1!
            keep_sample = torch.rand(half_bs, device=device) < (1.0 - self.comp_drop_prob)
            mask1[keep_sample, :] = 1.0
            mask2[keep_sample, :] = 1.0

        dropout_mask = torch.cat((mask1, mask2), dim=0).to(dtype=dtype).unsqueeze(1)
        return tuple(feat * dropout_mask for feat in features)

    def _decode_with_penultimate(
        self,
        out_features: Sequence[torch.Tensor],
        patch_h: int,
        patch_w: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run exact DPTHead forward while also returning penultimate RefineNet features `path_1`."""
        projected = []
        for i, x in enumerate(out_features):
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.head.projects[i](x)
            x = self.head.resize_layers[i](x)
            projected.append(x)

        layer_1, layer_2, layer_3, layer_4 = projected
        layer_1_rn = self.head.scratch.layer1_rn(layer_1)
        layer_2_rn = self.head.scratch.layer2_rn(layer_2)
        layer_3_rn = self.head.scratch.layer3_rn(layer_3)
        layer_4_rn = self.head.scratch.layer4_rn(layer_4)

        path_4 = self.head.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.head.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.head.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.head.scratch.refinenet1(path_2, layer_1_rn)

        logits_low = self.head.scratch.output_conv(path_1)
        return logits_low, path_1

    def forward(
        self,
        x: torch.Tensor,
        comp_drop: bool = False,
        return_evi: bool = False,
        return_feat: bool = False,
        return_pred_feat: bool = False,
        pred_bridge_hook: Optional[object] = None,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    ]:
        out_h = (x.shape[-2] // self.patch_size) * self.patch_size
        out_w = (x.shape[-1] // self.patch_size) * self.patch_size
        patch_h, patch_w = x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size

        features = self.backbone.get_intermediate_layers(
            x, self.INTERMEDIATE_LAYER_IDX[self.encoder_size]
        )

        if comp_drop:
            features = self._apply_complementary_dropout(features)

        logits_low, path_1 = self._decode_with_penultimate(features, patch_h, patch_w)
        logits = F.interpolate(logits_low, size=(out_h, out_w), mode="bilinear", align_corners=True)

        if return_evi:
            if self.aux_evi_head is not None:
                alpha = self.aux_evi_head(path_1, (out_h, out_w))
            else:
                alpha = None
            return logits, alpha

        if return_feat:
            if return_pred_feat:
                pred_feat = (
                    self.feat_predictor(path_1, bridge_hook=pred_bridge_hook)
                    if self.feat_predictor is not None
                    else None
                )
                return logits, path_1, pred_feat
            return logits, path_1

        return logits


def build_segmentor_from_config(cfg: dict, load_pretrained_backbone: bool = True) -> EviGeoDPT:
    """Instantiate EviGeoDPT from validated experiment configuration."""
    backbone_str: str = cfg["backbone"]
    if backbone_str.startswith("dinov2_"):
        family = "dinov2"
        size_key = backbone_str.split("_", 1)[1]
    elif backbone_str.startswith("dinov3_"):
        family = "dinov3"
        size_key = backbone_str.split("_", 1)[1]
    else:
        raise ValueError(f"Unsupported backbone='{backbone_str}'")

    if size_key not in MODEL_CONFIGS:
        raise ValueError(f"Unknown encoder size '{size_key}' in backbone='{backbone_str}'")

    arch_spec = MODEL_CONFIGS[size_key]
    eadr_cfg = cfg["research"]["eadr"]
    fd_cfg = cfg["research"].get("hr_feat_distill", {})
    stab_cfg = cfg["research"].get("stabilization", {})
    variant = cfg["research"]["method_variant"]

    enable_evi = (
        variant == "evigeo"
        and bool(eadr_cfg["enabled"])
        and bool(eadr_cfg["use_dirichlet_head"])
    )
    enable_fpred = (
        variant == "evigeo_v2"
        and bool(fd_cfg.get("enabled", False))
    )
    max_pred_res = (
        float(stab_cfg.get("max_predictor_residual_ratio", 0.70))
        if bool(stab_cfg.get("enabled", False))
        else None
    )

    model = EviGeoDPT(
        encoder_size=str(arch_spec["encoder_size"]),
        nclass=int(cfg["nclass"]),
        features=int(arch_spec["features"]),
        out_channels=list(arch_spec["out_channels"]),  # type: ignore[arg-type]
        use_bn=False,
        backbone_family=family,
        comp_drop_mode=str(cfg.get("comp_drop_mode", "independent_bernoulli")),
        comp_drop_prob=float(cfg.get("comp_drop_prob", 0.5)),
        enable_evi_head=enable_evi,
        evi_hidden_dim=int(eadr_cfg.get("evi_hidden_dim", 64)),
        evi_feat_grad_scale=float(eadr_cfg.get("evi_feat_grad_scale", 0.0)),
        enable_feat_predictor=enable_fpred,
        feat_pred_hidden_dim=int(fd_cfg.get("predictor_hidden_dim", 64)),
        feat_pred_max_residual_ratio=max_pred_res,
        freeze_unused_mask_token=bool(cfg.get("freeze_unused_mask_token", True)),
    )

    if load_pretrained_backbone:
        ckpt_path = cfg["pretrained_backbone_path"]
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state_dict, dict) and "model" in state_dict and not any(
            k.startswith("patch_embed.") for k in state_dict.keys()
        ):
            state_dict = state_dict["model"]
        model.backbone.load_state_dict(state_dict, strict=True)

    if bool(cfg.get("lock_backbone", False)):
        model.lock_backbone()

    return model
