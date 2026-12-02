"""
Isolated DINOv3 Backbone Adapter (Track-X Only; NOT used in primary DINOv2 comparisons).

Handles DINOv3 architectural differences documented in arXiv:2508.10104:
  - Standard patch size = 16x16 (requires crop_size divisible by 16, e.g., 800x800)
  - 4 Register tokens (`[CLS] + 4 registers + N_patches`)
"""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn

from model.backbone.dinov2 import vit_base, vit_large, vit_small


class DINOv3Adapter(nn.Module):
    """
    Compatible ViT-16 + 4-register wrapper exposing `embed_dim` and `get_intermediate_layers`
    for isolated Track-X backbone upgrade experiments (`configs/experiments/x01_...`).
    """

    def __init__(self, model_name: str = "base", num_register_tokens: int = 4) -> None:
        super().__init__()
        zoo = {
            "small": vit_small,
            "base": vit_base,
            "large": vit_large,
        }
        if model_name not in zoo:
            raise ValueError(f"Unsupported DINOv3 size '{model_name}'; supported: {list(zoo.keys())}")

        self.vit = zoo[model_name](
            img_size=512,
            patch_size=16,
            init_values=1.0e-5,
            ffn_layer="mlp",
            block_chunks=0,
            num_register_tokens=num_register_tokens,
            interpolate_antialias=True,
            interpolate_offset=0.0,
        )
        self.embed_dim = self.vit.embed_dim
        self.mask_token = self.vit.mask_token

    def load_state_dict(self, state_dict, strict: bool = True):
        return self.vit.load_state_dict(state_dict, strict=False if not strict else True)

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: Union[int, Sequence[int]] = 1,
    ) -> Tuple[torch.Tensor, ...]:
        return self.vit.get_intermediate_layers(x, n=n, reshape=False, return_class_token=False, norm=True)
