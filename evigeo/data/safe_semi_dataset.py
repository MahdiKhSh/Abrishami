"""Leakage-firewalled Cityscapes / Semi-Supervised Dataset compatible with UniMatch V2."""

from __future__ import annotations

from copy import deepcopy
import math
import os
import random
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from dataset.transform import blur, crop, hflip, normalize, obtain_cutmix_box, resize


class SafeSemiDataset(Dataset):
    """
    Scientifically hardened replacement for upstream `dataset.semi.SemiDataset`.

    Key guarantees:
      1. **Unlabeled Annotation Firewall (AUDIT-CRIT-03)**:
         In `train_u` mode, column 2 (`gtFine/...`) of any split manifest is discarded at
         initialization (`self.mask_paths = None`). Ground-truth masks of unlabeled images
         can NEVER be opened, read, or queried by any method on this object.
      2. **Exact Augmentation Parity**:
         Preserves identical resize `(0.5, 2.0)`, crop, hflip, ColorJitter, RandomGrayscale,
         GaussianBlur, ImageNet normalization, and CutMix box sampling as upstream UniMatch V2.
      3. **Clean uint8 Padding Mask (AUDIT-MED-04)** & **Configurable val_id_path**.
    """

    def __init__(
        self,
        name: str,
        root: str,
        mode: str,
        size: Optional[int] = None,
        id_path: Optional[str] = None,
        nsample: Optional[int] = None,
        val_id_path: Optional[str] = None,
    ) -> None:
        if mode not in ("train_l", "train_u", "val"):
            raise ValueError(f"Invalid dataset mode='{mode}'; expected 'train_l', 'train_u', or 'val'.")

        self.name = name
        self.root = root
        self.mode = mode
        self.size = size
        self.has_mask_access = mode in ("train_l", "val")

        manifest_path = id_path if mode in ("train_l", "train_u") else (val_id_path or f"splits/{name}/val.txt")
        if not manifest_path or not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"Split manifest not found for mode='{mode}': {manifest_path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            raw_lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]

        if len(raw_lines) == 0:
            raise ValueError(f"Split manifest is empty: {manifest_path}")

        if mode == "train_l" and nsample is not None and nsample > len(raw_lines):
            reps = math.ceil(nsample / len(raw_lines))
            raw_lines = (raw_lines * reps)[:nsample]

        self.ids: List[str] = []
        self.img_paths: List[str] = []
        self.mask_paths: Optional[List[str]] = [] if self.has_mask_access else None

        for idx, line in enumerate(raw_lines):
            parts = line.split()
            img_rel = parts[0]
            self.img_paths.append(img_rel)
            if self.has_mask_access:
                if len(parts) < 2:
                    raise ValueError(
                        f"Manifest {manifest_path} line {idx + 1} requires '<img_path> <mask_path>' for mode='{mode}'."
                    )
                assert self.mask_paths is not None
                self.mask_paths.append(parts[1])
                self.ids.append(f"{img_rel} {parts[1]}")
            else:
                # Explicitly strip any second column so unlabeled GT path is never retained!
                self.ids.append(img_rel)

    def get_mask_path(self, item: int) -> str:
        """Safe accessor that raises RuntimeError if called on unlabeled dataset."""
        if not self.has_mask_access or self.mask_paths is None:
            raise RuntimeError(
                "DATA LEAKAGE FIREWALL: Attempted to access ground-truth mask path on an unlabeled (train_u) dataset!"
            )
        return os.path.join(self.root, self.mask_paths[item])

    def __getitem__(self, item: int):
        img_full_path = os.path.join(self.root, self.img_paths[item])
        img = Image.open(img_full_path).convert("RGB")

        if self.mode == "train_u":
            # Dummy mask used ONLY to track out-of-bounds crop padding (254 -> 255)
            mask = Image.fromarray(np.zeros((img.size[1], img.size[0]), dtype=np.uint8))
        else:
            mask_full_path = self.get_mask_path(item)
            mask = Image.fromarray(np.array(Image.open(mask_full_path), dtype=np.uint8))

        if self.mode == "val":
            img_t, mask_t = normalize(img, mask)
            return img_t, mask_t, self.ids[item]

        assert self.size is not None, "crop size must be specified for training modes"
        img, mask = resize(img, mask, (0.5, 2.0))
        ignore_value = 254 if self.mode == "train_u" else 255
        img, mask = crop(img, mask, self.size, ignore_value)
        img, mask = hflip(img, mask, p=0.5)

        if self.mode == "train_l":
            return normalize(img, mask)

        # Unlabeled weak & dual strong augmentations (no redundant deepcopy on img_w)
        img_w = img
        img_s1 = deepcopy(img)
        img_s2 = deepcopy(img)

        if random.random() < 0.8:
            img_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s1)
        img_s1 = transforms.RandomGrayscale(p=0.2)(img_s1)
        img_s1 = blur(img_s1, p=0.5)
        cutmix_box1 = obtain_cutmix_box(img_s1.size[0], p=0.5)

        if random.random() < 0.8:
            img_s2 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s2)
        img_s2 = transforms.RandomGrayscale(p=0.2)(img_s2)
        img_s2 = blur(img_s2, p=0.5)
        cutmix_box2 = obtain_cutmix_box(img_s2.size[0], p=0.5)

        ignore_mask_np = np.zeros((mask.size[1], mask.size[0]), dtype=np.uint8)
        mask_np = np.array(mask, dtype=np.uint8)
        ignore_mask_np[mask_np == 254] = 255
        ignore_mask = torch.from_numpy(ignore_mask_np).long()

        img_w_t = normalize(img_w)
        img_s1_t = normalize(img_s1)
        img_s2_t = normalize(img_s2)

        return img_w_t, img_s1_t, img_s2_t, ignore_mask, cutmix_box1.long(), cutmix_box2.long()

    def __len__(self) -> int:
        return len(self.ids)
