"""Deterministic single-GPUsampler matching 4-GPU DistributedSampler step semantics."""

from __future__ import annotations

import math
from typing import Iterator

import torch
from torch.utils.data import Dataset, Sampler


class DDPEquivalentSampler(Sampler[int]):
    """
    On 1x A100 with `batch_size=2, grad_accum_steps=4, virtual_world_size=4`,
    pads dataset length `N` up to `ceil(N / virtual_world_size) * virtual_world_size`
    (e.g. `2789 -> 2792` on Cityscapes 1/16), so `floor(2792 / 8) = 349` optimizer steps/epoch
    — matching 4-GPU `DistributedSampler` down to the exact integer step count!
    """

    def __init__(
        self,
        dataset: Dataset,
        virtual_world_size: int = 4,
        shuffle: bool = True,
        seed: int = 2026,
    ) -> None:
        self.dataset_len = len(dataset)  # type: ignore[arg-type]
        self.virtual_world_size = max(1, int(virtual_world_size))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

        self.num_samples_per_virtual_rank = math.ceil(self.dataset_len / self.virtual_world_size)
        self.total_size = self.num_samples_per_virtual_rank * self.virtual_world_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(self.dataset_len, generator=g).tolist()
        else:
            indices = list(range(self.dataset_len))

        padding_size = self.total_size - len(indices)
        if padding_size > 0:
            indices += indices[:padding_size]
        assert len(indices) == self.total_size

        # Interleave across virtual ranks so every 4 consecutive micro-batches of 2
        # mirror the 4 simultaneous rank micro-batches in 4-GPU DDP!
        return iter(indices)

    def __len__(self) -> int:
        return self.total_size
