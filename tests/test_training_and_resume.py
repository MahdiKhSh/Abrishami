"""Single-GPU DDP step equivalence, atomic dual-best checkpointing, and resume guard tests."""

from __future__ import annotations

import os
import pytest
import torch
import torch.nn as nn

from evigeo.checkpoint_manager import CheckpointManager
from evigeo.config_schema import DEFAULT_CONFIG, compute_config_hash, validate_config
from evigeo.data.samplers import DDPEquivalentSampler


class _DummyDataset(torch.utils.data.Dataset):
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> int:
        return idx


def test_single_gpu_ddp_step_equivalence() -> None:
    # Cityscapes 1/16 has 2789 unlabeled images -> 4-GPU DDP pads to 2792 -> 349 steps at global bs=8
    ds = _DummyDataset(2789)
    sampler = DDPEquivalentSampler(ds, virtual_world_size=4, shuffle=True, seed=2026)
    assert len(sampler) == 2792
    micro_batches = len(sampler) // 2  # batch_size = 2 -> 1396 micro-batches
    opt_steps = micro_batches // 4     # grad_accum_steps = 4 -> EXACT 349 optimizer steps!
    assert opt_steps == 349


def test_dual_best_student_and_ema_checkpoints_and_backup_recovery(tmp_path) -> None:
    cfg = dict(DEFAULT_CONFIG)
    cfg_hash = compute_config_hash(cfg)
    mgr = CheckpointManager(
        save_dir=str(tmp_path),
        config=cfg,
        config_sha256=cfg_hash,
        labeled_split_sha256="lab_hash_123",
        unlabeled_split_sha256="unlab_hash_456",
        init_backbone_sha256="bb_hash_789",
        env_metadata={"git_commit": "test_sha"},
    )

    student = nn.Linear(4, 2)
    ema = nn.Linear(4, 2)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)

    # Epoch 0: EMA peaks at 83.60%, Student is 83.44%
    nn.init.constant_(ema.weight, 1.25)
    mgr.save_epoch(
        epoch=0,
        global_opt_step=349,
        model=student,
        model_ema=ema,
        optimizer=opt,
        grad_scaler=None,
        student_miou=83.44,
        ema_miou=83.60,
        best_student_miou=83.44,
        best_ema_miou=83.60,
        best_student_epoch=0,
        best_ema_epoch=0,
        is_best_student=True,
        is_best_ema=True,
    )

    # Epoch 1: Student improves to 83.52%, EMA drops to 83.52% -> best_ema.pth MUST NOT be overwritten!
    nn.init.constant_(ema.weight, 9.99)
    mgr.save_epoch(
        epoch=1,
        global_opt_step=698,
        model=student,
        model_ema=ema,
        optimizer=opt,
        grad_scaler=None,
        student_miou=83.52,
        ema_miou=83.52,
        best_student_miou=83.52,
        best_ema_miou=83.60,
        best_student_epoch=1,
        best_ema_epoch=0,
        is_best_student=True,
        is_best_ema=False,
        is_final=True,
    )

    assert os.path.isfile(mgr.best_ema_path)
    assert os.path.isfile(mgr.best_student_path)
    assert os.path.isfile(mgr.backup_path)
    assert os.path.isfile(mgr.final_path)

    best_ema_ckpt = torch.load(mgr.best_ema_path, map_location="cpu", weights_only=False)
    assert best_ema_ckpt["epoch"] == 0
    assert torch.allclose(best_ema_ckpt["model_ema"]["weight"], torch.full((2, 4), 1.25))

    # Corrupt latest.pth and verify automatic fallback to latest_backup.pth!
    with open(mgr.latest_path, "wb") as f:
        f.write(b"corrupted_truncated_bytes")

    s_new = nn.Linear(4, 2)
    e_new = nn.Linear(4, 2)
    o_new = torch.optim.AdamW(s_new.parameters(), lr=1e-3)
    resumed = mgr.try_resume(model=s_new, model_ema=e_new, optimizer=o_new, grad_scaler=None)
    assert resumed is not None
    assert resumed["epoch"] == 0  # Recovered cleanly from backup!

    # Verify cross-experiment split mismatch raises RuntimeError
    mgr_wrong_split = CheckpointManager(
        save_dir=str(tmp_path),
        config=cfg,
        config_sha256=cfg_hash,
        labeled_split_sha256="DIFFERENT_SPLIT_HASH",
        unlabeled_split_sha256="unlab_hash_456",
        init_backbone_sha256="bb_hash_789",
        env_metadata={},
    )
    with pytest.raises(RuntimeError, match="Data split mismatch"):
        mgr_wrong_split.try_resume(model=s_new, model_ema=e_new, optimizer=o_new, grad_scaler=None)


def test_config_baseline_purity_guard() -> None:
    bad = {
        **DEFAULT_CONFIG,
        "research": {
            **DEFAULT_CONFIG["research"],
            "method_variant": "baseline",
            "eadr": {**DEFAULT_CONFIG["research"]["eadr"], "enabled": True},
        },
    }
    with pytest.raises(ValueError, match="cannot enable active research modules"):
        validate_config(bad)
