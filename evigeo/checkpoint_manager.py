"""Atomic checkpoint manager with independent Student/EMA best saving and resume verification."""

from __future__ import annotations

import logging
import os
import shutil
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from evigeo.reproducibility import capture_rng_states, restore_rng_states


logger = logging.getLogger("evigeo.checkpoint")


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return underlying module if wrapped in DDP/DataParallel."""
    return model.module if hasattr(model, "module") else model


def clean_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip 'module.' wrapper prefix so checkpoints are portable across DDP and 1-GPU."""
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        cleaned[name] = v
    return cleaned


def atomic_torch_save(payload: Dict[str, Any], target_path: str) -> None:
    """Write checkpoint atomically via temporary file + fsync + os.replace."""
    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    tmp_path = f"{target_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


class CheckpointManager:
    """
    Manages robust experiment checkpoints:
      - latest.pth
      - latest_backup.pth
      - best_student.pth
      - best_ema.pth
      - final.pth
    Fixes AUDIT-CRIT-02 (Student vs EMA best mismatch) and AUDIT-HIGH-03 (non-atomic writes).
    """

    def __init__(
        self,
        save_dir: str,
        config: Dict[str, Any],
        config_sha256: str,
        labeled_split_sha256: str,
        unlabeled_split_sha256: str,
        init_backbone_sha256: str,
        env_metadata: Dict[str, Any],
    ) -> None:
        self.save_dir = os.path.abspath(save_dir)
        self.config = config
        self.config_sha256 = config_sha256
        self.labeled_split_sha256 = labeled_split_sha256
        self.unlabeled_split_sha256 = unlabeled_split_sha256
        self.init_backbone_sha256 = init_backbone_sha256
        self.env_metadata = env_metadata
        os.makedirs(self.save_dir, exist_ok=True)

    @property
    def latest_path(self) -> str:
        return os.path.join(self.save_dir, "latest.pth")

    @property
    def backup_path(self) -> str:
        return os.path.join(self.save_dir, "latest_backup.pth")

    @property
    def best_student_path(self) -> str:
        return os.path.join(self.save_dir, "best_student.pth")

    @property
    def best_ema_path(self) -> str:
        return os.path.join(self.save_dir, "best_ema.pth")

    @property
    def final_path(self) -> str:
        return os.path.join(self.save_dir, "final.pth")

    def save_epoch(
        self,
        *,
        epoch: int,
        global_opt_step: int,
        model: nn.Module,
        model_ema: nn.Module,
        optimizer: torch.optim.Optimizer,
        grad_scaler: Optional[torch.amp.GradScaler],
        student_miou: float,
        ema_miou: float,
        best_student_miou: float,
        best_ema_miou: float,
        best_student_epoch: int,
        best_ema_epoch: int,
        is_best_student: bool,
        is_best_ema: bool,
        is_final: bool = False,
        is_milestone: bool = False,
        research_state: Optional[Dict[str, Any]] = None,
        extra_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload: Dict[str, Any] = {
            "format_version": 2,
            "experiment_id": self.config.get("experiment_id", "unknown"),
            "epoch": int(epoch),
            "global_opt_step": int(global_opt_step),
            "model": clean_state_dict_keys(unwrap_model(model).state_dict()),
            "model_ema": clean_state_dict_keys(unwrap_model(model_ema).state_dict()),
            "optimizer": optimizer.state_dict(),
            "grad_scaler": grad_scaler.state_dict() if grad_scaler is not None else None,
            "student_miou": float(student_miou),
            "ema_miou": float(ema_miou),
            # Retain legacy keys alongside explicit keys for backward compatibility
            "previous_best": float(best_student_miou),
            "previous_best_ema": float(best_ema_miou),
            "best_epoch": int(best_student_epoch),
            "best_epoch_ema": int(best_ema_epoch),
            "best_student_miou": float(best_student_miou),
            "best_ema_miou": float(best_ema_miou),
            "best_student_epoch": int(best_student_epoch),
            "best_ema_epoch": int(best_ema_epoch),
            "rng_states": capture_rng_states(),
            "research_state": research_state or {},
            "extra_metrics": extra_metrics or {},
            "provenance": {
                "config_sha256": self.config_sha256,
                "labeled_split_sha256": self.labeled_split_sha256,
                "unlabeled_split_sha256": self.unlabeled_split_sha256,
                "init_backbone_sha256": self.init_backbone_sha256,
                "git_commit": self.env_metadata.get("git_commit", "unavailable"),
                "env_metadata": self.env_metadata,
            },
            "config": self.config,
        }

        # Rotate existing latest.pth -> latest_backup.pth before atomic replacement
        if os.path.isfile(self.latest_path):
            try:
                shutil.copy2(self.latest_path, self.backup_path)
            except OSError as exc:
                logger.warning("Failed to rotate latest.pth to latest_backup.pth: %s", exc)

        atomic_torch_save(payload, self.latest_path)

        if is_best_student:
            atomic_torch_save(payload, self.best_student_path)
        if is_best_ema:
            atomic_torch_save(payload, self.best_ema_path)
        if is_final:
            atomic_torch_save(payload, self.final_path)
        if is_milestone:
            milestone_path = os.path.join(self.save_dir, f"epoch_{int(epoch):03d}.pth")
            atomic_torch_save(payload, milestone_path)

    def load_external_seed_checkpoint(
        self,
        *,
        seed_ckpt_path: str,
        model: nn.Module,
        model_ema: nn.Module,
        optimizer: torch.optim.Optimizer,
        grad_scaler: Optional[torch.amp.GradScaler],
        restore_rng: bool = True,
    ) -> Dict[str, Any]:
        """
        Seed a fresh isolated continuation directory from an external checkpoint (e.g., Epoch-51
        `best_student.pth` of P06) without touching or mutating the source experiment folder.
        Strictly enforces split SHA-256 identity while permitting intentional config changes
        (such as toggling `research.stabilization.enabled`).
        """
        abs_seed = os.path.abspath(seed_ckpt_path)
        if not os.path.isfile(abs_seed):
            raise FileNotFoundError(
                f"External continuation checkpoint not found at: {abs_seed}"
            )

        ckpt = torch.load(abs_seed, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model" not in ckpt or "model_ema" not in ckpt or "optimizer" not in ckpt:
            raise RuntimeError(
                f"External seed checkpoint {abs_seed} does not contain full training state "
                f"(expected 'model', 'model_ema', and 'optimizer' keys)."
            )

        prov = ckpt.get("provenance", {})
        if prov:
            for key_name, expected_val in (
                ("labeled_split_sha256", self.labeled_split_sha256),
                ("unlabeled_split_sha256", self.unlabeled_split_sha256),
            ):
                saved_val = prov.get(key_name)
                if saved_val and expected_val != "MISSING" and saved_val != expected_val:
                    raise RuntimeError(
                        f"Data split mismatch on external continuation ({key_name}: saved={saved_val[:12]} "
                        f"!= current={expected_val[:12]}). Refusing to contaminate continuation!"
                    )

        unwrap_model(model).load_state_dict(clean_state_dict_keys(ckpt["model"]), strict=True)
        unwrap_model(model_ema).load_state_dict(
            clean_state_dict_keys(ckpt["model_ema"]), strict=True
        )
        optimizer.load_state_dict(ckpt["optimizer"])
        if grad_scaler is not None and ckpt.get("grad_scaler") is not None:
            grad_scaler.load_state_dict(ckpt["grad_scaler"])
        if restore_rng and ckpt.get("rng_states") is not None:
            restore_rng_states(ckpt["rng_states"])

        ckpt["_loaded_from"] = abs_seed
        ckpt["_is_external_seed"] = True
        return ckpt

    def try_resume(
        self,
        *,
        model: nn.Module,
        model_ema: nn.Module,
        optimizer: torch.optim.Optimizer,
        grad_scaler: Optional[torch.amp.GradScaler],
        allow_config_override: bool = False,
        restore_rng: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Attempt safe resumption from latest.pth (falling back to latest_backup.pth on corruption).
        Refuses to resume if split or configuration SHA-256 differs unless explicitly overridden.
        """
        candidates = [p for p in (self.latest_path, self.backup_path) if os.path.isfile(p)]
        if not candidates:
            return None

        ckpt = None
        loaded_from = None
        last_err = None
        for path in candidates:
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                loaded_from = path
                break
            except Exception as exc:
                last_err = exc
                logger.error("Corrupted checkpoint at %s (%s); trying backup...", path, exc)

        if ckpt is None:
            raise RuntimeError(
                f"Existing checkpoint(s) found in {self.save_dir}, but all failed to load! "
                f"Refusing to silently restart from epoch 0. Last error: {last_err}"
            )

        prov = ckpt.get("provenance", {})
        if prov:
            for key_name, expected_val in (
                ("labeled_split_sha256", self.labeled_split_sha256),
                ("unlabeled_split_sha256", self.unlabeled_split_sha256),
            ):
                saved_val = prov.get(key_name)
                if saved_val and expected_val != "MISSING" and saved_val != expected_val:
                    raise RuntimeError(
                        f"Data split mismatch on resume ({key_name}: saved={saved_val[:12]} "
                        f"!= current={expected_val[:12]}). Refusing to contaminate experiment!"
                    )
            saved_cfg_hash = prov.get("config_sha256")
            if (
                saved_cfg_hash
                and saved_cfg_hash != self.config_sha256
                and not allow_config_override
            ):
                raise RuntimeError(
                    f"Config SHA-256 mismatch on resume (saved={saved_cfg_hash[:12]} "
                    f"!= current={self.config_sha256[:12]}). Use a distinct save_path or "
                    f"pass --allow-config-override if intentional."
                )

        unwrap_model(model).load_state_dict(clean_state_dict_keys(ckpt["model"]), strict=True)
        unwrap_model(model_ema).load_state_dict(
            clean_state_dict_keys(ckpt["model_ema"]), strict=True
        )
        optimizer.load_state_dict(ckpt["optimizer"])
        if grad_scaler is not None and ckpt.get("grad_scaler") is not None:
            grad_scaler.load_state_dict(ckpt["grad_scaler"])
        if restore_rng and ckpt.get("rng_states") is not None:
            restore_rng_states(ckpt["rng_states"])

        ckpt["_loaded_from"] = loaded_from
        return ckpt


def load_checkpoint_for_eval(
    model: nn.Module,
    ckpt_path: str,
    target_branch: str = "ema",
) -> Tuple[Dict[str, Any], str]:
    """
    Load either an official HuggingFace UniMatch V2 checkpoint or an EviGeo checkpoint.

    Args:
        model: Unwrapped segmentation model instance.
        ckpt_path: Path to .pth file.
        target_branch: "ema" | "student" | "auto"

    Returns:
        Tuple of (metadata_dict, selected_branch_label).
    """
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    selected_branch = "raw_state_dict"
    meta: Dict[str, Any] = {}

    if isinstance(raw, dict) and ("model_ema" in raw or "model" in raw or "state_dict" in raw):
        for k in (
            "epoch",
            "previous_best",
            "previous_best_ema",
            "best_epoch",
            "best_epoch_ema",
            "best_student_miou",
            "best_ema_miou",
            "student_miou",
            "ema_miou",
            "provenance",
        ):
            if k in raw:
                meta[k] = raw[k]

        if target_branch == "ema" and "model_ema" in raw:
            sd = raw["model_ema"]
            selected_branch = "model_ema"
        elif target_branch == "student" and "model" in raw:
            sd = raw["model"]
            selected_branch = "model"
        elif "model_ema" in raw:
            sd = raw["model_ema"]
            selected_branch = "model_ema"
        elif "model" in raw:
            sd = raw["model"]
            selected_branch = "model"
        else:
            sd = raw["state_dict"]
            selected_branch = "state_dict"
    elif isinstance(raw, dict):
        sd = raw
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(raw)}")

    cleaned = clean_state_dict_keys(sd)
    missing, unexpected = unwrap_model(model).load_state_dict(cleaned, strict=False)

    # Allow ONLY training-only auxiliary head keys to be missing/unexpected when evaluating
    aux_prefixes = ("aux_evi_head.", "feat_predictor.")
    non_aux_missing = [k for k in missing if not k.startswith(aux_prefixes)]
    non_aux_unexpected = [k for k in unexpected if not k.startswith(aux_prefixes)]
    if non_aux_missing or non_aux_unexpected:
        raise RuntimeError(
            f"Strict checkpoint compatibility check failed for {ckpt_path} ({selected_branch})!\n"
            f"  Missing core keys: {non_aux_missing[:10]}\n"
            f"  Unexpected core keys: {non_aux_unexpected[:10]}"
        )

    return meta, selected_branch
