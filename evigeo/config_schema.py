"""Configuration schema, environment-variable interpolation, and SHA-256 hashing."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional

import yaml


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


DEFAULT_CONFIG: Dict[str, Any] = {
    "experiment_id": "unnamed_experiment",
    "stage": "pilot10",  # "eval_only" | "pilot10" | "full100" | "ablation"
    "description": "",
    "seed": 2026,
    "deterministic_cudnn": False,
    "resume_from_checkpoint": None,  # Optional external .pth seed checkpoint for isolated continuation runs
    "save_milestone_epochs": [],     # Optional list of epoch indices (e.g. [50, 51, 52]) to persist as epoch_XX.pth
    # Dataset & splits
    "dataset": "cityscapes",
    "data_root": "${CITYSCAPES_ROOT:-/data/datasets/cityscapes}",
    "nclass": 19,
    "ignore_index": 255,
    "crop_size": 798,
    "labeled_id_path": "splits/cityscapes/1_16/labeled.txt",
    "unlabeled_id_path": "splits/cityscapes/1_16/unlabeled.txt",
    "val_id_path": "splits/cityscapes/val.txt",
    # Model & initialization
    "model": "dpt",
    "backbone": "dinov2_base",
    "pretrained_backbone_path": "${PRETRAINED_DIR:-/data/models/unimatch_v2/pretrained}/dinov2_base.pth",
    "lock_backbone": False,
    "freeze_unused_mask_token": True,
    "comp_drop_mode": "independent_bernoulli",  # "legacy_batch_quota" | "independent_bernoulli"
    "comp_drop_prob": 0.5,
    # Training & single-GPU A100 adaptation
    "epochs": 180,
    "batch_size": 2,             # Micro-batch size per GPU
    "grad_accum_steps": 4,       # 2 * 4 = 8 labeled + 8 unlabeled global batch on 1x A100
    "virtual_ddp_world_size": 4, # Pad epoch length to exact 4-GPU DDP step count (349 on 1/16)
    "num_workers": 4,
    "persistent_workers": True,
    "pin_memory": True,
    "lr": 5.0e-6,
    "lr_multi": 40.0,
    "weight_decay": 0.01,
    "poly_power": 0.9,
    "ema_decay_cap": 0.996,
    "grad_clip_norm": None,      # Optional safety clip (None preserves exact baseline)
    "conf_thresh": 0.95,
    "unlabeled_loss_weight": 1.0,
    "criterion": {
        "name": "OHEM",
        "kwargs": {
            "ignore_index": 255,
            "thresh": 0.7,
            "min_kept": 200000,
            "scale_min_kept_by_batch": True,
            "ref_pixels": 1273608,  # 2 * 798 * 798
        },
    },
    # Precision & performance
    "amp": {
        "enabled": True,
        "dtype": "bfloat16",     # "bfloat16" | "float16" | "float32"
        "fp32_loss_and_ema": True,
    },
    # Evaluation & logging
    "eval": {
        "eval_mode": "sliding_window",
        "eval_every_epochs": 1,
        "multiplier": 14,
        "compute_boundary_iou": True,
        "boundary_dilation_px": 3,
        "compute_calibration": True,
        "ece_bins": 15,
    },
    "logging": {
        "save_path": "${OUTPUT_ROOT:-/data/outputs/unimatch_v2}/unnamed_experiment",
        "log_interval_Divisor": 8,
        "use_tensorboard": True,
    },
    # Research switches: ALL disabled by default so baseline configs stay 100% pure
    "research": {
        "method_variant": "baseline",  # "baseline" | "evigeo" | "evigeo_v2"
        "uses_external_pretrained_model": False,
        "eadr": {
            "enabled": False,
            "use_dirichlet_head": True,
            "evi_hidden_dim": 64,
            "evi_loss_weight": 0.05,
            "evi_kl_weight": 0.02,
            "evi_kl_anneal_epochs": 10,
            "evi_feat_grad_scale": 0.0,  # 0.0 = stop-gradient into DPT features (safe for OHEM)
            "use_class_adaptive_thresh": True,
            "tau_base": 0.95,
            "tau_min": 0.82,
            "tau_max": 0.95,
            "class_gamma": 0.25,
            "ema_class_momentum": 0.995,
            "vacuity_strict_max": 0.65,
            "vacuity_recover_max": 0.35,
            "use_dual_view_agreement": True,
            "agreement_recover_min": 0.82,
            "entropy_exp": 0.5,
            "vacuity_exp": 0.5,
            "agreement_exp": 0.5,
            "warmup_epochs": 2,
        },
        "pgc": {
            "enabled": False,
            "cutmix_seam_suppress": True,
            "seam_radius_px": 3,
            "seam_suppress_alpha": 0.75,
            "chromatic_boundary_boost": True,
            "boundary_boost_lambda": 0.5,
            "grad_sigma": 0.25,
            "bounded_tail_focus": True,
            "tail_power": 0.15,
            "tail_max_mult": 1.5,
            "normalize_weights": True,
            "reliability_cutmix": False,
            "rel_cutmix_candidates": 4,
        },
        "grad_harmonizer": {
            "enabled": False,
            "monitor_only": False,
            "conflict_damping_eta": 0.5,
            "min_unlabeled_scale": 0.5,
            "ema_smoothing": 0.9,
        },
        "temporal_anchor": {
            "enabled": False,
            "slow_ema_decay": 0.9992,
            "disagreement_penalty": 0.3,
        },
        # EviGeo-SSL v2 (ProtoGeo-SSL) modular configurations
        "dpr": {
            "enabled": False,
            "proto_temp": 0.10,
            "labeled_proto_momentum": 0.98,
            "teacher_proto_momentum": 0.995,
            "teacher_proto_conf_min": 0.97,
            "min_labeled_px": 4,
            "min_teacher_px": 16,
            "sup_proto_weight": 0.10,
            "tau_base": 0.95,
            "tau_recover_base": 0.80,
            "tau_min": 0.68,
            "class_gamma": 0.35,
            "ema_class_momentum": 0.99,
            "min_recover_weight": 0.55,
            "warmup_epochs": 2,
            "contradiction_temper_epoch": 15,
            "contradiction_proto_prob_max": 0.15,
            "contradiction_weight": 0.65,
            "use_debiased_soft_targets": True,
            "proto_blend_beta": 0.25,
            "sharpen_temp": 0.50,
            "proto_top2_min_prob": 0.15,
            "rescue_min_clf_prob": 0.25,
            "rescue_min_fused_prob": 0.55,
        },
        "sgmix": {
            "enabled": False,
            "mix_prob": 0.65,
            "max_classes_per_sample": 4,
            "min_class_pixels": 64,
            "max_paste_fraction": 0.38,
            "freq_power": 0.50,
            "photometric_match": True,
            "target_classes": [3, 4, 5, 6, 7, 9, 11, 12, 14, 15, 16, 17, 18],
        },
        "hr_feat_distill": {
            "enabled": False,
            "predictor_hidden_dim": 64,
            "loss_weight": 0.15,
            "boundary_focus": 1.50,
            "seam_margin": 0.02,
            "warmup_epochs": 2,
        },
        "mab_loss": {
            "enabled": False,
            "sup_soft_iou_weight": 0.25,
            "sup_iou_min_pixels": 32,
            "unsup_hard_blend": 0.30,
            "unsup_hard_thresh_ce": 0.3567,
            "unsup_min_kept": 200000,
            "unsup_ref_pixels": 1273608,
            "unsup_max_ce_cap": 3.50,
            "hard_warmup_epochs": 2,
        },
        # EviGeo-SSL v2.1 Optimization & Feature-Jacobian Stabilization (disabled by default for V2 parity)
        "stabilization": {
            "enabled": False,
            # Layer 1: Smooth L2 norm floor + residual predictor bound + denominator floors
            "norm_floor": 0.35,
            "max_predictor_residual_ratio": 0.70,
            "min_proto_valid_px": 2048,
            "erode_proto_ignore_border": True,
            "min_distill_weight_sum": 2048.0,
            "sgmix_dilate_px": 15,
            "ignore_dilate_px": 7,
            "soft_iou_min_union_px": 128.0,
            "log_damp_global_unsup_ce": True,
            # Layer 2: Auxiliary feature-bridge gradient safety bound on DPT `path_1`
            "aux_feat_max_tensor_grad_norm": 0.15,
            "aux_feat_max_pixel_grad_norm": 0.01,
            # Layer 3: Parameter-wise AGC + EMA-tracked spike-aware global clipping + non-finite skip
            "use_agc": True,
            "agc_clip_backbone": 0.04,
            "agc_clip_decoder": 0.08,
            "agc_eps": 1.0e-3,
            "use_adaptive_global_clip": True,
            "grad_ema_momentum": 0.98,
            "grad_ema_init": 9.0,
            "grad_ema_min": 6.0,
            "grad_ema_max": 16.0,
            "spike_clip_mult": 2.0,
            "global_clip_floor": 16.0,
            "global_clip_ceiling": 22.0,
            "skip_nonfinite_steps": True,
            "extreme_abort_norm": 0.0,
            # Layer 4: Validation-free spike-shielded & late-horizon scheduled EMA assimilation
            "use_spike_shielded_ema": True,
            "ema_spike_thresh_mult": 2.5,
            "ema_spike_damping": 0.20,
            "use_late_ema_tightening": True,
            "late_ema_start_frac": 0.70,
            "late_ema_decay_cap": 0.9975,
            # Forensic spike threshold for detailed telemetry
            "forensic_spike_warn_norm": 25.0,
        },
    },
}


def _expand_env_vars(obj: Any) -> Any:
    """Recursively expand ${VAR:-default} expressions in strings."""
    if isinstance(obj, str):
        def _repl(match: re.Match) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default_val)
        return _ENV_PATTERN.sub(_repl, obj)
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(v) for v in obj]
    return obj


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = deepcopy(base)
    for k, v in override.items():
        if k == "_base_":
            continue
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = deepcopy(v)
    return merged


def _load_yaml_with_base(path: str, visited: Optional[set] = None) -> Dict[str, Any]:
    abs_path = os.path.abspath(path)
    if visited is None:
        visited = set()
    if abs_path in visited:
        raise ValueError(f"Circular _base_ inheritance detected at {abs_path}")
    visited.add(abs_path)

    with open(abs_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file {abs_path} must contain a YAML mapping.")

    if "_base_" in raw and raw["_base_"]:
        base_rel = raw["_base_"]
        base_path = (
            base_rel
            if os.path.isabs(base_rel)
            else os.path.join(os.path.dirname(abs_path), base_rel)
        )
        parent = _load_yaml_with_base(base_path, visited=visited)
        return _deep_merge(parent, raw)
    return raw


def _parse_scalar(val_str: str) -> Any:
    low = val_str.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("none", "null"):
        return None
    try:
        return int(val_str)
    except ValueError:
        pass
    try:
        return float(val_str)
    except ValueError:
        pass
    return val_str


def apply_cli_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Apply dot-separated key=value CLI overrides cleanly."""
    if not overrides:
        return cfg
    out = deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid CLI override '{item}': expected key.subkey=value")
        key_path, raw_val = item.split("=", 1)
        keys = key_path.strip().split(".")
        cursor = out
        for k in keys[:-1]:
            if k not in cursor or not isinstance(cursor[k], dict):
                cursor[k] = {}
            cursor = cursor[k]
        cursor[keys[-1]] = _parse_scalar(raw_val.strip())
    return out


def validate_config(cfg: Dict[str, Any]) -> None:
    """Validate scientific and architectural invariants on configuration."""
    backbone = cfg["backbone"]
    patch_size = 16 if backbone.startswith("dinov3_") else 14
    if cfg["crop_size"] % patch_size != 0:
        raise ValueError(
            f"crop_size={cfg['crop_size']} must be divisible by patch_size={patch_size} for backbone={backbone}"
        )
    if cfg["batch_size"] < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg['batch_size']}")
    if cfg["grad_accum_steps"] < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {cfg['grad_accum_steps']}")
    if not (0.0 <= float(cfg["conf_thresh"]) <= 1.0):
        raise ValueError(f"conf_thresh must be in [0, 1], got {cfg['conf_thresh']}")

    variant = cfg["research"]["method_variant"]
    if variant not in ("baseline", "evigeo", "evigeo_v2"):
        raise ValueError(f"Unknown research.method_variant='{variant}'")

    if variant == "baseline":
        # Guard: ensure no research loss/weighting module was accidentally turned on in a baseline run!
        eadr_on = bool(cfg["research"]["eadr"]["enabled"])
        pgc_on = bool(cfg["research"]["pgc"]["enabled"])
        gh_on = bool(cfg["research"]["grad_harmonizer"]["enabled"]) and not bool(
            cfg["research"]["grad_harmonizer"]["monitor_only"]
        )
        ta_on = bool(cfg["research"]["temporal_anchor"]["enabled"])
        dpr_on = bool(cfg["research"]["dpr"]["enabled"])
        sgmix_on = bool(cfg["research"]["sgmix"]["enabled"])
        fd_on = bool(cfg["research"]["hr_feat_distill"]["enabled"])
        mab_on = bool(cfg["research"]["mab_loss"]["enabled"])
        if any([eadr_on, pgc_on, gh_on, ta_on, dpr_on, sgmix_on, fd_on, mab_on]):
            raise ValueError(
                "Configuration mismatch: research.method_variant='baseline' cannot enable active "
                "research modules (eadr/pgc/grad_harmonizer/temporal_anchor/dpr/sgmix/hr_feat_distill/mab_loss). "
                "Set method_variant='evigeo' or 'evigeo_v2'."
            )


def load_experiment_config(
    config_path: str,
    cli_overrides: Optional[List[str]] = None,
    expand_env: bool = True,
) -> Dict[str, Any]:
    """Load YAML config with defaults, _base_ inheritance, CLI overrides, and validation."""
    user_cfg = _load_yaml_with_base(config_path)
    merged = _deep_merge(DEFAULT_CONFIG, user_cfg)
    merged = apply_cli_overrides(merged, cli_overrides)
    if expand_env:
        merged = _expand_env_vars(merged)
    validate_config(merged)
    return merged


def compute_config_hash(cfg: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 of semantic configuration (excluding volatile paths)."""
    filtered = deepcopy(cfg)
    # Exclude pure output/resume/milestone directives so historical configs preserve exact SHA-256 hashes
    if "logging" in filtered and isinstance(filtered["logging"], dict):
        filtered["logging"].pop("save_path", None)
    filtered.pop("data_root", None)
    filtered.pop("resume_from_checkpoint", None)
    filtered.pop("save_milestone_epochs", None)
    if "research" in filtered and isinstance(filtered["research"], dict):
        if filtered["research"].get("stabilization") == DEFAULT_CONFIG["research"]["stabilization"]:
            filtered["research"].pop("stabilization", None)
    canonical = json.dumps(filtered, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 digest of a file on disk."""
    if not os.path.isfile(path):
        return "MISSING"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
