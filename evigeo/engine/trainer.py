"""
Unified Single-A100 (and optional Multi-GPU DDP) Semi-Supervised Segmentation Trainer.

Supports:
  - 100% faithful UniMatch V2 baseline reproduction (`research.method_variant: "baseline"`)
  - Proposed EviGeo-SSL method & individual component ablations (`research.method_variant: "evigeo"`)
  - Exact 4-GPU DDP optimizer-step equivalence on 1x A100 via micro-batch gradient accumulation
  - BF16 TensorCore forward/backward with FP32 loss, OHEM, Dirichlet, and EMA updates
  - Atomic checkpointing (`latest`, `latest_backup`, `best_student`, `best_ema`, `final`) & safe resume
"""

from __future__ import annotations

from copy import deepcopy
import math
import os
import pprint
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

from evigeo.checkpoint_manager import CheckpointManager, unwrap_model
from evigeo.config_schema import compute_config_hash, compute_file_sha256
from evigeo.data.safe_semi_dataset import SafeSemiDataset
from evigeo.data.samplers import DDPEquivalentSampler
from evigeo.engine.stabilizer import BoundedGradHook, OptimizationStabilizer
from evigeo.eval.evaluator import evaluate_segmentation
from evigeo.logger_monitor import StructuredExperimentLogger
from evigeo.losses.metric_aligned_loss import (
    PresentClassSoftIoULoss,
    compute_double_verified_unsup_loss,
)
from evigeo.losses.safe_ohem import SafeProbOhemCrossEntropy2d
from evigeo.methods.evidential_reliability import EADRReliabilityModule, compute_dirichlet_evidential_loss
from evigeo.methods.feature_distillation import HighResFeatureDistillation
from evigeo.methods.geometric_consistency import PatchGeometricConsistency
from evigeo.methods.grad_harmonizer import TerminalHeadGradHarmonizer
from evigeo.methods.prototype_reliability import DualSpacePrototypeReliability
from evigeo.methods.structure_mix import StructureGroundedMix
from evigeo.methods.temporal_anchor import SlowEMATemporalAnchor
from evigeo.models.evigeo_dpt import EviGeoDPT, build_segmentor_from_config
from evigeo.reproducibility import build_worker_init_fn, collect_environment_metadata, seed_everything
from util.classes import CLASSES
from util.utils import AverageMeter, count_params


def _resolve_amp_dtype(amp_cfg: Dict[str, Any]) -> Tuple[bool, torch.dtype]:
    if not bool(amp_cfg.get("enabled", True)):
        return False, torch.float32
    dtype_str = str(amp_cfg.get("dtype", "bfloat16")).lower()
    if dtype_str in ("bf16", "bfloat16"):
        return True, torch.bfloat16
    if dtype_str in ("fp16", "float16"):
        return True, torch.float16
    return False, torch.float32


def _setup_runtime_device() -> Tuple[torch.device, int, int, bool]:
    """Initialize either standalone single-GPU/CPU execution or torchrun DDP cleanly."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)
        return torch.device("cuda", local_rank), rank, world_size, True

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        return torch.device("cuda", 0), 0, 1, False
    return torch.device("cpu"), 0, 1, False


def _cutmix_2d(tensor_2d: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    return torch.where(box.eq(1), tensor_2d.flip(0), tensor_2d)


def _cutmix_image(img: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    mask_3c = box.unsqueeze(1).expand_as(img).eq(1)
    return torch.where(mask_3c, img.flip(0), img)


class SemiSegResearchTrainer:
    """End-to-end trainer for baseline UniMatch V2 and EviGeo-SSL experiments."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        *,
        max_epochs_override: Optional[int] = None,
        max_opt_steps_per_epoch: Optional[int] = None,
        allow_config_override: bool = False,
        skip_val: bool = False,
        resume_from_checkpoint: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.max_epochs_override = max_epochs_override
        self.max_opt_steps_per_epoch = max_opt_steps_per_epoch
        self.allow_config_override = allow_config_override
        self.skip_val = skip_val
        self.resume_from_checkpoint = resume_from_checkpoint or cfg.get("resume_from_checkpoint")

        self.device, self.rank, self.world_size, self.is_ddp = _setup_runtime_device()
        seed_everything(int(cfg["seed"]) + self.rank, bool(cfg.get("deterministic_cudnn", False)))

        self.save_path = os.path.abspath(cfg["logging"]["save_path"])
        self.exp_logger = StructuredExperimentLogger(
            save_path=self.save_path,
            experiment_id=str(cfg["experiment_id"]),
            use_tensorboard=bool(cfg["logging"].get("use_tensorboard", True)),
            rank=self.rank,
        )

        self.env_meta = collect_environment_metadata()
        self.cfg_hash = compute_config_hash(cfg)
        self.lab_hash = compute_file_sha256(cfg["labeled_id_path"])
        self.unlab_hash = compute_file_sha256(cfg["unlabeled_id_path"])
        self.init_bb_hash = compute_file_sha256(cfg["pretrained_backbone_path"])

        self.amp_enabled, self.amp_dtype = _resolve_amp_dtype(cfg["amp"])
        if self.device.type != "cuda":
            self.amp_enabled, self.amp_dtype = False, torch.float32

        self.grad_scaler: Optional[torch.amp.GradScaler] = (
            torch.amp.GradScaler("cuda", enabled=True)
            if (self.amp_enabled and self.amp_dtype == torch.float16)
            else None
        )

        self._build_datasets_and_loaders()
        self._build_models_and_criteria()

        self.ckpt_mgr = CheckpointManager(
            save_dir=self.save_path,
            config=cfg,
            config_sha256=self.cfg_hash,
            labeled_split_sha256=self.lab_hash,
            unlabeled_split_sha256=self.unlab_hash,
            init_backbone_sha256=self.init_bb_hash,
            env_metadata=self.env_meta,
        )

    def _build_datasets_and_loaders(self) -> None:
        cfg = self.cfg
        self.trainset_u = SafeSemiDataset(
            name=cfg["dataset"],
            root=cfg["data_root"],
            mode="train_u",
            size=int(cfg["crop_size"]),
            id_path=cfg["unlabeled_id_path"],
        )
        # Upsample labeled set length to match unlabeled set length (exact upstream convention)
        self.trainset_l = SafeSemiDataset(
            name=cfg["dataset"],
            root=cfg["data_root"],
            mode="train_l",
            size=int(cfg["crop_size"]),
            id_path=cfg["labeled_id_path"],
            nsample=len(self.trainset_u),
        )
        self.valset = SafeSemiDataset(
            name=cfg["dataset"],
            root=cfg["data_root"],
            mode="val",
            val_id_path=cfg.get("val_id_path", f"splits/{cfg['dataset']}/val.txt"),
        )

        worker_init = build_worker_init_fn(int(cfg["seed"]) + self.rank * 100)
        nw = int(cfg.get("num_workers", 4))
        persist = bool(cfg.get("persistent_workers", True)) and nw > 0
        pin = bool(cfg.get("pin_memory", True)) and self.device.type == "cuda"

        if self.is_ddp:
            self.sampler_l = torch.utils.data.distributed.DistributedSampler(
                self.trainset_l, shuffle=True, seed=int(cfg["seed"])
            )
            self.sampler_u = torch.utils.data.distributed.DistributedSampler(
                self.trainset_u, shuffle=True, seed=int(cfg["seed"])
            )
        else:
            virt_ws = int(cfg.get("virtual_ddp_world_size", 4))
            self.sampler_l = DDPEquivalentSampler(
                self.trainset_l, virtual_world_size=virt_ws, shuffle=True, seed=int(cfg["seed"])
            )
            self.sampler_u = DDPEquivalentSampler(
                self.trainset_u, virtual_world_size=virt_ws, shuffle=True, seed=int(cfg["seed"]) + 17
            )

        bs = int(cfg["batch_size"])
        self.trainloader_l = DataLoader(
            self.trainset_l,
            batch_size=bs,
            sampler=self.sampler_l,
            num_workers=nw,
            pin_memory=pin,
            persistent_workers=persist,
            drop_last=True,
            worker_init_fn=worker_init,
        )
        self.trainloader_u = DataLoader(
            self.trainset_u,
            batch_size=bs,
            sampler=self.sampler_u,
            num_workers=nw,
            pin_memory=pin,
            persistent_workers=persist,
            drop_last=True,
            worker_init_fn=worker_init,
        )
        # Single non-duplicating sequential validation loader over all 500 val images
        self.valloader = DataLoader(
            self.valset,
            batch_size=1,
            shuffle=False,
            num_workers=max(1, min(2, nw)) if nw > 0 else 0,
            pin_memory=pin,
            drop_last=False,
        )

    def _build_models_and_criteria(self) -> None:
        cfg = self.cfg
        raw_model: EviGeoDPT = build_segmentor_from_config(cfg, load_pretrained_backbone=True)
        raw_model = raw_model.to(self.device)

        backbone_params = [p for p in raw_model.backbone.parameters() if p.requires_grad]
        decoder_params = [
            p for name, p in raw_model.named_parameters() if ("backbone" not in name and p.requires_grad)
        ]

        self.optimizer = AdamW(
            [
                {"params": backbone_params, "lr": float(cfg["lr"])},
                {"params": decoder_params, "lr": float(cfg["lr"]) * float(cfg["lr_multi"])},
            ],
            lr=float(cfg["lr"]),
            betas=(0.9, 0.999),
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )

        if self.is_ddp:
            self.model: nn.Module = nn.parallel.DistributedDataParallel(
                raw_model,
                device_ids=[self.device.index],
                output_device=self.device.index,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )
        else:
            self.model = raw_model

        self.model_ema: EviGeoDPT = deepcopy(unwrap_model(self.model)).to(self.device)
        self.model_ema.eval()
        for p in self.model_ema.parameters():
            p.requires_grad_(False)

        crit_cfg = cfg["criterion"]
        if crit_cfg["name"] == "CELoss":
            self.criterion_l: nn.Module = nn.CrossEntropyLoss(
                ignore_index=int(crit_cfg["kwargs"].get("ignore_index", 255))
            ).to(self.device)
        elif crit_cfg["name"] == "OHEM":
            self.criterion_l = SafeProbOhemCrossEntropy2d(**crit_cfg["kwargs"]).to(self.device)
        else:
            raise NotImplementedError(f"Criterion '{crit_cfg['name']}' is not implemented.")

        self.criterion_u_none = nn.CrossEntropyLoss(reduction="none").to(self.device)

        # Modular EviGeo-SSL v1, v2 & v2.1 stabilization components (pure pass-through when disabled!)
        res_cfg = cfg["research"]
        stab_cfg = res_cfg.get("stabilization", {})
        stab_on = bool(stab_cfg.get("enabled", False))

        self.eadr_mod = EADRReliabilityModule(int(cfg["nclass"]), res_cfg["eadr"]).to(self.device)
        self.pgc_mod = PatchGeometricConsistency(int(cfg["nclass"]), res_cfg["pgc"]).to(self.device)
        self.grad_harmonizer = TerminalHeadGradHarmonizer(res_cfg["grad_harmonizer"]).to(self.device)
        self.temporal_anchor = SlowEMATemporalAnchor(self.model_ema, res_cfg["temporal_anchor"]).to(self.device)

        self.dpr_mod = DualSpacePrototypeReliability(
            int(cfg["nclass"]),
            raw_model.features_dim,
            res_cfg["dpr"],
            cfg_stab=stab_cfg,
        ).to(self.device)
        self.sgmix_mod = StructureGroundedMix(int(cfg["nclass"]), res_cfg["sgmix"]).to(self.device)
        self.feat_distill_mod = HighResFeatureDistillation(
            res_cfg["hr_feat_distill"],
            cfg_stab=stab_cfg,
        ).to(self.device)
        self.soft_iou_criterion = PresentClassSoftIoULoss(
            nclass=int(cfg["nclass"]),
            ignore_index=int(cfg.get("ignore_index", 255)),
            min_pixels=int(res_cfg["mab_loss"].get("sup_iou_min_pixels", 32)),
            min_union_pixels=(
                float(stab_cfg.get("soft_iou_min_union_px", 128.0)) if stab_on else 0.0
            ),
        ).to(self.device)
        self.stabilizer = OptimizationStabilizer(stab_cfg).to(self.device)

    def _capture_research_state(self) -> Dict[str, Any]:
        return {
            "eadr": self.eadr_mod.state_dict(),
            "pgc": self.pgc_mod.state_dict(),
            "grad_harmonizer": self.grad_harmonizer.state_dict(),
            "dpr": self.dpr_mod.state_dict(),
            "sgmix": self.sgmix_mod.state_dict(),
            "stabilizer": self.stabilizer.state_dict(),
        }

    def _restore_research_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        if "eadr" in state:
            self.eadr_mod.load_state_dict(state["eadr"], strict=False)
        if "pgc" in state:
            self.pgc_mod.load_state_dict(state["pgc"], strict=False)
        if "grad_harmonizer" in state:
            self.grad_harmonizer.load_state_dict(state["grad_harmonizer"], strict=False)
        if "dpr" in state:
            self.dpr_mod.load_state_dict(state["dpr"], strict=False)
        if "sgmix" in state:
            self.sgmix_mod.load_state_dict(state["sgmix"], strict=False)
        if "stabilizer" in state:
            self.stabilizer.load_state_dict(state["stabilizer"], strict=False)

    def train(self) -> Dict[str, Any]:
        cfg = self.cfg
        grad_accum = max(1, int(cfg.get("grad_accum_steps", 4)) if not self.is_ddp else int(cfg.get("grad_accum_steps", 1)))
        micro_batches_per_epoch = len(self.trainloader_u)
        # Drop incomplete trailing accumulation window by default to keep exact global batch = 8
        drop_incomplete_accum = bool(cfg.get("drop_incomplete_accum", True))
        if drop_incomplete_accum and micro_batches_per_epoch >= grad_accum:
            opt_steps_per_epoch = micro_batches_per_epoch // grad_accum
            usable_micro_batches = opt_steps_per_epoch * grad_accum
        else:
            opt_steps_per_epoch = math.ceil(micro_batches_per_epoch / grad_accum)
            usable_micro_batches = micro_batches_per_epoch

        schedule_epochs = int(cfg.get("schedule_epochs") or cfg["epochs"])
        horizon_epochs = int(cfg.get("stop_at_epoch") or cfg["epochs"])
        target_epochs = int(self.max_epochs_override) if self.max_epochs_override is not None else horizon_epochs
        total_schedule_opt_steps = max(1, opt_steps_per_epoch * schedule_epochs)
        milestone_epochs = {int(ep) for ep in (cfg.get("save_milestone_epochs") or [])}

        raw_net: EviGeoDPT = unwrap_model(self.model)  # type: ignore[assignment]
        self.exp_logger.info("Configuration & Provenance:\n%s", pprint.pformat({
            "experiment_id": cfg["experiment_id"],
            "method_variant": cfg["research"]["method_variant"],
            "stabilization_enabled": bool(cfg["research"].get("stabilization", {}).get("enabled", False)),
            "backbone": cfg["backbone"],
            "config_sha256": self.cfg_hash,
            "labeled_split_sha256": self.lab_hash,
            "unlabeled_split_sha256": self.unlab_hash,
            "init_backbone_sha256": self.init_bb_hash,
            "resume_from_checkpoint": self.resume_from_checkpoint,
            "git_commit": self.env_meta.get("git_commit"),
            "device": str(self.device),
            "amp": {"enabled": self.amp_enabled, "dtype": str(self.amp_dtype)},
            "micro_batch_size": cfg["batch_size"],
            "grad_accum_steps": grad_accum,
            "effective_global_batch": int(cfg["batch_size"]) * grad_accum * self.world_size,
            "opt_steps_per_epoch": opt_steps_per_epoch,
            "schedule_epochs": schedule_epochs,
            "horizon_epochs": horizon_epochs,
            "target_epochs": target_epochs,
            "total_schedule_opt_steps": total_schedule_opt_steps,
        }))
        self.exp_logger.info(
            "Model Params — Total: %.2fM | Encoder: %.2fM | Decoder: %.2fM | AuxEvi: %.3fM | FeatPred: %.3fM",
            count_params(raw_net),
            count_params(raw_net.backbone),
            count_params(raw_net.head),
            count_params(raw_net.aux_evi_head) if raw_net.aux_evi_head is not None else 0.0,
            count_params(raw_net.feat_predictor) if raw_net.feat_predictor is not None else 0.0,
        )

        start_epoch = 0
        global_opt_step = 0
        best_student_miou, best_ema_miou = 0.0, 0.0
        best_student_epoch, best_ema_epoch = 0, 0
        best_ema_boundary_iou: Optional[float] = None
        best_ema_small_obj_miou: Optional[float] = None
        best_ema_tail_miou: Optional[float] = None
        best_ema_ece: Optional[float] = None
        prior_gpu_seconds = 0.0

        resumed = self.ckpt_mgr.try_resume(
            model=self.model,
            model_ema=self.model_ema,
            optimizer=self.optimizer,
            grad_scaler=self.grad_scaler,
            allow_config_override=self.allow_config_override,
            restore_rng=True,
        )
        if resumed is None and self.resume_from_checkpoint:
            resumed = self.ckpt_mgr.load_external_seed_checkpoint(
                seed_ckpt_path=str(self.resume_from_checkpoint),
                model=self.model,
                model_ema=self.model_ema,
                optimizer=self.optimizer,
                grad_scaler=self.grad_scaler,
                restore_rng=True,
            )

        if resumed is not None:
            start_epoch = int(resumed["epoch"]) + 1
            global_opt_step = int(resumed.get("global_opt_step", start_epoch * opt_steps_per_epoch))
            best_student_miou = float(resumed.get("best_student_miou", resumed.get("previous_best", 0.0)))
            best_ema_miou = float(resumed.get("best_ema_miou", resumed.get("previous_best_ema", 0.0)))
            best_student_epoch = int(resumed.get("best_student_epoch", resumed.get("best_epoch", 0)))
            best_ema_epoch = int(resumed.get("best_ema_epoch", resumed.get("best_epoch_ema", 0)))
            ext_m = resumed.get("extra_metrics", {})
            prior_gpu_seconds = float(ext_m.get("cumulative_gpu_hours", 0.0)) * 3600.0
            best_ema_boundary_iou = ext_m.get("best_ema_boundary_iou")
            best_ema_small_obj_miou = ext_m.get("best_ema_small_obj_miou")
            best_ema_tail_miou = ext_m.get("best_ema_tail_miou")
            best_ema_ece = ext_m.get("best_ema_ece")
            self._restore_research_state(resumed.get("research_state", {}))
            seed_tag = " [EXTERNAL CONTINUATION SEED]" if resumed.get("_is_external_seed") else ""
            self.exp_logger.info(
                "Resumed safely%s from %s at epoch %d (Student: %.3f%% @ep-%d | Best EMA: %.3f%% @ep-%d)",
                seed_tag,
                resumed.get("_loaded_from"),
                start_epoch - 1,
                best_student_miou,
                best_student_epoch,
                best_ema_miou,
                best_ema_epoch,
            )

        variant = str(cfg["research"]["method_variant"])
        is_evigeo = variant == "evigeo"
        is_evigeo_v2 = variant == "evigeo_v2"
        eadr_cfg = cfg["research"]["eadr"]
        dpr_cfg = cfg["research"]["dpr"]
        fd_cfg = cfg["research"]["hr_feat_distill"]
        mab_cfg = cfg["research"]["mab_loss"]
        stab_cfg = cfg["research"].get("stabilization", {})
        stab_on = bool(stab_cfg.get("enabled", False))
        aux_max_tensor_gn = float(stab_cfg.get("aux_feat_max_tensor_grad_norm", 0.15))
        aux_max_pixel_gn = float(stab_cfg.get("aux_feat_max_pixel_grad_norm", 0.01))
        log_damp_global_ce = bool(stab_cfg.get("log_damp_global_unsup_ce", True)) if stab_on else False

        need_evi_head = is_evigeo and bool(eadr_cfg["enabled"]) and bool(eadr_cfg["use_dirichlet_head"])
        need_feat_pred = is_evigeo_v2 and bool(fd_cfg.get("enabled", False)) and (raw_net.feat_predictor is not None)
        mab_on = is_evigeo_v2 and bool(mab_cfg.get("enabled", False))
        sup_iou_weight = float(mab_cfg.get("sup_soft_iou_weight", 0.25)) if mab_on else 0.0
        sup_proto_weight = (
            float(dpr_cfg.get("sup_proto_weight", 0.10))
            if (is_evigeo_v2 and bool(dpr_cfg.get("enabled", False)))
            else 0.0
        )
        unsup_hard_blend = float(mab_cfg.get("unsup_hard_blend", 0.30)) if mab_on else 0.0
        unsup_hard_thresh = float(mab_cfg.get("unsup_hard_thresh_ce", 0.3567))
        unsup_min_kept = int(mab_cfg.get("unsup_min_kept", 200000))
        unsup_ref_px = int(mab_cfg.get("unsup_ref_pixels", 1273608))
        unsup_max_ce = float(mab_cfg.get("unsup_max_ce_cap", 3.50))
        hard_warm_ep = int(mab_cfg.get("hard_warmup_epochs", 2))
        ignore_idx = int(cfg.get("ignore_index", 255))

        conf_thresh = float(cfg["conf_thresh"])
        unsup_weight = float(cfg.get("unlabeled_loss_weight", 1.0))
        poly_power = float(cfg.get("poly_power", 0.9))
        ema_cap = float(cfg.get("ema_decay_cap", 0.996))
        grad_clip = cfg.get("grad_clip_norm")
        log_every = max(1, opt_steps_per_epoch // max(1, int(cfg["logging"].get("log_interval_Divisor", 8))))

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        run_wall_t0 = time.time()
        final_summary: Dict[str, Any] = {}

        # Derive exact unique raw image counts for standardized reporting
        with open(cfg["labeled_id_path"], "r", encoding="utf-8") as fl:
            n_unique_labeled = sum(1 for ln in fl if ln.strip())
        n_unique_unlabeled = len(self.trainset_u)

        for epoch in range(start_epoch, target_epochs):
            ep_t0 = time.time()
            self.exp_logger.info(
                "===========> Epoch %d/%d | Best Student: %.2f%% @ep-%d | Best EMA: %.2f%% @ep-%d",
                epoch,
                target_epochs - 1,
                best_student_miou,
                best_student_epoch,
                best_ema_miou,
                best_ema_epoch,
            )

            self.sampler_l.set_epoch(epoch)
            self.sampler_u.set_epoch(epoch)
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)

            m_loss = AverageMeter()
            m_loss_x = AverageMeter()
            m_loss_u = AverageMeter()
            m_loss_evi = AverageMeter()
            m_loss_iou = AverageMeter()
            m_loss_proto = AverageMeter()
            m_loss_feat = AverageMeter()
            m_accept = AverageMeter()

            kl_anneal_ep = max(1, int(eadr_cfg.get("evi_kl_anneal_epochs", 10)))
            cur_kl_weight = float(eadr_cfg.get("evi_kl_weight", 0.02)) * min(1.0, float(epoch + 1) / float(kl_anneal_ep))
            evi_loss_weight = float(eadr_cfg.get("evi_loss_weight", 0.05)) if need_evi_head else 0.0
            eff_fd_weight = self.feat_distill_mod.get_effective_weight(epoch) if is_evigeo_v2 else 0.0
            hard_ramp = (
                min(1.0, float(epoch + 1) / float(hard_warm_ep + 1))
                if (hard_warm_ep > 0 and epoch < hard_warm_ep)
                else 1.0
            )
            eff_hard_blend = unsup_hard_blend * hard_ramp

            step_t0 = time.time()
            accum_loss_val = 0.0
            accum_lx_val = 0.0
            accum_lu_val = 0.0
            accum_le_val = 0.0
            accum_liou_val = 0.0
            accum_lproto_val = 0.0
            accum_lfeat_val = 0.0
            accum_acc_val = 0.0
            last_eadr_stats: Dict[str, Any] = {}
            last_v2_stats: Dict[str, Any] = {}
            last_gh_stats: Dict[str, Any] = {}
            window_branch_gn: Dict[str, float] = {}
            ep_pre_grad_norms: List[float] = []
            ep_post_grad_norms: List[float] = []
            ep_spike_steps = 0
            ep_skipped_steps = 0

            effective_max_opt = (
                min(opt_steps_per_epoch, int(self.max_opt_steps_per_epoch))
                if self.max_opt_steps_per_epoch is not None
                else opt_steps_per_epoch
            )

            paired_loader = zip(self.trainloader_l, self.trainloader_u)
            for micro_idx, (
                (img_x, mask_x),
                (img_u_w, img_u_s1, img_u_s2, ignore_mask, cutmix_box1, cutmix_box2),
            ) in enumerate(paired_loader):
                if micro_idx >= usable_micro_batches:
                    break
                opt_idx_in_epoch = micro_idx // grad_accum
                if opt_idx_in_epoch >= effective_max_opt:
                    break

                # Determine actual size of current accumulation window (handles tail windows if enabled)
                window_start = opt_idx_in_epoch * grad_accum
                eff_accum = min(grad_accum, usable_micro_batches - window_start)
                is_window_end = ((micro_idx + 1 - window_start) == eff_accum)

                img_x = img_x.to(self.device, non_blocking=True)
                mask_x = mask_x.to(self.device, non_blocking=True).long()
                img_u_w = img_u_w.to(self.device, non_blocking=True)
                img_u_s1 = img_u_s1.to(self.device, non_blocking=True)
                img_u_s2 = img_u_s2.to(self.device, non_blocking=True)
                ignore_mask = ignore_mask.to(self.device, non_blocking=True).long()
                cutmix_box1 = cutmix_box1.to(self.device, non_blocking=True).long()
                cutmix_box2 = cutmix_box2.to(self.device, non_blocking=True).long()

                ddp_no_sync = (
                    self.model.no_sync()  # type: ignore[attr-defined]
                    if (self.is_ddp and not is_window_end)
                    else torch.enable_grad()
                )

                if is_evigeo_v2:
                    # ==================== EviGeo-SSL v2 (ProtoGeo-SSL) Branch ====================
                    with torch.no_grad():
                        with torch.amp.autocast(
                            device_type=self.device.type,
                            dtype=self.amp_dtype,
                            enabled=self.amp_enabled,
                        ):
                            pred_u_w, feat_u_w = self.model_ema(img_u_w, return_feat=True)  # type: ignore[misc]

                        v2_sig = self.dpr_mod.extract_teacher_signals(
                            pred_u_w=pred_u_w,
                            feat_u_w=feat_u_w,
                            ignore_mask=ignore_mask,
                            epoch=epoch,
                            update_stats=True,
                        )
                        conf_w = v2_sig["conf_w"]
                        mask_w = v2_sig["mask_w"]
                        ent_w = v2_sig["entropy_w"]
                        sbnd_w = v2_sig["sem_bnd_w"]
                        pagree_w = v2_sig["proto_agree_w"]
                        cagree_w = v2_sig["consensus_agree_w"]
                        brescue_w = v2_sig["bnd_rescue_w"]
                        ptop2_w = v2_sig["proto_top2_w"]
                        ptprob_w = v2_sig["proto_target_prob_w"]
                        q_w_bf16 = v2_sig["q_w_bf16"]

                        img_u_s1 = _cutmix_image(img_u_s1, cutmix_box1)
                        img_u_s2 = _cutmix_image(img_u_s2, cutmix_box2)

                        mask_cm1 = _cutmix_2d(mask_w, cutmix_box1)
                        conf_cm1 = _cutmix_2d(conf_w, cutmix_box1)
                        sbnd_cm1 = _cutmix_2d(sbnd_w, cutmix_box1)
                        pagree_cm1 = _cutmix_2d(pagree_w, cutmix_box1)
                        cagree_cm1 = _cutmix_2d(cagree_w, cutmix_box1)
                        brescue_cm1 = _cutmix_2d(brescue_w, cutmix_box1)
                        ptop2_cm1 = _cutmix_2d(ptop2_w, cutmix_box1)
                        ptprob_cm1 = _cutmix_2d(ptprob_w, cutmix_box1)
                        ign_cm1 = _cutmix_2d(ignore_mask, cutmix_box1)
                        q_cm1_bf16 = _cutmix_image(q_w_bf16, cutmix_box1)

                        mask_cm2 = _cutmix_2d(mask_w, cutmix_box2)
                        conf_cm2 = _cutmix_2d(conf_w, cutmix_box2)
                        sbnd_cm2 = _cutmix_2d(sbnd_w, cutmix_box2)
                        pagree_cm2 = _cutmix_2d(pagree_w, cutmix_box2)
                        cagree_cm2 = _cutmix_2d(cagree_w, cutmix_box2)
                        brescue_cm2 = _cutmix_2d(brescue_w, cutmix_box2)
                        ptop2_cm2 = _cutmix_2d(ptop2_w, cutmix_box2)
                        ptprob_cm2 = _cutmix_2d(ptprob_w, cutmix_box2)
                        ign_cm2 = _cutmix_2d(ignore_mask, cutmix_box2)
                        q_cm2_bf16 = _cutmix_image(q_w_bf16, cutmix_box2)
                        del q_w_bf16

                        gt_paste_mask1 = torch.zeros_like(ign_cm1, dtype=torch.bool)
                        img_u_s2, mask_cm2, ign_cm2, gt_paste_mask2, sgmix_ratio = self.sgmix_mod.maybe_mix_stream2(
                            img_x=img_x,
                            mask_x=mask_x,
                            img_u_s2=img_u_s2,
                            mask_cm2=mask_cm2,
                            ign_cm2=ign_cm2,
                            mask_w=mask_w,
                            ignore_mask=ignore_mask,
                            ignore_index=ignore_idx,
                        )

                    with ddp_no_sync:
                        pred_bridge_hook = BoundedGradHook(
                            enabled=stab_on,
                            max_tensor_grad_norm=aux_max_tensor_gn,
                            max_pixel_grad_norm=aux_max_pixel_gn,
                            telemetry_sink=window_branch_gn,
                            telemetry_key="gn_in_feat_u",
                        )
                        with torch.amp.autocast(
                            device_type=self.device.type,
                            dtype=self.amp_dtype,
                            enabled=self.amp_enabled,
                        ):
                            pred_x, feat_x = self.model(img_x, return_feat=True)  # type: ignore[misc]
                            if need_feat_pred:
                                pred_u_cat, _feat_u_cat, pfeat_u_cat = self.model(  # type: ignore[misc]
                                    torch.cat((img_u_s1, img_u_s2), dim=0),
                                    comp_drop=True,
                                    return_feat=True,
                                    return_pred_feat=True,
                                    pred_bridge_hook=pred_bridge_hook,
                                )
                                if pred_u_cat.requires_grad:
                                    pred_u_cat.register_hook(
                                        BoundedGradHook(
                                            enabled=False,
                                            telemetry_sink=window_branch_gn,
                                            telemetry_key="gn_in_unsup_u",
                                        )
                                    )
                                pred_u_s1, pred_u_s2 = pred_u_cat.chunk(2, dim=0)
                                pfeat_u_s1, pfeat_u_s2 = pfeat_u_cat.chunk(2, dim=0)
                            else:
                                pred_u_cat = self.model(torch.cat((img_u_s1, img_u_s2), dim=0), comp_drop=True)
                                if pred_u_cat.requires_grad:
                                    pred_u_cat.register_hook(
                                        BoundedGradHook(
                                            enabled=False,
                                            telemetry_sink=window_branch_gn,
                                            telemetry_key="gn_in_unsup_u",
                                        )
                                    )
                                pred_u_s1, pred_u_s2 = pred_u_cat.chunk(2, dim=0)
                                pfeat_u_s1, pfeat_u_s2 = None, None

                        # Update unit-sphere prototypes from permitted labeled features first
                        self.dpr_mod.update_prototypes_from_labeled(feat_x, mask_x, ignore_index=ignore_idx)

                        pred_x_ohem = pred_x.float()
                        if pred_x_ohem.requires_grad:
                            pred_x_ohem.register_hook(
                                BoundedGradHook(
                                    enabled=False,
                                    telemetry_sink=window_branch_gn,
                                    telemetry_key="gn_in_ohem_x",
                                )
                            )
                        loss_ohem_x = self.criterion_l(pred_x_ohem, mask_x)

                        if sup_iou_weight > 0.0:
                            pred_x_iou = pred_x.float()
                            if pred_x_iou.requires_grad:
                                pred_x_iou.register_hook(
                                    BoundedGradHook(
                                        enabled=False,
                                        telemetry_sink=window_branch_gn,
                                        telemetry_key="gn_in_iou_x",
                                    )
                                )
                            loss_iou_x = self.soft_iou_criterion(pred_x_iou, mask_x)
                        else:
                            loss_iou_x = pred_x.float().sum() * 0.0

                        if sup_proto_weight > 0.0:
                            feat_x_proto = feat_x.view_as(feat_x)
                            if feat_x_proto.requires_grad:
                                feat_x_proto.register_hook(
                                    BoundedGradHook(
                                        enabled=stab_on,
                                        max_tensor_grad_norm=aux_max_tensor_gn,
                                        max_pixel_grad_norm=aux_max_pixel_gn,
                                        telemetry_sink=window_branch_gn,
                                        telemetry_key="gn_in_proto_x",
                                    )
                                )
                            loss_proto_x = self.dpr_mod.compute_supervised_proto_loss(
                                feat_x_proto, mask_x, ignore_index=ignore_idx
                            )
                        else:
                            loss_proto_x = feat_x.float().sum() * 0.0

                        loss_x = loss_ohem_x + sup_iou_weight * loss_iou_x + sup_proto_weight * loss_proto_x
                        loss_evi = pred_x.float().sum() * 0.0

                        w1, pix_loss1, dv1, s1_stats = self.dpr_mod.compute_stream_weights_and_pixel_loss(
                            epoch=epoch,
                            pred_u_s=pred_u_s1,
                            mask_cm=mask_cm1,
                            conf_cm=conf_cm1,
                            sem_bnd_cm=sbnd_cm1,
                            proto_agree_cm=pagree_cm1,
                            proto_top2_cm=ptop2_cm1,
                            proto_target_prob_cm=ptprob_cm1,
                            q_cm_bf16=q_cm1_bf16,
                            ign_cm=ign_cm1,
                            gt_paste_mask=gt_paste_mask1,
                            consensus_agree_cm=cagree_cm1,
                            bnd_rescue_cm=brescue_cm1,
                        )
                        w2, pix_loss2, dv2, s2_stats = self.dpr_mod.compute_stream_weights_and_pixel_loss(
                            epoch=epoch,
                            pred_u_s=pred_u_s2,
                            mask_cm=mask_cm2,
                            conf_cm=conf_cm2,
                            sem_bnd_cm=sbnd_cm2,
                            proto_agree_cm=pagree_cm2,
                            proto_top2_cm=ptop2_cm2,
                            proto_target_prob_cm=ptprob_cm2,
                            q_cm_bf16=q_cm2_bf16,
                            ign_cm=ign_cm2,
                            gt_paste_mask=gt_paste_mask2,
                            consensus_agree_cm=cagree_cm2,
                            bnd_rescue_cm=brescue_cm2,
                        )

                        loss_u_s1, _ = compute_double_verified_unsup_loss(
                            pix_loss1,
                            w1,
                            ign_cm1.ne(255),
                            dv1,
                            hard_blend=eff_hard_blend,
                            hard_thresh_ce=unsup_hard_thresh,
                            min_kept=unsup_min_kept,
                            ref_pixels=unsup_ref_px,
                            max_ce_cap=unsup_max_ce,
                            log_damp_global_ce=log_damp_global_ce,
                        )
                        loss_u_s2, _ = compute_double_verified_unsup_loss(
                            pix_loss2,
                            w2,
                            ign_cm2.ne(255),
                            dv2,
                            hard_blend=eff_hard_blend,
                            hard_thresh_ce=unsup_hard_thresh,
                            min_kept=unsup_min_kept,
                            ref_pixels=unsup_ref_px,
                            max_ce_cap=unsup_max_ce,
                            log_damp_global_ce=log_damp_global_ce,
                        )
                        loss_u_s = 0.5 * (loss_u_s1 + loss_u_s2)

                        if need_feat_pred and eff_fd_weight > 0.0:
                            loss_feat, feat_cos = self.feat_distill_mod.compute_loss(
                                pfeat_u_s1=pfeat_u_s1,
                                pfeat_u_s2=pfeat_u_s2,
                                feat_u_w=feat_u_w,
                                cutmix_box1=cutmix_box1,
                                cutmix_box2=cutmix_box2,
                                ign_cm1=ign_cm1,
                                ign_cm2=ign_cm2,
                                sem_bnd_w=sbnd_w,
                                entropy_w=ent_w,
                                gt_paste_mask2=gt_paste_mask2,
                            )
                        else:
                            loss_feat = (
                                pfeat_u_s1.float().sum() * 0.0
                                if pfeat_u_s1 is not None
                                else (pred_x.float().sum() * 0.0)
                            )
                            feat_cos = None

                        conflict_scale, last_gh_stats = self.grad_harmonizer.compute_scale_and_telemetry(
                            loss_sup=loss_x,
                            loss_unsup=loss_u_s,
                            terminal_params=raw_net.get_terminal_classifier_params(),
                        )

                        micro_loss = (
                            0.5 * (loss_x + unsup_weight * conflict_scale * loss_u_s)
                            + eff_fd_weight * loss_feat
                        )
                        if not torch.isfinite(micro_loss):
                            raise FloatingPointError(
                                f"Non-finite v2 loss encountered at epoch={epoch}, micro_idx={micro_idx}: "
                                f"total={micro_loss.item()}, x={loss_x.item()}, u={loss_u_s.item()}, feat={loss_feat.item()}"
                            )

                        scaled_micro_loss = micro_loss / float(eff_accum)
                        if self.grad_scaler is not None:
                            self.grad_scaler.scale(scaled_micro_loss).backward()
                        else:
                            scaled_micro_loss.backward()

                    accept_ratio = 0.5 * (s1_stats["mask_accept_ratio"] + s2_stats["mask_accept_ratio"])
                    last_v2_stats = {
                        "recovered_pixel_ratio": round(
                            0.5 * (s1_stats["recovered_pixel_ratio"] + s2_stats["recovered_pixel_ratio"]), 4
                        ),
                        "proto_agree_ratio": round(s1_stats["proto_agree_ratio"], 4),
                        "sgmix_paste_ratio": round(sgmix_ratio, 4),
                        "feat_cos_sim": round(feat_cos, 4) if feat_cos is not None else None,
                    }
                    accum_liou_val += float(loss_iou_x.item()) / float(eff_accum)
                    accum_lproto_val += float(loss_proto_x.item()) / float(eff_accum)
                    accum_lfeat_val += float(loss_feat.item()) / float(eff_accum)
                else:
                    # ==================== Baseline & EviGeo-SSL v1 Branch (Bitwise Preserved) ====================
                    with torch.no_grad():
                        with torch.amp.autocast(
                            device_type=self.device.type,
                            dtype=self.amp_dtype,
                            enabled=self.amp_enabled,
                        ):
                            if need_evi_head:
                                pred_u_w, alpha_u_w = self.model_ema(img_u_w, return_evi=True)
                            else:
                                pred_u_w = self.model_ema(img_u_w)
                                alpha_u_w = None

                        t_sig = self.eadr_mod.extract_teacher_signals(
                            pred_u_w=pred_u_w,
                            alpha_u_w=alpha_u_w,
                            ignore_mask=ignore_mask,
                            update_stats=is_evigeo,
                        )
                        conf_w = t_sig["conf_w"]
                        mask_w = t_sig["mask_w"]
                        ent_w = t_sig["entropy_w"]
                        vac_w = t_sig["vacuity_w"]

                        if is_evigeo and self.pgc_mod.enabled and self.pgc_mod.reliability_cutmix:
                            sbnd_w = self.pgc_mod.compute_semantic_boundary_map(mask_w)
                            cutmix_box1, cutmix_box2 = self.pgc_mod.maybe_refine_cutmix_boxes(
                                cutmix_box1, cutmix_box2, conf_w, vac_w, sbnd_w, ignore_mask
                            )

                        # Consistent spatial CutMix across images and ALL teacher maps
                        img_u_s1 = _cutmix_image(img_u_s1, cutmix_box1)
                        img_u_s2 = _cutmix_image(img_u_s2, cutmix_box2)

                        mask_cm1 = _cutmix_2d(mask_w, cutmix_box1)
                        conf_cm1 = _cutmix_2d(conf_w, cutmix_box1)
                        ent_cm1 = _cutmix_2d(ent_w, cutmix_box1)
                        vac_cm1 = _cutmix_2d(vac_w, cutmix_box1)
                        ign_cm1 = _cutmix_2d(ignore_mask, cutmix_box1)

                        mask_cm2 = _cutmix_2d(mask_w, cutmix_box2)
                        conf_cm2 = _cutmix_2d(conf_w, cutmix_box2)
                        ent_cm2 = _cutmix_2d(ent_w, cutmix_box2)
                        vac_cm2 = _cutmix_2d(vac_w, cutmix_box2)
                        ign_cm2 = _cutmix_2d(ignore_mask, cutmix_box2)

                        temp_factor_w = self.temporal_anchor.compute_temporal_factor(img_u_w, mask_w)
                        tf_cm1 = _cutmix_2d(temp_factor_w, cutmix_box1)
                        tf_cm2 = _cutmix_2d(temp_factor_w, cutmix_box2)

                    with ddp_no_sync:
                        with torch.amp.autocast(
                            device_type=self.device.type,
                            dtype=self.amp_dtype,
                            enabled=self.amp_enabled,
                        ):
                            if need_evi_head:
                                pred_x, alpha_x = self.model(img_x, return_evi=True)
                            else:
                                pred_x = self.model(img_x)
                                alpha_x = None

                            pred_u_cat = self.model(torch.cat((img_u_s1, img_u_s2), dim=0), comp_drop=True)
                            pred_u_s1, pred_u_s2 = pred_u_cat.chunk(2, dim=0)

                        # All losses & reliability math strictly in float32
                        loss_x = self.criterion_l(pred_x.float(), mask_x)

                        if need_evi_head and alpha_x is not None:
                            loss_evi = compute_dirichlet_evidential_loss(
                                alpha_x,
                                mask_x,
                                ignore_index=ignore_idx,
                                kl_weight=cur_kl_weight,
                            )
                        else:
                            loss_evi = pred_x.float().sum() * 0.0

                        valid1 = ign_cm1.ne(255)
                        valid2 = ign_cm2.ne(255)
                        n_val1 = int(valid1.sum().item())
                        n_val2 = int(valid2.sum().item())

                        if not is_evigeo:
                            # 100% exact upstream UniMatch V2 loss with zero-valid-pixel guard
                            w1 = (conf_cm1.ge(conf_thresh) & valid1).float()
                            w2 = (conf_cm2.ge(conf_thresh) & valid2).float()
                            raw_valid_w = ignore_mask.ne(255)
                            n_raw_val = int(raw_valid_w.sum().item())
                            accept_ratio = (
                                float((conf_w.ge(conf_thresh) & raw_valid_w).sum().item() / n_raw_val)
                                if n_raw_val > 0
                                else 0.0
                            )
                            last_eadr_stats = {"mask_accept_ratio": accept_ratio}
                        else:
                            w1, w2, last_eadr_stats = self.eadr_mod.compute_stream_weights(
                                epoch=epoch,
                                mask_cm1=mask_cm1,
                                conf_cm1=conf_cm1,
                                ent_cm1=ent_cm1,
                                vac_cm1=vac_cm1,
                                ign_cm1=ign_cm1,
                                mask_cm2=mask_cm2,
                                conf_cm2=conf_cm2,
                                ent_cm2=ent_cm2,
                                vac_cm2=vac_cm2,
                                ign_cm2=ign_cm2,
                                pred_u_s1=pred_u_s1,
                                pred_u_s2=pred_u_s2,
                                cutmix_box1=cutmix_box1,
                                cutmix_box2=cutmix_box2,
                            )
                            w1, w2 = self.pgc_mod.modulate_weights(
                                w1=w1,
                                w2=w2,
                                img_u_w=img_u_w,
                                mask_w=mask_w,
                                ignore_mask=ignore_mask,
                                mask_cm1=mask_cm1,
                                mask_cm2=mask_cm2,
                                ign_cm1=ign_cm1,
                                ign_cm2=ign_cm2,
                                cutmix_box1=cutmix_box1,
                                cutmix_box2=cutmix_box2,
                            )
                            if self.temporal_anchor.enabled:
                                w1 = w1 * tf_cm1
                                w2 = w2 * tf_cm2
                            accept_ratio = float(last_eadr_stats["mask_accept_ratio"])

                        ce_s1 = self.criterion_u_none(pred_u_s1.float(), mask_cm1)
                        ce_s2 = self.criterion_u_none(pred_u_s2.float(), mask_cm2)

                        loss_u_s1 = (ce_s1 * w1).sum() / float(max(1, n_val1)) if n_val1 > 0 else (pred_u_s1.float().sum() * 0.0)
                        loss_u_s2 = (ce_s2 * w2).sum() / float(max(1, n_val2)) if n_val2 > 0 else (pred_u_s2.float().sum() * 0.0)
                        loss_u_s = 0.5 * (loss_u_s1 + loss_u_s2)

                        conflict_scale, last_gh_stats = self.grad_harmonizer.compute_scale_and_telemetry(
                            loss_sup=loss_x,
                            loss_unsup=loss_u_s,
                            terminal_params=raw_net.get_terminal_classifier_params(),
                        )

                        micro_loss = 0.5 * (loss_x + unsup_weight * conflict_scale * loss_u_s) + evi_loss_weight * loss_evi
                        if not torch.isfinite(micro_loss):
                            raise FloatingPointError(
                                f"Non-finite loss encountered at epoch={epoch}, micro_idx={micro_idx}: "
                                f"total={micro_loss.item()}, x={loss_x.item()}, u={loss_u_s.item()}, evi={loss_evi.item()}"
                            )

                        scaled_micro_loss = micro_loss / float(eff_accum)
                        if self.grad_scaler is not None:
                            self.grad_scaler.scale(scaled_micro_loss).backward()
                        else:
                            scaled_micro_loss.backward()

                accum_loss_val += float(micro_loss.item()) / float(eff_accum)
                accum_lx_val += float(loss_x.item()) / float(eff_accum)
                accum_lu_val += float(loss_u_s.item()) / float(eff_accum)
                accum_le_val += float(loss_evi.item()) / float(eff_accum)
                accum_acc_val += accept_ratio / float(eff_accum)

                # 3. Optimizer, Stabilization, Poly LR, and EMA step at end of accumulation window
                if is_window_end:
                    if self.grad_scaler is not None:
                        self.grad_scaler.unscale_(self.optimizer)

                    should_step, grad_tel = self.stabilizer.inspect_and_stabilize_gradients(
                        raw_net,
                        legacy_grad_clip=float(grad_clip) if grad_clip is not None else None,
                    )
                    gn_pre_val = grad_tel.get("grad_norm_pre")
                    gn_post_val = grad_tel.get("grad_norm_post")
                    if gn_pre_val is not None and math.isfinite(gn_pre_val):
                        ep_pre_grad_norms.append(float(gn_pre_val))
                    if gn_post_val is not None and math.isfinite(gn_post_val):
                        ep_post_grad_norms.append(float(gn_post_val))

                    branch_gn_snapshot = {
                        k: (round(float(v), 5) if math.isfinite(float(v)) else None)
                        for k, v in window_branch_gn.items()
                    }
                    if grad_tel.get("is_spike"):
                        ep_spike_steps += 1
                        self.exp_logger.warning(
                            "[GRADIENT FORENSIC ALERT] Ep %03d Step %04d (gstep %d) | "
                            "PreNorm: %s -> PostNorm: %s (coef=%s, agc_tensors=%d, skipped=%s) | "
                            "Modules[bb=%s, dec=%s, clf=%s, aux=%s] | Branches=%s",
                            epoch,
                            opt_idx_in_epoch,
                            global_opt_step,
                            gn_pre_val,
                            gn_post_val,
                            grad_tel.get("clip_coef"),
                            grad_tel.get("agc_clipped_tensors", 0),
                            grad_tel.get("step_skipped", False),
                            grad_tel.get("grad_norm_backbone"),
                            grad_tel.get("grad_norm_decoder"),
                            grad_tel.get("grad_norm_classifier"),
                            grad_tel.get("grad_norm_aux"),
                            branch_gn_snapshot,
                        )

                    if should_step:
                        if self.grad_scaler is not None:
                            self.grad_scaler.step(self.optimizer)
                            self.grad_scaler.update()
                        else:
                            self.optimizer.step()
                    else:
                        ep_skipped_steps += 1
                        if self.grad_scaler is not None:
                            self.grad_scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

                    m_loss.update(accum_loss_val)
                    m_loss_x.update(accum_lx_val)
                    m_loss_u.update(accum_lu_val)
                    m_loss_evi.update(accum_le_val)
                    m_loss_iou.update(accum_liou_val)
                    m_loss_proto.update(accum_lproto_val)
                    m_loss_feat.update(accum_lfeat_val)
                    m_accept.update(accum_acc_val)

                    # Exact Poly LR schedule indexed by optimizer step
                    progress = min(1.0, float(global_opt_step) / float(total_schedule_opt_steps))
                    cur_lr = float(cfg["lr"]) * ((1.0 - progress) ** poly_power)
                    self.optimizer.param_groups[0]["lr"] = cur_lr
                    self.optimizer.param_groups[1]["lr"] = cur_lr * float(cfg["lr_multi"])

                    # Validation-free EMA Teacher update indexed by optimizer step (in FP32)
                    if should_step:
                        ema_ratio, ema_assim_scale = self.stabilizer.compute_effective_ema_decay(
                            global_opt_step=global_opt_step,
                            epoch=epoch,
                            target_epochs=horizon_epochs,
                            base_ema_cap=ema_cap,
                            pre_clip_grad_norm=gn_pre_val,
                        )
                        with torch.no_grad():
                            for p_s, p_e in zip(raw_net.parameters(), self.model_ema.parameters()):
                                p_e.copy_(p_e * ema_ratio + p_s.detach() * (1.0 - ema_ratio))
                            for b_s, b_e in zip(raw_net.buffers(), self.model_ema.buffers()):
                                b_e.copy_(b_e * ema_ratio + b_s.detach() * (1.0 - ema_ratio))
                            self.temporal_anchor.update(raw_net)
                    else:
                        ema_ratio = 1.0
                        ema_assim_scale = 0.0

                    step_dt = time.time() - step_t0
                    done_steps_this_run = max(1, (epoch - start_epoch) * effective_max_opt + opt_idx_in_epoch + 1)
                    rem_steps_this_run = max(0, (target_epochs - start_epoch) * effective_max_opt - done_steps_this_run)
                    avg_step_sec = (time.time() - run_wall_t0) / float(done_steps_this_run)
                    peak_vram = (
                        round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3)
                        if self.device.type == "cuda"
                        else 0.0
                    )

                    iter_rec = {
                        "epoch": epoch,
                        "total_epochs": target_epochs,
                        "opt_step_in_epoch": opt_idx_in_epoch,
                        "steps_per_epoch": effective_max_opt,
                        "global_opt_step": global_opt_step,
                        "lr_backbone": cur_lr,
                        "lr_decoder": cur_lr * float(cfg["lr_multi"]),
                        "loss_total": round(m_loss.avg, 5),
                        "loss_sup": round(m_loss_x.avg, 5),
                        "loss_unsup": round(m_loss_u.avg, 5),
                        "loss_evi": round(m_loss_evi.avg, 5),
                        "loss_iou": round(m_loss_iou.avg, 5) if is_evigeo_v2 else None,
                        "loss_proto": round(m_loss_proto.avg, 5) if is_evigeo_v2 else None,
                        "loss_feat": round(m_loss_feat.avg, 5) if is_evigeo_v2 else None,
                        "grad_norm": gn_pre_val,
                        "grad_norm_pre": gn_pre_val,
                        "grad_norm_post": gn_post_val,
                        "grad_norm_backbone": grad_tel.get("grad_norm_backbone"),
                        "grad_norm_decoder": grad_tel.get("grad_norm_decoder"),
                        "grad_norm_classifier": grad_tel.get("grad_norm_classifier"),
                        "grad_norm_aux": grad_tel.get("grad_norm_aux"),
                        "agc_clipped_tensors": grad_tel.get("agc_clipped_tensors", 0),
                        "clip_coef": grad_tel.get("clip_coef", 1.0),
                        "step_skipped": grad_tel.get("step_skipped", False),
                        "ema_ratio": round(ema_ratio, 6),
                        "ema_assim_scale": round(ema_assim_scale, 4),
                        "branch_grad_norms": branch_gn_snapshot if is_evigeo_v2 else None,
                        "mask_accept_ratio": round(m_accept.avg, 4),
                        "recovered_pixel_ratio": (
                            last_v2_stats.get("recovered_pixel_ratio")
                            if is_evigeo_v2
                            else last_eadr_stats.get("recovered_pixel_ratio")
                        ),
                        "proto_agree_ratio": last_v2_stats.get("proto_agree_ratio") if is_evigeo_v2 else None,
                        "sgmix_paste_ratio": last_v2_stats.get("sgmix_paste_ratio") if is_evigeo_v2 else None,
                        "feat_cos_sim": last_v2_stats.get("feat_cos_sim") if is_evigeo_v2 else None,
                        "mean_vacuity": last_eadr_stats.get("mean_vacuity"),
                        "mean_entropy": last_eadr_stats.get("mean_entropy"),
                        "mean_dual_jsd": last_eadr_stats.get("mean_dual_jsd"),
                        "head_grad_cos": last_gh_stats.get("head_grad_cos"),
                        "unsup_conflict_scale": last_gh_stats.get("unsup_conflict_scale", 1.0),
                        "peak_vram_gb": peak_vram,
                        "step_time_sec": round(step_dt, 3),
                        "eta_sec": int(rem_steps_this_run * avg_step_sec),
                    }
                    should_print = (opt_idx_in_epoch % log_every == 0) or (opt_idx_in_epoch == effective_max_opt - 1)
                    self.exp_logger.log_iteration(iter_rec, log_to_console=should_print)

                    global_opt_step += 1
                    accum_loss_val = accum_lx_val = accum_lu_val = accum_le_val = accum_acc_val = 0.0
                    accum_liou_val = accum_lproto_val = accum_lfeat_val = 0.0
                    window_branch_gn.clear()
                    step_t0 = time.time()

            ep_train_sec = time.time() - ep_t0
            ep_gn_pre_med = round(statistics.median(ep_pre_grad_norms), 4) if ep_pre_grad_norms else None
            ep_gn_pre_max = round(max(ep_pre_grad_norms), 4) if ep_pre_grad_norms else None
            ep_gn_post_med = round(statistics.median(ep_post_grad_norms), 4) if ep_post_grad_norms else None
            ep_gn_post_max = round(max(ep_post_grad_norms), 4) if ep_post_grad_norms else None
            self.exp_logger.info(
                "***** Grad Summary [Ep %03d] ***** >>>> PreClip[med=%s, max=%s] | "
                "PostClip[med=%s, max=%s] | Spikes=%d | Skipped=%d",
                epoch,
                ep_gn_pre_med,
                ep_gn_pre_max,
                ep_gn_post_med,
                ep_gn_post_max,
                ep_spike_steps,
                ep_skipped_steps,
            )

            # 4. Validation on all 500 Cityscapes val images (both Student & EMA Teacher)
            val_every = max(1, int(cfg.get("eval", {}).get("eval_every_epochs", 1)))
            run_eval_now = (not self.skip_val) and ((epoch + 1) % val_every == 0 or epoch == target_epochs - 1)

            if run_eval_now:
                val_t0 = time.time()
                res_student = evaluate_segmentation(
                    raw_net,
                    self.valloader,
                    cfg,
                    device=self.device,
                    use_amp=self.amp_enabled,
                    amp_dtype=self.amp_dtype,
                )
                res_ema = evaluate_segmentation(
                    self.model_ema,
                    self.valloader,
                    cfg,
                    device=self.device,
                    use_amp=self.amp_enabled,
                    amp_dtype=self.amp_dtype,
                )
                val_sec = time.time() - val_t0

                s_miou = float(res_student["mIoU"])
                e_miou = float(res_ema["mIoU"])

                cls_names = CLASSES[cfg["dataset"]]
                for c_idx, c_name in enumerate(cls_names):
                    self.exp_logger.info(
                        "***** Eval [Ep %03d] ***** >>>> Class [%02d %-14s] Student: %6.2f%% | EMA: %6.2f%%",
                        epoch,
                        c_idx,
                        c_name,
                        res_student["iou_class_list"][c_idx],
                        res_ema["iou_class_list"][c_idx],
                    )
                self.exp_logger.info(
                    "***** Summary [Ep %03d] ***** >>>> Student mIoU: %.3f%% | EMA mIoU: %.3f%% | "
                    "EMA Boundary: %s%% | EMA SmallObj: %s%% | ECE: %s%%\n",
                    epoch,
                    s_miou,
                    e_miou,
                    res_ema["boundary_mIoU"],
                    res_ema["small_obj_mIoU"],
                    res_ema["ece_percent"],
                )

                is_best_student = s_miou >= best_student_miou
                is_best_ema = e_miou >= best_ema_miou
                if is_best_student:
                    best_student_miou = s_miou
                    best_student_epoch = epoch
                if is_best_ema:
                    best_ema_miou = e_miou
                    best_ema_epoch = epoch
                    best_ema_boundary_iou = res_ema["boundary_mIoU"]
                    best_ema_small_obj_miou = res_ema["small_obj_mIoU"]
                    best_ema_tail_miou = res_ema["tail_mIoU"]
                    best_ema_ece = res_ema["ece_percent"]
            else:
                val_sec = 0.0
                s_miou = best_student_miou
                e_miou = best_ema_miou
                res_ema = {
                    "per_class_iou": {},
                    "boundary_mIoU": None,
                    "small_obj_mIoU": None,
                    "tail_mIoU": None,
                    "ece_percent": None,
                    "risk_coverage": [],
                }
                is_best_student = False
                is_best_ema = False

            cum_gpu_hours = ((prior_gpu_seconds + (time.time() - run_wall_t0)) * self.world_size) / 3600.0
            peak_vram = (
                round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3)
                if self.device.type == "cuda"
                else 0.0
            )

            epoch_summary = {
                "experiment_id": cfg["experiment_id"],
                "stage": cfg.get("stage", "unknown"),
                "dataset_fraction": "10% pilot" if "pilot" in str(cfg.get("stage", "")) else "100% official",
                "method_variant": cfg["research"]["method_variant"],
                "backbone": cfg["backbone"],
                "labeled_count": n_unique_labeled,
                "unlabeled_count": n_unique_unlabeled,
                "epoch": epoch,
                "global_opt_step": global_opt_step,
                "loss_total": round(m_loss.avg, 5),
                "loss_sup": round(m_loss_x.avg, 5),
                "loss_unsup": round(m_loss_u.avg, 5),
                "loss_evi": round(m_loss_evi.avg, 5),
                "loss_iou": round(m_loss_iou.avg, 5) if is_evigeo_v2 else 0.0,
                "loss_proto": round(m_loss_proto.avg, 5) if is_evigeo_v2 else 0.0,
                "loss_feat": round(m_loss_feat.avg, 5) if is_evigeo_v2 else 0.0,
                "grad_norm_pre_median": ep_gn_pre_med,
                "grad_norm_pre_max": ep_gn_pre_max,
                "grad_norm_post_median": ep_gn_post_med,
                "grad_norm_post_max": ep_gn_post_max,
                "spike_steps_count": ep_spike_steps,
                "skipped_steps_count": ep_skipped_steps,
                "mask_accept_ratio": round(m_accept.avg, 4),
                "student_miou": round(s_miou, 3),
                "ema_miou": round(e_miou, 3),
                "best_student_miou": round(best_student_miou, 3),
                "best_ema_miou": round(best_ema_miou, 3),
                "best_student_epoch": best_student_epoch,
                "best_ema_epoch": best_ema_epoch,
                "ema_class_iou": res_ema["per_class_iou"],
                "ema_boundary_iou": res_ema["boundary_mIoU"],
                "ema_small_obj_miou": res_ema["small_obj_mIoU"],
                "ema_tail_miou": res_ema["tail_mIoU"],
                "ema_ece": res_ema["ece_percent"],
                "best_ema_boundary_iou": best_ema_boundary_iou,
                "best_ema_small_obj_miou": best_ema_small_obj_miou,
                "best_ema_tail_miou": best_ema_tail_miou,
                "best_ema_ece": best_ema_ece,
                "epoch_time_sec": round(ep_train_sec, 2),
                "val_time_sec": round(val_sec, 2),
                "peak_vram_gb": peak_vram,
                "cumulative_gpu_hours": round(cum_gpu_hours, 4),
            }

            self.exp_logger.log_epoch(epoch_summary)
            final_summary = epoch_summary

            if self.rank == 0:
                self.ckpt_mgr.save_epoch(
                    epoch=epoch,
                    global_opt_step=global_opt_step,
                    model=self.model,
                    model_ema=self.model_ema,
                    optimizer=self.optimizer,
                    grad_scaler=self.grad_scaler,
                    student_miou=s_miou,
                    ema_miou=e_miou,
                    best_student_miou=best_student_miou,
                    best_ema_miou=best_ema_miou,
                    best_student_epoch=best_student_epoch,
                    best_ema_epoch=best_ema_epoch,
                    is_best_student=is_best_student,
                    is_best_ema=is_best_ema,
                    is_final=(epoch == target_epochs - 1),
                    is_milestone=(epoch in milestone_epochs),
                    research_state=self._capture_research_state(),
                    extra_metrics={
                        "cumulative_gpu_hours": round(cum_gpu_hours, 4),
                        "best_ema_boundary_iou": best_ema_boundary_iou,
                        "best_ema_small_obj_miou": best_ema_small_obj_miou,
                        "best_ema_tail_miou": best_ema_tail_miou,
                        "best_ema_ece": best_ema_ece,
                    },
                )

        self.exp_logger.close()
        return final_summary
