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
from evigeo.eval.evaluator import evaluate_segmentation
from evigeo.logger_monitor import StructuredExperimentLogger
from evigeo.losses.safe_ohem import SafeProbOhemCrossEntropy2d
from evigeo.methods.evidential_reliability import EADRReliabilityModule, compute_dirichlet_evidential_loss
from evigeo.methods.geometric_consistency import PatchGeometricConsistency
from evigeo.methods.grad_harmonizer import TerminalHeadGradHarmonizer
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
    ) -> None:
        self.cfg = cfg
        self.max_epochs_override = max_epochs_override
        self.max_opt_steps_per_epoch = max_opt_steps_per_epoch
        self.allow_config_override = allow_config_override
        self.skip_val = skip_val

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

        # Modular EviGeo-SSL components (pure pass-through when disabled!)
        res_cfg = cfg["research"]
        self.eadr_mod = EADRReliabilityModule(int(cfg["nclass"]), res_cfg["eadr"]).to(self.device)
        self.pgc_mod = PatchGeometricConsistency(int(cfg["nclass"]), res_cfg["pgc"]).to(self.device)
        self.grad_harmonizer = TerminalHeadGradHarmonizer(res_cfg["grad_harmonizer"]).to(self.device)
        self.temporal_anchor = SlowEMATemporalAnchor(self.model_ema, res_cfg["temporal_anchor"]).to(self.device)

    def _capture_research_state(self) -> Dict[str, Any]:
        return {
            "eadr": self.eadr_mod.state_dict(),
            "pgc": self.pgc_mod.state_dict(),
            "grad_harmonizer": self.grad_harmonizer.state_dict(),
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
        target_epochs = int(self.max_epochs_override) if self.max_epochs_override is not None else int(cfg.get("stop_at_epoch") or cfg["epochs"])
        total_schedule_opt_steps = max(1, opt_steps_per_epoch * schedule_epochs)

        raw_net: EviGeoDPT = unwrap_model(self.model)  # type: ignore[assignment]
        self.exp_logger.info("Configuration & Provenance:\n%s", pprint.pformat({
            "experiment_id": cfg["experiment_id"],
            "method_variant": cfg["research"]["method_variant"],
            "backbone": cfg["backbone"],
            "config_sha256": self.cfg_hash,
            "labeled_split_sha256": self.lab_hash,
            "unlabeled_split_sha256": self.unlab_hash,
            "init_backbone_sha256": self.init_bb_hash,
            "git_commit": self.env_meta.get("git_commit"),
            "device": str(self.device),
            "amp": {"enabled": self.amp_enabled, "dtype": str(self.amp_dtype)},
            "micro_batch_size": cfg["batch_size"],
            "grad_accum_steps": grad_accum,
            "effective_global_batch": int(cfg["batch_size"]) * grad_accum * self.world_size,
            "opt_steps_per_epoch": opt_steps_per_epoch,
            "schedule_epochs": schedule_epochs,
            "target_epochs": target_epochs,
            "total_schedule_opt_steps": total_schedule_opt_steps,
        }))
        self.exp_logger.info(
            "Model Params — Total: %.2fM | Encoder: %.2fM | Decoder: %.2fM | AuxEvi: %.3fM",
            count_params(raw_net),
            count_params(raw_net.backbone),
            count_params(raw_net.head),
            count_params(raw_net.aux_evi_head) if raw_net.aux_evi_head is not None else 0.0,
        )

        start_epoch = 0
        global_opt_step = 0
        best_student_miou, best_ema_miou = 0.0, 0.0
        best_student_epoch, best_ema_epoch = 0, 0
        prior_gpu_seconds = 0.0

        resumed = self.ckpt_mgr.try_resume(
            model=self.model,
            model_ema=self.model_ema,
            optimizer=self.optimizer,
            grad_scaler=self.grad_scaler,
            allow_config_override=self.allow_config_override,
            restore_rng=True,
        )
        if resumed is not None:
            start_epoch = int(resumed["epoch"]) + 1
            global_opt_step = int(resumed.get("global_opt_step", start_epoch * opt_steps_per_epoch))
            best_student_miou = float(resumed.get("best_student_miou", resumed.get("previous_best", 0.0)))
            best_ema_miou = float(resumed.get("best_ema_miou", resumed.get("previous_best_ema", 0.0)))
            best_student_epoch = int(resumed.get("best_student_epoch", resumed.get("best_epoch", 0)))
            best_ema_epoch = int(resumed.get("best_ema_epoch", resumed.get("best_epoch_ema", 0)))
            prior_gpu_seconds = float(resumed.get("extra_metrics", {}).get("cumulative_gpu_hours", 0.0)) * 3600.0
            self._restore_research_state(resumed.get("research_state", {}))
            self.exp_logger.info(
                "Resumed safely from %s at epoch %d (best EMA: %.2f%% @ep-%d)",
                resumed.get("_loaded_from"),
                start_epoch - 1,
                best_ema_miou,
                best_ema_epoch,
            )

        is_evigeo = cfg["research"]["method_variant"] == "evigeo"
        eadr_cfg = cfg["research"]["eadr"]
        need_evi_head = is_evigeo and bool(eadr_cfg["enabled"]) and bool(eadr_cfg["use_dirichlet_head"])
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
            m_accept = AverageMeter()

            kl_anneal_ep = max(1, int(eadr_cfg.get("evi_kl_anneal_epochs", 10)))
            cur_kl_weight = float(eadr_cfg.get("evi_kl_weight", 0.02)) * min(1.0, float(epoch + 1) / float(kl_anneal_ep))
            evi_loss_weight = float(eadr_cfg.get("evi_loss_weight", 0.05)) if need_evi_head else 0.0

            step_t0 = time.time()
            accum_loss_val = 0.0
            accum_lx_val = 0.0
            accum_lu_val = 0.0
            accum_le_val = 0.0
            accum_acc_val = 0.0
            last_eadr_stats: Dict[str, Any] = {}
            last_gh_stats: Dict[str, Any] = {}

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

                # 1. EMA Teacher prediction on weak unlabeled view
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

                # 2. Student forward pass (BF16 compute -> FP32 losses)
                ddp_no_sync = (
                    self.model.no_sync()  # type: ignore[attr-defined]
                    if (self.is_ddp and not is_window_end)
                    else torch.enable_grad()
                )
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
                            ignore_index=int(cfg.get("ignore_index", 255)),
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

                # 3. Optimizer, Poly LR, and EMA step at end of accumulation window
                if is_window_end:
                    grad_norm_val: Optional[float] = None
                    if self.grad_scaler is not None:
                        self.grad_scaler.unscale_(self.optimizer)

                    if grad_clip is not None:
                        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(grad_clip))
                        grad_norm_val = float(gn.item())
                    else:
                        # Compute lightweight L2 grad norm for telemetry without modifying gradients
                        sq_sum = 0.0
                        for p in raw_net.parameters():
                            if p.grad is not None:
                                g_n = float(p.grad.detach().data.norm(2).item())
                                sq_sum += g_n * g_n
                        grad_norm_val = math.sqrt(sq_sum)

                    if self.grad_scaler is not None:
                        self.grad_scaler.step(self.optimizer)
                        self.grad_scaler.update()
                    else:
                        self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

                    m_loss.update(accum_loss_val)
                    m_loss_x.update(accum_lx_val)
                    m_loss_u.update(accum_lu_val)
                    m_loss_evi.update(accum_le_val)
                    m_accept.update(accum_acc_val)

                    # Exact Poly LR schedule indexed by optimizer step
                    progress = min(1.0, float(global_opt_step) / float(total_schedule_opt_steps))
                    cur_lr = float(cfg["lr"]) * ((1.0 - progress) ** poly_power)
                    self.optimizer.param_groups[0]["lr"] = cur_lr
                    self.optimizer.param_groups[1]["lr"] = cur_lr * float(cfg["lr_multi"])

                    # Exact EMA Teacher update indexed by optimizer step (in FP32)
                    ema_ratio = min(1.0 - 1.0 / float(global_opt_step + 1), ema_cap)
                    with torch.no_grad():
                        for p_s, p_e in zip(raw_net.parameters(), self.model_ema.parameters()):
                            p_e.copy_(p_e * ema_ratio + p_s.detach() * (1.0 - ema_ratio))
                        for b_s, b_e in zip(raw_net.buffers(), self.model_ema.buffers()):
                            b_e.copy_(b_e * ema_ratio + b_s.detach() * (1.0 - ema_ratio))
                        self.temporal_anchor.update(raw_net)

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
                        "grad_norm": round(grad_norm_val, 4) if grad_norm_val is not None else None,
                        "mask_accept_ratio": round(m_accept.avg, 4),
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
                    step_t0 = time.time()

            ep_train_sec = time.time() - ep_t0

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
                    "***** Summary [Ep %03d] ***** >>>> Student mIoU: %.2f%% | EMA mIoU: %.2f%% | "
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
                    research_state=self._capture_research_state(),
                    extra_metrics={"cumulative_gpu_hours": round(cum_gpu_hours, 4)},
                )

        self.exp_logger.close()
        return final_summary
