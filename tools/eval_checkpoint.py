#!/usr/bin/env python3
"""
Preliminary & Post-Training Checkpoint Evaluator (Experiment P00 & Diagnostics).

Evaluates official HuggingFace UniMatch V2 checkpoints or EviGeo checkpoints on all 500
Cityscapes validation images, distinguishing Student vs EMA branches and documenting
comparison against both paper-reported EMA peak (83.60% @ep-120) and `best.pth` (83.52% @ep-152).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from torch.utils.data import DataLoader

from evigeo.checkpoint_manager import load_checkpoint_for_eval
from evigeo.config_schema import compute_file_sha256, load_experiment_config
from evigeo.data.safe_semi_dataset import SafeSemiDataset
from evigeo.eval.diagnostics import run_validation_pseudo_label_diagnostics
from evigeo.eval.evaluator import evaluate_segmentation
from evigeo.models.evigeo_dpt import build_segmentor_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate UniMatch V2 / EviGeo-SSL Checkpoint")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--branch", type=str, default="both", choices=["ema", "student", "both", "auto"])
    parser.add_argument("--run-diagnostics", action="store_true", help="Also run pseudo-label calibration diagnostics on val")
    parser.add_argument("--fp32", action="store_true", help="Disable BF16 autocast and evaluate in pure FP32")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--opts", nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_experiment_config(args.config, cli_overrides=args.opts)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

    valset = SafeSemiDataset(
        name=cfg["dataset"],
        root=cfg["data_root"],
        mode="val",
        val_id_path=cfg.get("val_id_path", f"splits/{cfg['dataset']}/val.txt"),
    )
    valloader = DataLoader(
        valset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    has_both = isinstance(raw_ckpt, dict) and ("model" in raw_ckpt and "model_ema" in raw_ckpt)
    del raw_ckpt

    branches_to_eval = ["ema", "student"] if (args.branch == "both" and has_both) else [args.branch if args.branch != "both" else "auto"]

    use_amp = (not args.fp32) and bool(cfg["amp"]["enabled"]) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg["amp"]["dtype"]).lower() in ("bf16", "bfloat16") else torch.float32

    output_dir = os.path.abspath(cfg["logging"]["save_path"])
    os.makedirs(output_dir, exist_ok=True)

    full_report = {
        "experiment_id": cfg["experiment_id"],
        "checkpoint_path": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": compute_file_sha256(args.checkpoint),
        "backbone": cfg["backbone"],
        "precision": "fp32" if not use_amp else str(amp_dtype),
        "val_images": len(valset),
        "reference_notes": {
            "dinov2_base_1_16_paper_best_ema": 83.60,
            "dinov2_base_1_16_upstream_best_pth_epoch152": 83.52,
            "dinov2_small_1_16_paper_best_ema": 80.55,
            "dinov2_small_1_16_upstream_best_pth_epoch91": 80.52,
        },
        "evaluations": {},
    }

    loaded_models = {}
    for br in branches_to_eval:
        model = build_segmentor_from_config(cfg, load_pretrained_backbone=False)
        meta, selected_key = load_checkpoint_for_eval(model, args.checkpoint, target_branch=br)
        model = model.to(device)
        res = evaluate_segmentation(
            model=model,
            loader=valloader,
            cfg=cfg,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            max_batches=args.max_batches,
        )
        full_report["checkpoint_metadata"] = meta
        full_report["evaluations"][selected_key] = res
        loaded_models[selected_key] = model
        print(
            f"[{selected_key}] mIoU: {res['mIoU']:.2f}% | Boundary mIoU: {res['boundary_mIoU']}% | "
            f"Small-Obj mIoU: {res['small_obj_mIoU']}% | Tail mIoU: {res['tail_mIoU']}% | ECE: {res['ece_percent']}%"
        )

    if args.run_diagnostics and loaded_models:
        teacher_key = "model_ema" if "model_ema" in loaded_models else next(iter(loaded_models.keys()))
        student_mod = loaded_models.get("model") if "model" in loaded_models and teacher_key != "model" else None
        diag = run_validation_pseudo_label_diagnostics(
            teacher_model=loaded_models[teacher_key],
            student_model=student_mod,
            val_loader=valloader,
            cfg=cfg,
            device=device,
            conf_thresh=float(cfg["conf_thresh"]),
            max_images=args.max_batches,
        )
        full_report["pseudo_label_diagnostics_on_val"] = diag

    out_json = os.path.join(output_dir, "eval_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"Saved detailed evaluation report to: {out_json}")


if __name__ == "__main__":
    main()
