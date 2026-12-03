#!/usr/bin/env python3
"""
Computational efficiency profiler for A100-80GB:
Measures step time, images/sec, peak VRAM, parameter counts, and inference latency
for Baseline vs EviGeo-SSL without requiring real dataset files when `--synthetic` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from evigeo.config_schema import load_experiment_config
from evigeo.models.evigeo_dpt import build_segmentor_from_config
from util.utils import count_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile training & inference efficiency on A100")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=20)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--opts", nargs="*", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_efficiency.py requires a CUDA GPU on the remote server.")

    cfg = load_experiment_config(args.config, cli_overrides=args.opts)
    device = torch.device("cuda", 0)
    model = build_segmentor_from_config(cfg, load_pretrained_backbone=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))

    bs = int(cfg["batch_size"])
    cs = int(cfg["crop_size"])
    nclass = int(cfg["nclass"])
    use_bf16 = bool(cfg["amp"]["enabled"]) and str(cfg["amp"]["dtype"]).lower() in ("bf16", "bfloat16")
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    need_evi = bool(model.aux_evi_head is not None)
    need_fpred = bool(model.feat_predictor is not None)

    torch.cuda.reset_peak_memory_stats(device)
    model.train()

    x_l = torch.randn(bs, 3, cs, cs, device=device)
    y_l = torch.randint(0, nclass, (bs, cs, cs), device=device)
    x_s = torch.randn(2 * bs, 3, cs, cs, device=device)
    y_u = torch.randint(0, nclass, (2 * bs, cs, cs), device=device)

    for step in range(args.warmup_steps + args.measure_steps):
        if step == args.warmup_steps:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
            if need_evi:
                p_l, a_l = model(x_l, return_evi=True)
                evi_term = (a_l.float().mean()) * 0.01 if a_l is not None else 0.0
            else:
                p_l = model(x_l)
                evi_term = 0.0
            if need_fpred:
                p_u, _f_u, pf_u = model(x_s, comp_drop=True, return_feat=True, return_pred_feat=True)
                fpred_term = (pf_u.float().mean()) * 0.01 if pf_u is not None else 0.0
            else:
                p_u = model(x_s, comp_drop=True)
                fpred_term = 0.0
            loss = (
                torch.nn.functional.cross_entropy(p_l.float(), y_l)
                + torch.nn.functional.cross_entropy(p_u.float(), y_u)
                + evi_term
                + fpred_term
            )
        loss.backward()
        optimizer.step()

    torch.cuda.synchronize(device)
    train_elapsed = time.perf_counter() - t0
    sec_per_micro_step = train_elapsed / float(args.measure_steps)
    peak_train_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

    # Measure pure single-tile inference latency (identical DPT forward path)
    model.eval()
    x_inf = torch.randn(1, 3, cs, cs, device=device)
    with torch.no_grad():
        for _ in range(args.warmup_steps):
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
                _ = model(x_inf)
        torch.cuda.synchronize(device)
        t_inf0 = time.perf_counter()
        for _ in range(args.measure_steps):
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
                _ = model(x_inf)
        torch.cuda.synchronize(device)
        inf_ms = ((time.perf_counter() - t_inf0) / float(args.measure_steps)) * 1000.0

    report = {
        "experiment_id": cfg["experiment_id"],
        "method_variant": cfg["research"]["method_variant"],
        "backbone": cfg["backbone"],
        "precision": "bfloat16" if use_bf16 else "float32",
        "total_train_params_m": round(count_params(model), 3),
        "inference_params_m": round(count_params(model.backbone) + count_params(model.head), 3),
        "micro_batch_size": bs,
        "grad_accum_steps": int(cfg["grad_accum_steps"]),
        "sec_per_micro_step": round(sec_per_micro_step, 4),
        "est_sec_per_opt_step": round(sec_per_micro_step * int(cfg["grad_accum_steps"]), 4),
        "labeled_plus_unlabeled_imgs_per_sec": round((2 * bs) / sec_per_micro_step, 2),
        "peak_train_vram_gb": round(peak_train_vram_gb, 3),
        "single_tile_inference_ms": round(inf_ms, 2),
    }

    print(json.dumps(report, indent=2))
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
