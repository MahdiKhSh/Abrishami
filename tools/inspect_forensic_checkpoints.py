#!/usr/bin/env python3
"""
Forensic Checkpoint & Gradient Spike Inspector (`tools/inspect_forensic_checkpoints.py`).
NOTE: Execute ONLY on the remote Ubuntu A100 server (NEVER on the local GTX 1650 laptop).

Capabilities:
  1. Audits all `.pth` checkpoints inside an experiment folder (e.g., `P06`), reporting exact
     epoch, global step, Student/EMA mIoU, `feat_predictor` residual weight norms, and AdamW
     second-moment (`exp_avg_sq`) distribution quantiles.
  2. Parses `metrics_iter.jsonl` & `metrics_epoch.jsonl` to reconstruct exact epoch-level
     median/max gradient norms and step-by-step telemetry around explosion events.
  3. Automatically resolves and verifies the cleanest pre-collapse continuation checkpoint
     (`epoch <= target_epoch`, e.g., Epoch 51 `best_student.pth` of P06) and optionally writes
     its path for isolated A/B continuation scripts (`C01` vs. `C02`).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys
from typing import Any, Dict, List, Optional

import torch


def _tensor_quantiles(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)
    return {
        "min": round(s[0], 8),
        "p10": round(s[min(n - 1, int(0.10 * n))], 8),
        "median": round(s[n // 2], 8),
        "p99": round(s[min(n - 1, int(0.99 * n))], 8),
        "max": round(s[-1], 8),
    }


def inspect_checkpoint_file(path: str) -> Dict[str, Any]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        return {"path": path, "valid_dict": False}

    info: Dict[str, Any] = {
        "path": os.path.abspath(path),
        "basename": os.path.basename(path),
        "epoch": raw.get("epoch"),
        "global_opt_step": raw.get("global_opt_step"),
        "student_miou": raw.get("student_miou"),
        "ema_miou": raw.get("ema_miou"),
        "best_student_miou": raw.get("best_student_miou", raw.get("previous_best")),
        "best_ema_miou": raw.get("best_ema_miou", raw.get("previous_best_ema")),
        "best_student_epoch": raw.get("best_student_epoch", raw.get("best_epoch")),
        "best_ema_epoch": raw.get("best_ema_epoch", raw.get("best_epoch_ema")),
        "has_full_training_state": all(k in raw for k in ("model", "model_ema", "optimizer", "rng_states")),
    }

    sd = raw.get("model", {})
    if isinstance(sd, dict):
        proj_in_w = sd.get("feat_predictor.proj_in.weight")
        proj_out_w = sd.get("feat_predictor.proj_out.weight")
        clf_w = sd.get("head.scratch.output_conv.2.weight")
        info["weight_norms"] = {
            "feat_predictor.proj_in": round(float(proj_in_w.float().norm().item()), 5) if proj_in_w is not None else None,
            "feat_predictor.proj_out": round(float(proj_out_w.float().norm().item()), 5) if proj_out_w is not None else None,
            "output_conv.2": round(float(clf_w.float().norm().item()), 5) if clf_w is not None else None,
        }

    opt = raw.get("optimizer", {})
    if isinstance(opt, dict) and "state" in opt:
        v_means: List[float] = []
        v_mins: List[float] = []
        for st in opt["state"].values():
            if isinstance(st, dict) and "exp_avg_sq" in st and torch.is_tensor(st["exp_avg_sq"]):
                vt = st["exp_avg_sq"].detach().float()
                if vt.numel() > 0:
                    v_means.append(float(vt.mean().item()))
                    v_mins.append(float(vt.min().item()))
        info["adamw_exp_avg_sq_tensor_means"] = _tensor_quantiles(v_means)
        info["adamw_exp_avg_sq_min_across_params"] = min(v_mins) if v_mins else None

    res_state = raw.get("research_state", {})
    if isinstance(res_state, dict) and "dpr" in res_state:
        dpr_sd = res_state["dpr"]
        p_init = dpr_sd.get("proto_initialized")
        if torch.is_tensor(p_init):
            info["dpr_initialized_classes"] = int(p_init.sum().item())

    return info


def analyze_iter_logs(
    iter_jsonl_path: str,
    spike_threshold: float = 25.0,
) -> Dict[str, Any]:
    by_epoch: Dict[int, List[float]] = {}
    spike_events: List[Dict[str, Any]] = []
    ep53_54_trace: List[Dict[str, Any]] = []

    if not os.path.isfile(iter_jsonl_path):
        return {"by_epoch": {}, "spike_events": [], "ep53_54_trace": []}

    with open(iter_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ep = int(rec.get("epoch", -1))
            step = int(rec.get("opt_step_in_epoch", -1))
            gn = rec.get("grad_norm_pre", rec.get("grad_norm"))
            if gn is not None and math.isfinite(float(gn)):
                gn_f = float(gn)
                by_epoch.setdefault(ep, []).append(gn_f)
                if gn_f >= spike_threshold:
                    spike_events.append({
                        "epoch": ep,
                        "step": step,
                        "global_opt_step": rec.get("global_opt_step"),
                        "grad_norm_pre": gn_f,
                        "grad_norm_post": rec.get("grad_norm_post"),
                        "loss_total": rec.get("loss_total"),
                        "loss_sup": rec.get("loss_sup"),
                        "loss_unsup": rec.get("loss_unsup"),
                        "loss_iou": rec.get("loss_iou"),
                        "loss_proto": rec.get("loss_proto"),
                        "loss_feat": rec.get("loss_feat"),
                        "proto_agree_ratio": rec.get("proto_agree_ratio"),
                        "recovered_pixel_ratio": rec.get("recovered_pixel_ratio"),
                        "sgmix_paste_ratio": rec.get("sgmix_paste_ratio"),
                        "feat_cos_sim": rec.get("feat_cos_sim"),
                        "head_grad_cos": rec.get("head_grad_cos"),
                        "branch_grad_norms": rec.get("branch_grad_norms"),
                    })
                if ep in (52, 53, 54):
                    ep53_54_trace.append({
                        "epoch": ep,
                        "step": step,
                        "grad_norm": gn_f,
                        "loss_sup": rec.get("loss_sup"),
                        "loss_unsup": rec.get("loss_unsup"),
                        "loss_iou": rec.get("loss_iou"),
                        "loss_proto": rec.get("loss_proto"),
                        "loss_feat": rec.get("loss_feat"),
                        "feat_cos_sim": rec.get("feat_cos_sim"),
                        "sgmix_paste_ratio": rec.get("sgmix_paste_ratio"),
                    })

    epoch_stats = {}
    for ep in sorted(by_epoch.keys()):
        vals = by_epoch[ep]
        epoch_stats[ep] = {
            "steps": len(vals),
            "median_grad_norm": round(statistics.median(vals), 4),
            "max_grad_norm": round(max(vals), 4),
        }
    return {
        "epoch_grad_stats": epoch_stats,
        "spike_events": spike_events,
        "ep52_54_trace": ep53_54_trace,
    }


def select_pre_collapse_seed(
    ckpt_infos: List[Dict[str, Any]],
    max_seed_epoch: int = 51,
) -> Optional[Dict[str, Any]]:
    """
    Select the best complete training-state checkpoint with `epoch <= max_seed_epoch`
    (preferring highest epoch `<= max_seed_epoch`, e.g., Epoch 51 `best_student.pth`).
    Falls back to `epoch == 52` ONLY if no `<= 51` checkpoint exists (Epoch 52 is still
    strictly before the Epoch 53 Step 16 gradient explosion!).
    """
    full_ckpts = [
        c for c in ckpt_infos
        if c.get("has_full_training_state") and isinstance(c.get("epoch"), int)
    ]
    strict_cands = [c for c in full_ckpts if int(c["epoch"]) <= max_seed_epoch]
    if strict_cands:
        strict_cands.sort(key=lambda c: (int(c["epoch"]), float(c.get("student_miou") or 0.0)), reverse=True)
        return strict_cands[0]

    pre_spike_cands = [c for c in full_ckpts if int(c["epoch"]) <= 52]
    if pre_spike_cands:
        pre_spike_cands.sort(key=lambda c: (int(c["epoch"]), float(c.get("ema_miou") or 0.0)), reverse=True)
        return pre_spike_cands[0]

    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Forensic checkpoint & gradient explosion inspector")
    parser.add_argument("--exp-dir", type=str, required=True, help="Experiment directory (e.g., P06 output path)")
    parser.add_argument("--max-seed-epoch", type=int, default=51, help="Preferred max pre-collapse seed epoch")
    parser.add_argument("--spike-thresh", type=float, default=25.0, help="Gradient norm threshold for spike table")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON file to save forensic report")
    parser.add_argument("--write-seed-path", type=str, default=None, help="Optional text file to write selected .pth path")
    args = parser.parse_args()

    exp_dir = os.path.abspath(args.exp_dir)
    if not os.path.isdir(exp_dir):
        print(f"[ERROR] Experiment directory not found: {exp_dir}", file=sys.stderr)
        sys.exit(1)

    pth_files = sorted(glob.glob(os.path.join(exp_dir, "*.pth")))
    ckpt_infos = [inspect_checkpoint_file(p) for p in pth_files]
    iter_report = analyze_iter_logs(os.path.join(exp_dir, "metrics_iter.jsonl"), spike_threshold=args.spike_thresh)
    selected = select_pre_collapse_seed(ckpt_infos, max_seed_epoch=args.max_seed_epoch)

    report = {
        "exp_dir": exp_dir,
        "checkpoints": ckpt_infos,
        "selected_continuation_seed": selected,
        "iter_forensics": iter_report,
    }

    print("=" * 88)
    print(f"FORENSIC AUDIT REPORT FOR: {exp_dir}")
    print("=" * 88)
    for c in ckpt_infos:
        print(
            f"  [CKPT] {c.get('basename'):18s} | epoch={c.get('epoch')} | gstep={c.get('global_opt_step')} "
            f"| stu={c.get('student_miou')} | ema={c.get('ema_miou')} "
            f"| full_state={c.get('has_full_training_state')} | weights={c.get('weight_norms')}"
        )

    print("-" * 88)
    print(f"  Total spike steps (grad_norm >= {args.spike_thresh}): {len(iter_report['spike_events'])}")
    for ev in iter_report["spike_events"][:20]:
        print(
            f"    Ep {ev['epoch']:02d} Step {ev['step']:02d}: grad={ev['grad_norm_pre']:.4f} "
            f"| x={ev['loss_sup']} u={ev['loss_unsup']} iou={ev['loss_iou']} "
            f"proto={ev['loss_proto']} feat={ev['loss_feat']} cos={ev['feat_cos_sim']}"
        )

    if selected is not None:
        print("-" * 88)
        print(
            f"  [SELECTED CONTINUATION SEED] {selected['path']} "
            f"(epoch={selected['epoch']}, student_miou={selected['student_miou']}, ema_miou={selected['ema_miou']})"
        )
        if args.write_seed_path:
            os.makedirs(os.path.dirname(os.path.abspath(args.write_seed_path)), exist_ok=True)
            with open(args.write_seed_path, "w", encoding="utf-8") as wf:
                wf.write(selected["path"] + "\n")
    else:
        print("-" * 88)
        print("  [WARNING] No pre-collapse checkpoint (epoch <= 52) found in directory!")

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as jf:
            json.dump(report, jf, indent=2)
        print(f"  Saved full JSON forensic report to: {args.output_json}")


if __name__ == "__main__":
    main()
