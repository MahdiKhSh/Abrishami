"""
Standardized scientific result table & publication-quality figure exporter.
Reads ONLY actual measured `summary.json` and `metrics_epoch.jsonl` files produced on the server.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List


def load_experiment_summaries(exp_dirs: List[str]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for d in exp_dirs:
        summary_path = os.path.join(d, "summary.json")
        if not os.path.isfile(summary_path):
            continue
        with open(summary_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["_exp_dir"] = os.path.abspath(d)
        records.append(data)
    return records


def format_markdown_comparison_table(records: List[Dict[str, Any]]) -> str:
    header = (
        "| Experiment | Dataset fraction | Method | Backbone | Labeled | Unlabeled | Epochs | "
        "Best EMA mIoU | Best Student mIoU | Final EMA mIoU | EMA Drop | Max Grad (Pre->Post) | "
        "Boundary IoU | Small Obj mIoU | ECE | GPU hours | Peak VRAM |\n"
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"
    )
    rows = [header]
    for r in records:
        bnd = r.get("best_ema_boundary_iou", r.get("ema_boundary_iou"))
        s_obj = r.get("best_ema_small_obj_miou", r.get("ema_small_obj_miou"))
        ece = r.get("best_ema_ece", r.get("ema_ece"))
        bnd_str = f"{float(bnd):.3f}%" if bnd is not None else "N/A"
        sobj_str = f"{float(s_obj):.3f}%" if s_obj is not None else "N/A"
        ece_str = f"{float(ece):.4f}%" if ece is not None else "N/A"
        best_ema_v = float(r.get("best_ema_miou", 0.0))
        fin_ema_v = float(r.get("ema_miou", 0.0))
        drop_pp = best_ema_v - fin_ema_v

        # Scan metrics_epoch.jsonl for peak pre/post grad norms across all epochs when available
        exp_dir = r.get("_exp_dir", "")
        max_pre, max_post = None, None
        ep_jsonl = os.path.join(exp_dir, "metrics_epoch.jsonl") if exp_dir else ""
        if ep_jsonl and os.path.isfile(ep_jsonl):
            with open(ep_jsonl, "r", encoding="utf-8") as ef:
                for ln in ef:
                    if not ln.strip():
                        continue
                    er = json.loads(ln)
                    gp = er.get("grad_norm_pre_max")
                    gq = er.get("grad_norm_post_max")
                    if gp is not None:
                        max_pre = max(float(gp), max_pre if max_pre is not None else 0.0)
                    if gq is not None:
                        max_post = max(float(gq), max_post if max_post is not None else 0.0)
        if max_pre is not None and max_post is not None:
            grad_str = f"{max_pre:.2f} -> {max_post:.2f}"
        elif max_pre is not None:
            grad_str = f"{max_pre:.2f}"
        else:
            grad_str = "N/A"

        stab_flag = ""
        if exp_dir:
            # Distinguish v2 vs v2.1 clearly in table
            exp_id_low = str(r.get("experiment_id", "")).lower()
            if "v2_1" in exp_id_low or "stabilized" in exp_id_low:
                stab_flag = "+stab"

        rows.append(
            "| {exp} | {frac} | {method}{stab} | {bb} | {n_l} | {n_u} | {ep} | "
            "{best_ema:.3f}% | {best_stu:.3f}% | {fin_ema:.3f}% | {drop:+.3f} pp | {grad} | "
            "{bnd} | {sobj} | {ece} | {gpuh:.2f} | {vram:.2f} GB |".format(
                exp=r.get("experiment_id", "unknown"),
                frac=r.get("dataset_fraction", "unknown"),
                method=r.get("method_variant", "unknown"),
                stab=stab_flag,
                bb=r.get("backbone", "unknown"),
                n_l=r.get("labeled_count", 0),
                n_u=r.get("unlabeled_count", 0),
                ep=int(r.get("epoch", 0)) + 1,
                best_ema=best_ema_v,
                best_stu=float(r.get("best_student_miou", 0.0)),
                fin_ema=fin_ema_v,
                drop=-drop_pp,
                grad=grad_str,
                bnd=bnd_str,
                sobj=sobj_str,
                ece=ece_str,
                gpuh=float(r.get("cumulative_gpu_hours", 0.0)),
                vram=float(r.get("peak_vram_gb", 0.0)),
            )
        )
    return "\n".join(rows)


def export_publication_plots(exp_dirs: List[str], output_dir: str) -> List[str]:
    """Generate learning curves, per-class IoU bar charts, and CSV tables via matplotlib."""
    os.makedirs(output_dir, exist_ok=True)
    generated_files: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return generated_files

    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    has_curves = False
    for d in exp_dirs:
        epoch_jsonl = os.path.join(d, "metrics_epoch.jsonl")
        if not os.path.isfile(epoch_jsonl):
            continue
        epochs, mious = [], []
        exp_label = os.path.basename(os.path.normpath(d))
        with open(epoch_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                exp_label = rec.get("experiment_id", exp_label)
                epochs.append(int(rec["epoch"]) + 1)
                mious.append(float(rec["ema_miou"]))
        if epochs:
            ax.plot(epochs, mious, linewidth=2.0, label=exp_label)
            has_curves = True

    if has_curves:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation EMA mIoU (%)")
        ax.set_title("Cityscapes Validation EMA mIoU Learning Curves")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        curve_path = os.path.join(output_dir, "learning_curves_ema_miou.png")
        fig.savefig(curve_path)
        generated_files.append(curve_path)
    plt.close(fig)

    summaries = load_experiment_summaries(exp_dirs)
    if len(summaries) >= 1 and summaries[0].get("ema_class_iou"):
        cls_names = list(summaries[0]["ema_class_iou"].keys())
        x = range(len(cls_names))
        width = 0.8 / max(1, len(summaries))
        fig, ax = plt.subplots(figsize=(13, 5.5), dpi=200)
        for idx, s in enumerate(summaries):
            c_map = s.get("ema_class_iou", {})
            vals = [float(c_map.get(c, 0.0)) for c in cls_names]
            offsets = [pos + (idx - (len(summaries) - 1) / 2.0) * width for pos in x]
            ax.bar(offsets, vals, width=width, label=s.get("experiment_id", f"exp_{idx}"))
        ax.set_xticks(list(x))
        ax.set_xticklabels(cls_names, rotation=45, ha="right")
        ax.set_ylabel("Class IoU (%)")
        ax.set_title("Per-Class EMA IoU Comparison on Cityscapes Val (500 Images)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        cls_plot_path = os.path.join(output_dir, "per_class_iou_comparison.png")
        fig.savefig(cls_plot_path)
        generated_files.append(cls_plot_path)
        plt.close(fig)

    if summaries:
        csv_out = os.path.join(output_dir, "comparison_summary.csv")
        fields = [
            "experiment_id",
            "dataset_fraction",
            "method_variant",
            "backbone",
            "labeled_count",
            "unlabeled_count",
            "epoch",
            "best_ema_miou",
            "ema_miou",
            "best_student_miou",
            "ema_boundary_iou",
            "ema_small_obj_miou",
            "ema_ece",
            "cumulative_gpu_hours",
            "peak_vram_gb",
        ]
        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for s in summaries:
                w.writerow({k: s.get(k, "") for k in fields})
        generated_files.append(csv_out)

    return generated_files
