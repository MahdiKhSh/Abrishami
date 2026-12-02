#!/usr/bin/env python3
"""
Quick SSH Reconnect Dashboard: summarizes live experiment status from `summary.json` files.
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect live or completed experiment status")
    parser.add_argument(
        "--output-root",
        type=str,
        default=os.environ.get("OUTPUT_ROOT", "/data/outputs/unimatch_v2"),
    )
    args = parser.parse_args()

    pattern = os.path.join(args.output_root, "*", "summary.json")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No summary.json files found matching: {pattern}")
        return

    print(
        f"{'Experiment ID':<42} {'Ep':>4} {'EMA':>7} {'BestEMA':>8} "
        f"{'BndIoU':>7} {'Accept':>7} {'VRAM':>7} {'GPUh':>6}"
    )
    print("-" * 96)
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                s = json.load(f)
            bnd = f"{s['ema_boundary_iou']:.2f}" if s.get("ema_boundary_iou") is not None else "  N/A"
            print(
                f"{str(s.get('experiment_id', 'unknown'))[:42]:<42} "
                f"{int(s.get('epoch', 0)):>4d} "
                f"{float(s.get('ema_miou', 0.0)):>6.2f}% "
                f"{float(s.get('best_ema_miou', 0.0)):>7.2f}% "
                f"{bnd:>7} "
                f"{float(s.get('mask_accept_ratio', 0.0)):>7.3f} "
                f"{float(s.get('peak_vram_gb', 0.0)):>5.1f}G "
                f"{float(s.get('cumulative_gpu_hours', 0.0)):>5.2f}h"
            )
        except Exception as exc:
            print(f"[ERROR reading {fp}: {exc}]")


if __name__ == "__main__":
    main()
