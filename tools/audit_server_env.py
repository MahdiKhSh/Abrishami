#!/usr/bin/env python3
"""
Non-destructive remote Linux A100 server pre-flight environment inspector.
NOTE: Execute ONLY on the target Ubuntu A100 server (NEVER on the local GTX 1650 laptop).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

# Ensure repository root is importable
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _run_cmd(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=8, check=False)
        return out.stdout.strip() if out.returncode == 0 else f"ERROR: {out.stderr.strip()}"
    except Exception as exc:
        return f"UNAVAILABLE: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-destructive A100 Server Pre-Flight Audit")
    parser.add_argument("--check-paths", nargs="*", default=["/data", "."], help="Disk paths to inspect free space")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    import torch
    from evigeo.reproducibility import collect_environment_metadata

    meta = collect_environment_metadata(REPO_ROOT)

    # Check active GPU compute processes without touching them
    gpu_procs = _run_cmd(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"]
    )
    gpu_mem = _run_cmd(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader"]
    )

    disk_report = {}
    for p in args.check_paths:
        target = p if os.path.exists(p) else os.path.dirname(os.path.abspath(p))
        if os.path.exists(target):
            usage = shutil.disk_usage(target)
            disk_report[p] = {
                "total_gb": round(usage.total / (1024**3), 2),
                "used_gb": round(usage.used / (1024**3), 2),
                "free_gb": round(usage.free / (1024**3), 2),
            }
        else:
            disk_report[p] = "path_does_not_exist_yet"

    bf16_supported = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    sdpa_flash = bool(hasattr(torch.nn.functional, "scaled_dot_product_attention"))

    report = {
        "environment": meta,
        "cuda_available": torch.cuda.is_available(),
        "bf16_supported": bf16_supported,
        "pytorch_sdpa_available": sdpa_flash,
        "nvidia_smi_gpus": gpu_mem.splitlines() if gpu_mem else [],
        "active_gpu_processes": gpu_procs.splitlines() if gpu_procs else [],
        "disk_space": disk_report,
    }

    print(json.dumps(report, indent=2))
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
