#!/usr/bin/env bash
# ==============================================================================
# 00_preflight_check.sh — Non-destructive Ubuntu A100 Server Inspection
# TARGET: Remote Linux A100-80GB Server ONLY (NEVER run on GTX 1650 laptop!)
# ==============================================================================
set -euo pipefail

echo "=== [1/6] OS & Kernel ==="
uname -a
lsb_release -a 2>/dev/null || cat /etc/os-release

echo ""
echo "=== [2/6] CPU & System Memory ==="
lscpu | grep -E "Model name|Socket|Thread|NUMA|CPU\(s\):" || true
free -h

echo ""
echo "=== [3/6] Disk Space Inspection (/data and $HOME) ==="
df -h / /home /data 2>/dev/null || df -h

echo ""
echo "=== [4/6] NVIDIA Driver & GPU Availability ==="
nvidia-smi
echo "--- Active Compute Processes (DO NOT TERMINATE UNRELATED JOBS) ---"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv || true

echo ""
echo "=== [5/6] Existing /data Directory Layout (Read-Only Listing) ==="
ls -ld /data /data/* 2>/dev/null || echo "/data does not exist or has custom mount path."

echo ""
echo "=== [6/6] Available System Python & CUDA Toolkits ==="
which python3 && python3 --version
nvcc --version 2>/dev/null || echo "nvcc not in default PATH (PyTorch wheel bundles CUDA runtime)."
