#!/usr/bin/env bash
# ==============================================================================
# 05_run_pilot10_matched.sh — Stage 1 Matched 10% Pilot Experiments (P01 vs P02)
#                             (Run inside tmux so SSH disconnects never kill jobs!)
# TARGET: Remote Linux A100-80GB Server ONLY
# ==============================================================================
set -euo pipefail

export GPU_ID="${GPU_ID:-0}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export DATA_BASE="${DATA_BASE:-/data}"
export PROJECT_DIR="${PROJECT_DIR:-${DATA_BASE}/projects/UniMatch-V2-Research}"
export VENV_DIR="${VENV_DIR:-${DATA_BASE}/venvs/unimatch_v2}"
export CITYSCAPES_ROOT="${CITYSCAPES_ROOT:-${DATA_BASE}/datasets/cityscapes}"
export PRETRAINED_DIR="${PRETRAINED_DIR:-${DATA_BASE}/models/unimatch_v2/pretrained}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_BASE}/outputs/unimatch_v2}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

echo "=== [Stage 1 — P01] Training Matched 10% Pilot Baseline (DINOv2-Base, 19L + 279U) ==="
python tools/train_research.py \
    --config configs/experiments/p01_pilot10_baseline_base_1_16.yaml

echo "=== [Stage 1 — P02] Training Matched 10% Pilot EviGeo-SSL (DINOv2-Base, 19L + 279U) ==="
python tools/train_research.py \
    --config configs/experiments/p02_pilot10_evigeo_base_1_16.yaml

echo "=== Exporting Matched Pilot Comparison Table & Learning Curves ==="
python tools/export_results.py \
    --exp-dirs \
        "${OUTPUT_ROOT}/P01_pilot10_baseline_dinov2_base_1_16" \
        "${OUTPUT_ROOT}/P02_pilot10_evigeo_dinov2_base_1_16" \
    --output-dir "${OUTPUT_ROOT}/pilot10_comparison_report"

echo "[STOP FOR GO/NO-GO GATE] Inspect ${OUTPUT_ROOT}/pilot10_comparison_report/comparison_table.md before launching Stage 2!"
