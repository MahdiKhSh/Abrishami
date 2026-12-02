#!/usr/bin/env bash
# ==============================================================================
# 06_run_full_stage2.sh — Stage 2 Full 100% Cityscapes 1/16 Training (F01 & F02)
# IMPORTANT: Execute ONLY AFTER Stage 1 Pilot Go/No-Go Approval!
#            Starts strictly from DINOv2 pretrained initialization (NEVER pilot ckpt!)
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
export SEED="${SEED:-2026}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

echo "=== [Stage 2 — F01] Full Official Cityscapes 1/16 Baseline (186L + 2789U, 180 Epochs, Seed=${SEED}) ==="
python tools/train_research.py \
    --config configs/experiments/f01_full_baseline_base_1_16.yaml \
    --opts \
        "seed=${SEED}" \
        "experiment_id=F01_full_baseline_dinov2_base_1_16_s${SEED}" \
        "logging.save_path=${OUTPUT_ROOT}/F01_full_baseline_dinov2_base_1_16_s${SEED}"

echo "=== [Stage 2 — F02] Full Official Cityscapes 1/16 EviGeo-SSL (186L + 2789U, 180 Epochs, Seed=${SEED}) ==="
python tools/train_research.py \
    --config configs/experiments/f02_full_evigeo_base_1_16.yaml \
    --opts \
        "seed=${SEED}" \
        "experiment_id=F02_full_evigeo_dinov2_base_1_16_s${SEED}" \
        "logging.save_path=${OUTPUT_ROOT}/F02_full_evigeo_dinov2_base_1_16_s${SEED}"

python tools/export_results.py \
    --exp-dirs \
        "${OUTPUT_ROOT}/F01_full_baseline_dinov2_base_1_16_s${SEED}" \
        "${OUTPUT_ROOT}/F02_full_evigeo_dinov2_base_1_16_s${SEED}" \
    --output-dir "${OUTPUT_ROOT}/full_1_16_comparison_s${SEED}"
