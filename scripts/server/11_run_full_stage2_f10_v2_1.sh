#!/usr/bin/env bash
# ==============================================================================
# 11_run_full_stage2_f10_v2_1.sh — Stage 2 Official Full 100% Cityscapes 1/16
#   Training for Stabilized EviGeo-SSL v2.1 (F10: 186L + 2789U, 180 Epochs)
# IMPORTANT: Execute ONLY AFTER P10 Go/No-Go Gate Approval!
#            Starts strictly from DINOv2 pretrained initialization (NEVER pilot ckpt!)
# TARGET: Remote Linux A100-80GB Server ONLY (Run inside tmux!)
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

echo "=== Pre-Flight Hardware & Resource Check ==="
nvidia-smi
free -h
df -h "${DATA_BASE}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

if [ ! -f "${OUTPUT_ROOT}/F01_full_baseline_dinov2_base_1_16_s${SEED}/summary.json" ]; then
    echo "=== [Stage 2 — F01] Full Official Cityscapes 1/16 Baseline (186L + 2789U, 180 Epochs, Seed=${SEED}) ==="
    python tools/train_research.py \
        --config configs/experiments/f01_full_baseline_base_1_16.yaml \
        --opts \
            "seed=${SEED}" \
            "experiment_id=F01_full_baseline_dinov2_base_1_16_s${SEED}" \
            "logging.save_path=${OUTPUT_ROOT}/F01_full_baseline_dinov2_base_1_16_s${SEED}"
else
    echo "[INFO] Reusing completed F01 Baseline at ${OUTPUT_ROOT}/F01_full_baseline_dinov2_base_1_16_s${SEED}"
fi

echo "=== [Stage 2 — F10] Full Official Cityscapes 1/16 Stabilized EviGeo-SSL v2.1 (186L + 2789U, 180 Epochs, Seed=${SEED}) ==="
python tools/train_research.py \
    --config configs/experiments/f10_full_evigeo_v2_1_stabilized_base_1_16.yaml \
    --opts \
        "seed=${SEED}" \
        "experiment_id=F10_full_evigeo_v2_1_stabilized_dinov2_base_1_16_s${SEED}" \
        "logging.save_path=${OUTPUT_ROOT}/F10_full_evigeo_v2_1_stabilized_dinov2_base_1_16_s${SEED}"

python tools/export_results.py \
    --exp-dirs \
        "${OUTPUT_ROOT}/F01_full_baseline_dinov2_base_1_16_s${SEED}" \
        "${OUTPUT_ROOT}/F10_full_evigeo_v2_1_stabilized_dinov2_base_1_16_s${SEED}" \
    --output-dir "${OUTPUT_ROOT}/full_1_16_v2_1_comparison_s${SEED}"

cat "${OUTPUT_ROOT}/full_1_16_v2_1_comparison_s${SEED}/comparison_table.md"
