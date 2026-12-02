#!/usr/bin/env bash
# ==============================================================================
# 04_run_p00_official_eval.sh — Experiment P00: Official Checkpoint Evaluation
#                                & Pre-Training Weakness Diagnostics on 500 Val
# TARGET: Remote Linux A100-80GB Server ONLY
# ==============================================================================
set -euo pipefail

export GPU_ID="${GPU_ID:-0}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export DATA_BASE="${DATA_BASE:-/data}"
export PROJECT_DIR="${PROJECT_DIR:-${DATA_BASE}/projects/UniMatch-V2-Research}"
export VENV_DIR="${VENV_DIR:-${DATA_BASE}/venvs/unimatch_v2}"
export CITYSCAPES_ROOT="${CITYSCAPES_ROOT:-${DATA_BASE}/datasets/cityscapes}"
export HF_CKPT_DIR="${HF_CKPT_DIR:-${DATA_BASE}/models/unimatch_v2/official_checkpoints}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_BASE}/outputs/unimatch_v2}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

BASE_CKPT="${HF_CKPT_DIR}/cityscapes_unimatch_v2_1_16labels_dinov2_base.pth"
SMALL_CKPT="${HF_CKPT_DIR}/cityscapes_unimatch_v2_1_16labels_dinov2_small.pth"

if [ -f "${BASE_CKPT}" ]; then
    echo "=== Evaluating Official DINOv2-Base 1/16 Checkpoint (Expected: ~83.52%–83.60% mIoU) ==="
    python tools/eval_checkpoint.py \
        --config configs/experiments/p00_official_eval_base_1_16.yaml \
        --checkpoint "${BASE_CKPT}" \
        --branch both \
        --run-diagnostics
else
    echo "[WARN] ${BASE_CKPT} not found in ${HF_CKPT_DIR}; check downloaded filenames in ${HF_CKPT_DIR}."
    ls -la "${HF_CKPT_DIR}"
fi

if [ -f "${SMALL_CKPT}" ]; then
    echo "=== Evaluating Official DINOv2-Small 1/16 Checkpoint (Expected: ~80.52%–80.55% mIoU) ==="
    python tools/eval_checkpoint.py \
        --config configs/experiments/p00_official_eval_small_1_16.yaml \
        --checkpoint "${SMALL_CKPT}" \
        --branch both
fi
