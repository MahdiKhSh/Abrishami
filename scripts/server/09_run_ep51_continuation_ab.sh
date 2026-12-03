#!/usr/bin/env bash
# ==============================================================================
# 09_run_ep51_continuation_ab.sh — Forensic Audit of P06 + Isolated Controlled
#   Continuation A/B Test from Pre-Collapse Epoch-51 Checkpoint:
#     - Control   (C01): Unchanged EviGeo-SSL v2 (stabilization=OFF, forensic=ON)
#     - Treatment (C02): Stabilized EviGeo-SSL v2.1 (stabilization=ON)
#   Preserves P01, P02, and P06 100% untouched in separate output directories!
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

echo "=== [0/6] Pre-Flight Hardware & Resource Check (Non-Destructive) ==="
nvidia-smi
free -h
df -h "${DATA_BASE}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

mkdir -p "${OUTPUT_ROOT}/benchmarks" "${OUTPUT_ROOT}/forensics"

echo "=== [1/6] Running Full Pytest Suite (v1 + v2 + v2.1 Stabilization & Resume Isolation) ==="
pytest tests/ -v --tb=short | tee "${OUTPUT_ROOT}/benchmarks/pytest_v2_1_results.log"

echo "=== [2/6] Forensic Inspection of P06 & Pre-Collapse Epoch-51 Seed Selection ==="
P06_DIR="${OUTPUT_ROOT}/P06_pilot10_evigeo_v2_dinov2_base_1_16"
SEED_TXT="${OUTPUT_ROOT}/forensics/p06_selected_ep51_seed.txt"
python tools/inspect_forensic_checkpoints.py \
    --exp-dir "${P06_DIR}" \
    --max-seed-epoch 51 \
    --spike-thresh 25.0 \
    --output-json "${OUTPUT_ROOT}/forensics/p06_forensic_audit.json" \
    --write-seed-path "${SEED_TXT}"

if [ ! -s "${SEED_TXT}" ]; then
    echo "[ERROR] Could not resolve pre-collapse checkpoint from ${P06_DIR}!"
    exit 1
fi
export P06_SEED_CKPT
P06_SEED_CKPT="$(head -n 1 "${SEED_TXT}" | tr -d '\r\n')"
echo "[VERIFIED SEED CHECKPOINT] ${P06_SEED_CKPT}"

echo "=== [3/6] Isolated Continuation Control (C01: Unchanged V2 from Epoch-51 Seed) ==="
python tools/train_research.py \
    --config configs/experiments/c01_cont_ep51_unchanged_v2.yaml \
    --resume-from "${P06_SEED_CKPT}"

echo "=== [4/6] Isolated Continuation Treatment (C02: Stabilized V2.1 from Exact Same Epoch-51 Seed) ==="
python tools/train_research.py \
    --config configs/experiments/c02_cont_ep51_stabilized_v2_1.yaml \
    --resume-from "${P06_SEED_CKPT}"

echo "=== [5/6] Running Post-Continuation Gradient Forensics on C01 vs. C02 ==="
python tools/inspect_forensic_checkpoints.py \
    --exp-dir "${OUTPUT_ROOT}/C01_cont_ep51_unchanged_v2_dinov2_base_1_16" \
    --spike-thresh 20.0 \
    --output-json "${OUTPUT_ROOT}/forensics/c01_unchanged_forensic.json"

python tools/inspect_forensic_checkpoints.py \
    --exp-dir "${OUTPUT_ROOT}/C02_cont_ep51_stabilized_v2_1_dinov2_base_1_16" \
    --spike-thresh 20.0 \
    --output-json "${OUTPUT_ROOT}/forensics/c02_stabilized_forensic.json"

echo "=== [6/6] Exporting Controlled Epoch-51 Continuation A/B Report (P06 vs C01 vs C02) ==="
python tools/export_results.py \
    --exp-dirs \
        "${P06_DIR}" \
        "${OUTPUT_ROOT}/C01_cont_ep51_unchanged_v2_dinov2_base_1_16" \
        "${OUTPUT_ROOT}/C02_cont_ep51_stabilized_v2_1_dinov2_base_1_16" \
    --output-dir "${OUTPUT_ROOT}/continuation_ep51_ab_report"

cat "${OUTPUT_ROOT}/continuation_ep51_ab_report/comparison_table.md"
echo ""
echo "[DONE] Review C01 vs C02 in ${OUTPUT_ROOT}/continuation_ep51_ab_report/comparison_table.md, then run scripts/server/10_run_pilot10_p10_v2_1.sh!"
