#!/usr/bin/env bash
# ==============================================================================
# 10_run_pilot10_p10_v2_1.sh — Fresh Matched 60-Epoch 10% Cityscapes Pilot for
#   Stabilized EviGeo-SSL v2.1 (P10: 19L + 279U, 60/180 ep, Seed=2026)
#   Preserves P01, P02, P06, C01, and C02 in separate output directories!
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

echo "=== [0/5] Pre-Flight Hardware & Resource Check ==="
nvidia-smi
free -h
df -h "${DATA_BASE}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

mkdir -p "${OUTPUT_ROOT}/benchmarks" "${OUTPUT_ROOT}/smoke" "${OUTPUT_ROOT}/forensics"

echo "=== [1/5] Running Automated Pytest Verification ==="
pytest tests/ -v --tb=short

echo "=== [2/5] Verifying Atomic Checkpoint & Stabilizer State Resume for EviGeo-SSL v2.1 ==="
SMOKE_V21_DIR="${OUTPUT_ROOT}/smoke/smoke_evigeo_v2_1_resume_test"
rm -rf "${SMOKE_V21_DIR}"
python tools/train_research.py \
    --config configs/experiments/p10_pilot10_evigeo_v2_1_stabilized_base_1_16.yaml \
    --max-epochs 1 \
    --max-opt-steps 6 \
    --skip-val \
    --opts "logging.save_path=${SMOKE_V21_DIR}"

python tools/train_research.py \
    --config configs/experiments/p10_pilot10_evigeo_v2_1_stabilized_base_1_16.yaml \
    --max-epochs 2 \
    --max-opt-steps 6 \
    --skip-val \
    --opts "logging.save_path=${SMOKE_V21_DIR}"

echo "=== [3/5] Running Fresh Matched 60-Epoch 10% Pilot — EviGeo-SSL v2.1 (P10, Seed=2026) ==="
python tools/train_research.py \
    --config configs/experiments/p10_pilot10_evigeo_v2_1_stabilized_base_1_16.yaml

echo "=== [4/5] Forensic Gradient Audit of Fresh P10 Run ==="
P10_DIR="${OUTPUT_ROOT}/P10_pilot10_evigeo_v2_1_stabilized_dinov2_base_1_16"
python tools/inspect_forensic_checkpoints.py \
    --exp-dir "${P10_DIR}" \
    --spike-thresh 20.0 \
    --output-json "${OUTPUT_ROOT}/forensics/p10_stabilized_forensic.json"

echo "=== [5/5] Exporting Unified Matched Pilot Comparison (P01 vs P02 vs P06 vs P10) ==="
EXP_LIST=()
for d in \
    "${OUTPUT_ROOT}/P01_pilot10_baseline_dinov2_base_1_16" \
    "${OUTPUT_ROOT}/P02_pilot10_evigeo_dinov2_base_1_16" \
    "${OUTPUT_ROOT}/P06_pilot10_evigeo_v2_dinov2_base_1_16" \
    "${OUTPUT_ROOT}/C02_cont_ep51_stabilized_v2_1_dinov2_base_1_16" \
    "${P10_DIR}"; do
    if [ -f "${d}/summary.json" ]; then
        EXP_LIST+=("${d}")
    fi
done

python tools/export_results.py \
    --exp-dirs "${EXP_LIST[@]}" \
    --output-dir "${OUTPUT_ROOT}/pilot10_v2_1_comparison_report"

cat "${OUTPUT_ROOT}/pilot10_v2_1_comparison_report/comparison_table.md"
echo ""
echo "[STOP FOR GO/NO-GO GATE] Verify Best EMA >= 65.124% (target > 66%), Best-to-Final Drop < 1.0 pp, and zero catastrophic gradient spikes before launching Stage 2 (F10)!"
