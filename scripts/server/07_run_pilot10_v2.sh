#!/usr/bin/env bash
# ==============================================================================
# 07_run_pilot10_v2.sh — Verification, Smoke/Resume Gate, Efficiency Profile,
#                        and Matched 10% Pilot Run for EviGeo-SSL v2 (P06)
#                        Preserves existing P01 (Baseline) & P02 (EviGeo v1)!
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

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

mkdir -p "${OUTPUT_ROOT}/benchmarks" "${OUTPUT_ROOT}/smoke"

echo "=== [1/5] Running Full Automated Pytest Suite (v1 + v2 Verification) ==="
pytest tests/ -v --tb=short | tee "${OUTPUT_ROOT}/benchmarks/pytest_v2_results.log"

echo "=== [2/5] Profiling Single-A100 Throughput & VRAM for EviGeo-SSL v2 (P06) ==="
python tools/benchmark_efficiency.py \
    --config configs/experiments/p06_pilot10_evigeo_v2_base_1_16.yaml \
    --warmup-steps 5 --measure-steps 25 \
    --output-json "${OUTPUT_ROOT}/benchmarks/profile_evigeo_v2_bf16.json"

echo "=== [3/5] Verifying Atomic Checkpoint & Prototype-Bank Resume for EviGeo-SSL v2 ==="
SMOKE_V2_DIR="${OUTPUT_ROOT}/smoke/smoke_evigeo_v2_resume_test"
rm -rf "${SMOKE_V2_DIR}"
python tools/train_research.py \
    --config configs/experiments/p06_pilot10_evigeo_v2_base_1_16.yaml \
    --max-epochs 1 \
    --max-opt-steps 6 \
    --skip-val \
    --opts "logging.save_path=${SMOKE_V2_DIR}"

python tools/train_research.py \
    --config configs/experiments/p06_pilot10_evigeo_v2_base_1_16.yaml \
    --max-epochs 2 \
    --max-opt-steps 6 \
    --skip-val \
    --opts "logging.save_path=${SMOKE_V2_DIR}"

echo "=== [4/5] Stage 1 Matched 10% Pilot — EviGeo-SSL v2 (P06: 19L + 279U, 60/180 ep, Seed=2026) ==="
if [ ! -f "${OUTPUT_ROOT}/P01_pilot10_baseline_dinov2_base_1_16/summary.json" ]; then
    echo "[INFO] P01 Baseline summary.json not found in ${OUTPUT_ROOT}; running P01 Baseline first..."
    python tools/train_research.py \
        --config configs/experiments/p01_pilot10_baseline_base_1_16.yaml
else
    echo "[INFO] Preserving existing P01 Baseline results at ${OUTPUT_ROOT}/P01_pilot10_baseline_dinov2_base_1_16"
fi

python tools/train_research.py \
    --config configs/experiments/p06_pilot10_evigeo_v2_base_1_16.yaml

echo "=== [5/5] Exporting Unified Matched Pilot Comparison (P01 Baseline vs P02 v1 vs P06 v2) ==="
EXP_LIST=("${OUTPUT_ROOT}/P01_pilot10_baseline_dinov2_base_1_16")
if [ -f "${OUTPUT_ROOT}/P02_pilot10_evigeo_dinov2_base_1_16/summary.json" ]; then
    EXP_LIST+=("${OUTPUT_ROOT}/P02_pilot10_evigeo_dinov2_base_1_16")
fi
EXP_LIST+=("${OUTPUT_ROOT}/P06_pilot10_evigeo_v2_dinov2_base_1_16")

python tools/export_results.py \
    --exp-dirs "${EXP_LIST[@]}" \
    --output-dir "${OUTPUT_ROOT}/pilot10_v2_comparison_report"

cat "${OUTPUT_ROOT}/pilot10_v2_comparison_report/comparison_table.md"
echo ""
echo "[STOP FOR GO/NO-GO GATE] Review ${OUTPUT_ROOT}/pilot10_v2_comparison_report/comparison_table.md before running Stage 2 (08_run_full_stage2_v2.sh)!"
