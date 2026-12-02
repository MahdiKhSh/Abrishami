#!/usr/bin/env bash
# ==============================================================================
# 03_run_tests_and_smoke.sh — Automated Pytest Suite, Efficiency Benchmark,
#                             Smoke Test, and Interruption-Resume Verification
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

mkdir -p "${OUTPUT_ROOT}/benchmarks" "${OUTPUT_ROOT}/smoke"

echo "=== [1/4] Running Full Automated Pytest Suite ==="
pytest tests/ -v --tb=short | tee "${OUTPUT_ROOT}/benchmarks/pytest_results.log"

echo "=== [2/4] Profiling Single-A100 Throughput & VRAM (Baseline vs EviGeo-SSL) ==="
python tools/benchmark_efficiency.py \
    --config configs/experiments/p01_pilot10_baseline_base_1_16.yaml \
    --output-json "${OUTPUT_ROOT}/benchmarks/profile_baseline_bf16.json"

python tools/benchmark_efficiency.py \
    --config configs/experiments/p02_pilot10_evigeo_base_1_16.yaml \
    --output-json "${OUTPUT_ROOT}/benchmarks/profile_evigeo_bf16.json"

echo "=== [3/4] Running 1-Epoch Smoke Test + Checkpoint Creation ==="
SMOKE_DIR="${OUTPUT_ROOT}/smoke/smoke_evigeo_resume_test"
rm -rf "${SMOKE_DIR}"
python tools/train_research.py \
    --config configs/experiments/p02_pilot10_evigeo_base_1_16.yaml \
    --max-epochs 1 \
    --max-opt-steps 6 \
    --skip-val \
    --opts "logging.save_path=${SMOKE_DIR}"

echo "=== [4/4] Verifying Interruption & Resume to Epoch 2 ==="
python tools/train_research.py \
    --config configs/experiments/p02_pilot10_evigeo_base_1_16.yaml \
    --max-epochs 2 \
    --max-opt-steps 6 \
    --skip-val \
    --opts "logging.save_path=${SMOKE_DIR}"

ls -lh "${SMOKE_DIR}"
echo "[OK] Automated tests, A100 benchmarks, smoke test, and resume check ALL PASSED."
