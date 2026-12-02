#!/usr/bin/env bash
# ==============================================================================
# 01_setup_venv.sh — Isolated Virtual Environment & Dependency Setup on A100
# TARGET: Remote Linux A100-80GB Server ONLY
# ==============================================================================
set -euo pipefail

export DATA_BASE="${DATA_BASE:-/data}"
export PROJECT_DIR="${PROJECT_DIR:-${DATA_BASE}/projects/UniMatch-V2-Research}"
export VENV_DIR="${VENV_DIR:-${DATA_BASE}/venvs/unimatch_v2}"
export PRETRAINED_DIR="${PRETRAINED_DIR:-${DATA_BASE}/models/unimatch_v2/pretrained}"
export HF_CKPT_DIR="${HF_CKPT_DIR:-${DATA_BASE}/models/unimatch_v2/official_checkpoints}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_BASE}/outputs/unimatch_v2}"
export CACHE_DIR="${CACHE_DIR:-${DATA_BASE}/cache}"

mkdir -p "${PRETRAINED_DIR}" "${HF_CKPT_DIR}" "${OUTPUT_ROOT}" "${CACHE_DIR}/pip" "${CACHE_DIR}/huggingface"
export PIP_CACHE_DIR="${CACHE_DIR}/pip"
export HF_HOME="${CACHE_DIR}/huggingface"

if [ ! -d "${VENV_DIR}" ]; then
    echo "[INFO] Creating dedicated virtual environment at ${VENV_DIR} ..."
    python3 -m venv "${VENV_DIR}"
else
    echo "[INFO] Reusing existing virtual environment at ${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip wheel setuptools
# Install PyTorch (CUDA 12.x compatible with A100 driver >= 525; adjust index-url if CUDA 11.8 driver)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pip install \
    "pyyaml>=6.0" \
    easydict \
    tensorboard \
    opencv-python-headless \
    scipy \
    scikit-learn \
    scikit-image \
    einops \
    h5py \
    matplotlib \
    pillow \
    huggingface_hub \
    pytest

# Optional xFormers for memory-efficient attention on A100
python -m pip install xformers --index-url https://download.pytorch.org/whl/cu121 || \
    echo "[WARN] Optional xformers wheel skipped; falling back to standard/SDPA attention."

cd "${PROJECT_DIR}"
python tools/audit_server_env.py --check-paths "${DATA_BASE}" "${PROJECT_DIR}" --output-json "${OUTPUT_ROOT}/server_env_audit.json"
echo "[OK] Environment verified and recorded to ${OUTPUT_ROOT}/server_env_audit.json"
