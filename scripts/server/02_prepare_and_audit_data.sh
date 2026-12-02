#!/usr/bin/env bash
# ==============================================================================
# 02_prepare_and_audit_data.sh — Download Pretrained Weights, Generate Pilot 10%
#                                Split, and Audit Cityscapes Dataset Integrity
# TARGET: Remote Linux A100-80GB Server ONLY
# ==============================================================================
set -euo pipefail

export DATA_BASE="${DATA_BASE:-/data}"
export PROJECT_DIR="${PROJECT_DIR:-${DATA_BASE}/projects/UniMatch-V2-Research}"
export VENV_DIR="${VENV_DIR:-${DATA_BASE}/venvs/unimatch_v2}"
export CITYSCAPES_ROOT="${CITYSCAPES_ROOT:-${DATA_BASE}/datasets/cityscapes}"
export PRETRAINED_DIR="${PRETRAINED_DIR:-${DATA_BASE}/models/unimatch_v2/pretrained}"
export HF_CKPT_DIR="${HF_CKPT_DIR:-${DATA_BASE}/models/unimatch_v2/official_checkpoints}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_BASE}/outputs/unimatch_v2}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

mkdir -p "${PRETRAINED_DIR}" "${HF_CKPT_DIR}" "${OUTPUT_ROOT}/audits"

echo "=== [1/4] Downloading Permitted Meta DINOv2 Initialization Encoders ==="
if [ ! -f "${PRETRAINED_DIR}/dinov2_small.pth" ]; then
    curl -L --fail -o "${PRETRAINED_DIR}/dinov2_small.pth" \
        https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
fi
if [ ! -f "${PRETRAINED_DIR}/dinov2_base.pth" ]; then
    curl -L --fail -o "${PRETRAINED_DIR}/dinov2_base.pth" \
        https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
fi
sha256sum "${PRETRAINED_DIR}/dinov2_small.pth" "${PRETRAINED_DIR}/dinov2_base.pth" | tee "${OUTPUT_ROOT}/audits/dinov2_pretrained_sha256.txt"

echo "=== [2/4] Downloading Official UniMatch V2 Cityscapes Checkpoints (For P00 Eval ONLY!) ==="
python - <<'PY'
import os
from huggingface_hub import hf_hub_download, list_repo_files

ckpt_dir = os.environ["HF_CKPT_DIR"]
files = [f for f in list_repo_files("LiheYoung/UniMatch-V2") if "cityscapes" in f.lower() and f.endswith(".pth")]
print("Available official Cityscapes checkpoints on HuggingFace:", files)
for fname in files:
    if "1_16" in fname:
        local_p = hf_hub_download(repo_id="LiheYoung/UniMatch-V2", filename=fname, local_dir=ckpt_dir)
        print("Downloaded:", local_p)
PY

echo "=== [3/4] Generating Deterministic 10% Pilot Split (Seed 2026, Zero Unlabeled GT Access) ==="
python tools/generate_pilot_split.py --split 1_16 --fraction 0.10 --seed 2026

echo "=== [4/4] Auditing Official 100% and Pilot 10% Splits + Cityscapes Files ==="
python tools/audit_dataset.py \
    --data-root "${CITYSCAPES_ROOT}" \
    --labeled-id-path splits/cityscapes/1_16/labeled.txt \
    --unlabeled-id-path splits/cityscapes/1_16/unlabeled.txt \
    --val-id-path splits/cityscapes/val.txt \
    --split-name 1_16 \
    --output-json "${OUTPUT_ROOT}/audits/audit_full_1_16.json"

python tools/audit_dataset.py \
    --data-root "${CITYSCAPES_ROOT}" \
    --labeled-id-path splits/cityscapes_pilot10/1_16/labeled.txt \
    --unlabeled-id-path splits/cityscapes_pilot10/1_16/unlabeled.txt \
    --val-id-path splits/cityscapes/val.txt \
    --manifests-only \
    --output-json "${OUTPUT_ROOT}/audits/audit_pilot10_1_16.json"

echo "[OK] Data preparation, checksums, and zero-leakage audits passed."
