# Copy-Paste Execution Commands for Remote Ubuntu 22.04 + NVIDIA A100-80GB Server

> **CRITICAL HARDWARE WARNING**:  
> **ALL COMMANDS IN THIS DOCUMENT MUST RUN EXCLUSIVELY ON THE REMOTE LINUX A100-80GB SERVER.**  
> **NEVER** run any training, evaluation, dataset audit, pytest, or benchmark command on the local Windows GTX 1650 laptop.

---

## 0. Common Environment Variables (Run at Top of Every Server Shell / `tmux` Pane)

```bash
# [LINUX A100 SERVER ONLY]
export DATA_BASE="/data"   # Change ONLY if your server's 2TB volume is mounted elsewhere
export PROJECT_DIR="${DATA_BASE}/projects/UniMatch-V2-Research"
export VENV_DIR="${DATA_BASE}/venvs/unimatch_v2"
export CITYSCAPES_ROOT="${DATA_BASE}/datasets/cityscapes"
export PRETRAINED_DIR="${DATA_BASE}/models/unimatch_v2/pretrained"
export HF_CKPT_DIR="${DATA_BASE}/models/unimatch_v2/official_checkpoints"
export OUTPUT_ROOT="${DATA_BASE}/outputs/unimatch_v2"
export CUDA_VISIBLE_DEVICES=0
```

---

## 1. Environment Preparation & Pre-Flight Server Audit (Non-Destructive)

```bash
# [LINUX A100 SERVER ONLY]
# Step 1a: Sync or clone this repository onto the Linux server (run from laptop/git or on server)
mkdir -p /data/projects
# (After transferring/cloning repository into /data/projects/UniMatch-V2-Research):
cd "${PROJECT_DIR}"
chmod +x scripts/server/*.sh

# Step 1b: Inspect GPU availability, active PIDs, RAM, disk space, and CUDA driver BEFORE allocating GPU
bash scripts/server/00_preflight_check.sh
```

---

## 2. Virtual Environment & Dependency Installation

```bash
# [LINUX A100 SERVER ONLY]
cd "${PROJECT_DIR}"
bash scripts/server/01_setup_venv.sh
source "${VENV_DIR}/bin/activate"
```

---

## 3. Dataset Preparation & Deterministic 10% Pilot Split Generation

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

# Verify expected Cityscapes layout exists (read-only check):
ls -la "${CITYSCAPES_ROOT}/leftImg8bit/train" "${CITYSCAPES_ROOT}/leftImg8bit/val" \
       "${CITYSCAPES_ROOT}/gtFine/train" "${CITYSCAPES_ROOT}/gtFine/val"

# Generate deterministic 10% pilot split (19 labeled + 279 unlabeled, seed=2026, ZERO unlabeled GT access)
python tools/generate_pilot_split.py --split 1_16 --fraction 0.10 --seed 2026
cat splits/cityscapes_pilot10/1_16/manifest_metadata.json
```

---

## 4. Dataset Integrity & Zero-Leakage Split Audit

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"
mkdir -p "${OUTPUT_ROOT}/audits"

# Audit full official 1/16 split + verify all 2048x1024 images & permitted labelTrainIds masks
python tools/audit_dataset.py \
    --data-root "${CITYSCAPES_ROOT}" \
    --labeled-id-path splits/cityscapes/1_16/labeled.txt \
    --unlabeled-id-path splits/cityscapes/1_16/unlabeled.txt \
    --val-id-path splits/cityscapes/val.txt \
    --split-name 1_16 \
    --output-json "${OUTPUT_ROOT}/audits/audit_full_1_16.json"

# Audit 10% pilot split manifests (verifies single-column unlabeled firewall & zero overlap)
python tools/audit_dataset.py \
    --data-root "${CITYSCAPES_ROOT}" \
    --labeled-id-path splits/cityscapes_pilot10/1_16/labeled.txt \
    --unlabeled-id-path splits/cityscapes_pilot10/1_16/unlabeled.txt \
    --val-id-path splits/cityscapes/val.txt \
    --manifests-only \
    --output-json "${OUTPUT_ROOT}/audits/audit_pilot10_1_16.json"
```

---

## 5. Pretrained Initialization & Official Checkpoint Verification

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

# Download DINOv2 initialization encoders + official HuggingFace UniMatch V2 weights (for P00 eval ONLY)
bash scripts/server/02_prepare_and_audit_data.sh

# Record SHA-256 checksums of all downloaded weights
sha256sum "${PRETRAINED_DIR}"/*.pth "${HF_CKPT_DIR}"/*.pth 2>/dev/null | tee "${OUTPUT_ROOT}/audits/all_weights_sha256.txt"
```

---

## 6. Automated Scientific Test Suite (`pytest`)

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"
mkdir -p "${OUTPUT_ROOT}/benchmarks"

pytest tests/ -v --tb=short | tee "${OUTPUT_ROOT}/benchmarks/pytest_results.log"
```

---

## 7. GPU Smoke Test & Atomic Interruption-Resume Verification

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

SMOKE_DIR="${OUTPUT_ROOT}/smoke/smoke_evigeo_resume_test"
rm -rf "${SMOKE_DIR}"

# Run 6 optimizer steps of Epoch 0 and save atomic checkpoints
python tools/train_research.py \
    --config configs/experiments/p02_pilot10_evigeo_base_1_16.yaml \
    --max-epochs 1 \
    --max-opt-steps 6 \
    --skip-val \
    --opts "logging.save_path=${SMOKE_DIR}"

# Resume automatically from latest.pth into Epoch 1 (verifies SHA-256 guards & RNG restore)
python tools/train_research.py \
    --config configs/experiments/p02_pilot10_evigeo_base_1_16.yaml \
    --max-epochs 2 \
    --max-opt-steps 6 \
    --skip-val \
    --opts "logging.save_path=${SMOKE_DIR}"

ls -lh "${SMOKE_DIR}"
```

---

## 8. Single-A100 Computational Efficiency & VRAM Benchmark

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

# Profile Baseline (BF16 compute + FP32 loss)
python tools/benchmark_efficiency.py \
    --config configs/experiments/p01_pilot10_baseline_base_1_16.yaml \
    --warmup-steps 5 --measure-steps 25 \
    --output-json "${OUTPUT_ROOT}/benchmarks/profile_baseline_bf16.json"

# Profile Proposed EviGeo-SSL (BF16 compute + FP32 loss)
python tools/benchmark_efficiency.py \
    --config configs/experiments/p02_pilot10_evigeo_base_1_16.yaml \
    --warmup-steps 5 --measure-steps 25 \
    --output-json "${OUTPUT_ROOT}/benchmarks/profile_evigeo_bf16.json"
```

---

## 9. Experiment `P00` — Official Pretrained Checkpoint Evaluation & Failure Diagnostics

```bash
# [LINUX A100 SERVER ONLY — Recommended inside tmux]
tmux new -s unimatch_p00
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

bash scripts/server/04_run_p00_official_eval.sh
cat "${OUTPUT_ROOT}/P00_official_eval_dinov2_base_1_16/eval_report.json" | head -n 80
```

---

## 10. Stage 1 — Experiment `P01`: Matched 10% Pilot Baseline Training

```bash
# [LINUX A100 SERVER ONLY — Run inside tmux!]
tmux new -s unimatch_pilot
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

python tools/train_research.py \
    --config configs/experiments/p01_pilot10_baseline_base_1_16.yaml
```

---

## 11. Stage 1 — Experiment `P02`: Matched 10% Pilot `EviGeo-SSL` Training (+ Optional `P03–P05`)

```bash
# [LINUX A100 SERVER ONLY — Inside tmux]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

python tools/train_research.py \
    --config configs/experiments/p02_pilot10_evigeo_base_1_16.yaml

# Optional component screening (run ONLY if decomposing gains or diagnosing P02):
# python tools/train_research.py --config configs/experiments/p03_pilot10_ablation_eadr_only.yaml
# python tools/train_research.py --config configs/experiments/p04_pilot10_ablation_pgc_only.yaml
# python tools/train_research.py --config configs/experiments/p05_pilot10_ablation_eadr_pgc_nogradproj.yaml
```

---

## 12. Pilot Result Comparison (Go / No-Go Gate Before Full Dataset!)

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

python tools/export_results.py \
    --exp-dirs \
        "${OUTPUT_ROOT}/P01_pilot10_baseline_dinov2_base_1_16" \
        "${OUTPUT_ROOT}/P02_pilot10_evigeo_dinov2_base_1_16" \
    --output-dir "${OUTPUT_ROOT}/pilot10_comparison_report"

cat "${OUTPUT_ROOT}/pilot10_comparison_report/comparison_table.md"
```

> **PAUSE HERE**: Provide the output of `comparison_table.md` and `P00` `eval_report.json` for scientific Go/No-Go review before launching Stage 2!

---

## 13. Stage 2 — Experiment `F01`: Full 100% Official Cityscapes `1/16` Baseline

```bash
# [LINUX A100 SERVER ONLY — Run inside tmux ONLY AFTER Pilot Go/No-Go Approval!]
tmux new -s unimatch_stage2
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

python tools/train_research.py \
    --config configs/experiments/f01_full_baseline_base_1_16.yaml
```

---

## 14. Stage 2 — Experiment `F02`: Full 100% Official Cityscapes `1/16` `EviGeo-SSL`

```bash
# [LINUX A100 SERVER ONLY — Run inside tmux ONLY AFTER Pilot Go/No-Go Approval!]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

python tools/train_research.py \
    --config configs/experiments/f02_full_evigeo_base_1_16.yaml
```

---

## 15. Live Experiment Monitoring (After Reconnecting via SSH)

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

# 1. One-command table of all active & finished experiments (epoch, EMA mIoU, Best EMA, VRAM, GPU hours):
python tools/monitor_status.py --output-root "${OUTPUT_ROOT}"

# 2. Tail human-readable log of an active run:
tail -n 40 -f "${OUTPUT_ROOT}/P02_pilot10_evigeo_dinov2_base_1_16/training.log"

# 3. Reattach to active tmux session:
tmux ls
tmux attach -t unimatch_pilot
```

---

## 16. Safe Interruption Recovery & Continuation Commands

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

# Resume an interrupted run from exact latest.pth (or latest_backup.pth automatically if needed):
# Simply re-run the EXACT same command — the trainer detects latest.pth, verifies SHA-256 hashes,
# restores weights/optimizer/RNG/research EMA trackers, and continues from epoch+1!
python tools/train_research.py \
    --config configs/experiments/f02_full_evigeo_base_1_16.yaml

# Optional: Extend a 60-epoch pilot screening run cleanly to full 180 epochs without restarting:
python tools/train_research.py \
    --config configs/experiments/p02_pilot10_evigeo_base_1_16.yaml \
    --max-epochs 180
```

---

## 17. Final Scientific Result & Publication Figure Export

```bash
# [LINUX A100 SERVER ONLY]
source "${VENV_DIR}/bin/activate"
cd "${PROJECT_DIR}"

python tools/export_results.py \
    --exp-dirs \
        "${OUTPUT_ROOT}/F01_full_baseline_dinov2_base_1_16" \
        "${OUTPUT_ROOT}/F02_full_evigeo_dinov2_base_1_16" \
    --output-dir "${OUTPUT_ROOT}/final_stage2_publication_artifacts"

ls -lh "${OUTPUT_ROOT}/final_stage2_publication_artifacts"
cat "${OUTPUT_ROOT}/final_stage2_publication_artifacts/comparison_table.md"
```


---

## 18. Cycle-2 Improved Method (`EviGeo-SSL v2` — Experiment `P06` Matched 10% Pilot)

Reuses the existing server virtual environment, Cityscapes dataset, `splits/cityscapes_pilot10/1_16/`, `dinov2_base.pth`, and completed `P01` (`62.488%`) & `P02` (`62.252%`) outputs without overwriting anything!

```bash
# [LINUX A100 SERVER ONLY — Inside tmux!]
tmux new -s unimatch_pilot_v2
export DATA_BASE="/data"
export PROJECT_DIR="${DATA_BASE}/projects/UniMatch-V2-Research"
export VENV_DIR="${DATA_BASE}/venvs/unimatch_v2"
export CITYSCAPES_ROOT="${DATA_BASE}/datasets/cityscapes"
export PRETRAINED_DIR="${DATA_BASE}/models/unimatch_v2/pretrained"
export OUTPUT_ROOT="${DATA_BASE}/outputs/unimatch_v2"
export CUDA_VISIBLE_DEVICES=0

cd "${PROJECT_DIR}"
git pull origin unimatch-v2-evigeo
chmod +x scripts/server/*.sh
source "${VENV_DIR}/bin/activate"

# Runs full pytest suite (v1 + v2), profiles VRAM/speed, tests atomic resume,
# runs P06 (60/180 epochs, 2,100 steps, seed 2026), and exports P01 vs P02 vs P06 table:
bash scripts/server/07_run_pilot10_v2.sh
```

---

## 19. Cycle-2.1 Gradient Stabilization (`EviGeo-SSL v2.1` — Epoch-51 Continuation `C01`/`C02` & Fresh Pilot `P10`)

Preserves all existing outputs (`P00`, `P01`, `P02`, `P06`) untouched in separate directories and enforces zero validation-driven training decisions.

```bash
# [LINUX A100 SERVER ONLY — Inside tmux!]
tmux new -s unimatch_v2_1_stab
export DATA_BASE="/data"
export PROJECT_DIR="${DATA_BASE}/projects/UniMatch-V2-Research"
export VENV_DIR="${DATA_BASE}/venvs/unimatch_v2"
export CITYSCAPES_ROOT="${DATA_BASE}/datasets/cityscapes"
export PRETRAINED_DIR="${DATA_BASE}/models/unimatch_v2/pretrained"
export OUTPUT_ROOT="${DATA_BASE}/outputs/unimatch_v2"
export CUDA_VISIBLE_DEVICES=0

cd "${PROJECT_DIR}"
git fetch origin
git checkout unimatch-v2-evigeo
git pull --ff-only origin unimatch-v2-evigeo
chmod +x scripts/server/*.sh
source "${VENV_DIR}/bin/activate"

# Step 1: Forensic audit of P06 + Controlled Epoch-51 Continuation A/B (C01 Unchanged vs. C02 Stabilized):
bash scripts/server/09_run_ep51_continuation_ab.sh

# Step 2: Fresh Matched 60-Epoch 10% Pilot with Stabilized EviGeo-SSL v2.1 (P10, Seed=2026):
bash scripts/server/10_run_pilot10_p10_v2_1.sh
```
