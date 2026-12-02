# Stage 2 Experimental Protocol: 100% Official Cityscapes Training Split

## 1. Entry Prerequisite (Mandatory Gate)

Stage 2 experiments (`F01`, `F02`, and multi-seed / multi-split extensions) may **only** be launched after:
1. `P00` official checkpoint evaluation has been verified on the A100 server,
2. All `pytest` scientific verification tests and interruption-resume tests have passed on the A100 server, and
3. The documented Stage 1 (`10%` pilot `P01` vs. `P02`) Go/No-Go report confirms positive, efficient improvement.

---

## 2. Primary Full-Dataset Comparison (`Cityscapes 1/16` + `DINOv2-Base`)

Both primary experiments start **strictly from scratch** using identical `pretrained/dinov2_base.pth` initialization (**never** from `P01`/`P02` pilot checkpoints!):

| Experiment ID | Config | Split | Labeled | Unlabeled | Epochs | Optimizer Steps | Method |
|---|---|---|---:|---:|---:|---:|---|
| **`F01`** | `configs/experiments/f01_full_baseline_base_1_16.yaml` | `1/16` | `186` | `2,789` | `180` | `62,820` | Reproduced `UniMatch V2` Baseline |
| **`F02`** | `configs/experiments/f02_full_evigeo_base_1_16.yaml` | `1/16` | `186` | `2,789` | `180` | `62,820` | Proposed **`EviGeo-SSL`** |

### Reference & Target Benchmarks (`Cityscapes 1/16`, `DINOv2-Base`, `500` Val Images)
- **Published Paper Reference (Yang et al., TPAMI 2025)**: `83.6%` mIoU (`EMA: 83.60% @epoch-120`, `Final @epoch-179: 83.47%`)
- **Minimum Meaningful Scientific Target**: Consistent, multi-seed improvement over independently reproduced `F01` baseline + improved Boundary/Small-Object mIoU + reduced late-epoch confirmation-bias drop
- **Initial Absolute Target**: `>= 84.0%` EMA mIoU
- **Strong Research Target**: `>= 84.6%` EMA mIoU
- **Ambitious Target**: `>= 85.0%` EMA mIoU *(approaching full-supervision upper bound `85.2%`!)*

---

## 3. Statistical Verification (Multi-Seed Protocol)

To support Q1 journal / top-tier conference statistical claims on `Cityscapes 1/16`:
- Execute `F01` and `F02` across **3 independent random seeds**: `SEED in {2026, 2027, 2028}` (`scripts/server/06_run_full_stage2.sh`).
- Report **`Mean ± Std`** across the 3 seeds for:
  - Best EMA mIoU (%)
  - Final-Epoch EMA mIoU (%)
  - Boundary mIoU (%)
  - Autonomous-Driving Small/Thin-Object mIoU (%)
  - Expected Calibration Error (`ECE %`)
  - Total GPU Hours & Peak VRAM (GB)
- Never cherry-pick a favorable seed or discard an unfavorable seed.

---

## 4. Multi-Split Generalization & Minimal Full-Dataset Ablation Plan

Once `1/16` superiority is confirmed, extend selectively according to measured A100 budget:

1. **Official Semi-Supervised Partitions (`DINOv2-Base`, 180 Epochs)**:
   - `F03` (`1/8`: `372` labeled, `2,603` unlabeled — Published ref: `84.3%`)
   - `F04` (`1/4`: `744` labeled, `2,231` unlabeled — Published ref: `84.5%`)
   - `F05` (`1/2`: `1,488` labeled, `1,487` unlabeled — Published ref: `85.1%`)
2. **Minimal Full-Dataset `1/16` Component Ablation Table (Single Seed `2026`)**:
   - Row 1: `F01` — Baseline (`UniMatch V2`)
   - Row 2: `F01 + EADR` (`eadr.enabled=true`)
   - Row 3: `F01 + EADR + PGC` (`eadr.enabled=true, pgc.enabled=true`)
   - Row 4: `F02` — Full `EviGeo-SSL` (`EADR + PGC + DecGradProj`)
3. **Optional Isolated Backbone Upgrade (`Track-X`)**:
   - `X01`: `DINOv3-Base` (`patch_size=16, crop_size=800`) reported in a **separate backbone table** so algorithmic SSL contributions remain 100% isolated from encoder upgrades.
