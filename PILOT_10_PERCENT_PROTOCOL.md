# Stage 1 Experimental Protocol: 10% Cityscapes Training Subset Pilot

## 1. Purpose & Scope

Before committing `~30–40 GPU hours` per full-dataset 180-epoch run, Stage 1 screens baseline reproduction stability, computational overhead, pseudo-label calibration, and comparative improvement of `EviGeo-SSL` on a **deterministic, zero-leakage 10% subset** of Cityscapes `1/16`.

> **CRITICAL REPORTING RULE**: Pilot experiments (`19` labeled + `279` unlabeled images) are strictly labeled as **`10% Pilot`** in all logs and tables. Their absolute mIoU is **never** compared directly against full-dataset (`186` labeled + `2,789` unlabeled) literature numbers.

---

## 2. Deterministic 10% Pilot Subset Specification

Generated via `python tools/generate_pilot_split.py --split 1_16 --fraction 0.10 --seed 2026`:

| Split Property | Official Full `1/16` | Stage 1 `10% Pilot` (`splits/cityscapes_pilot10/1_16/`) |
|---|---:|---:|
| Labeled Training Images | `186` | **`19`** (`round(0.10 * 186)`) |
| Unlabeled Training Images | `2,789` | **`279`** (`round(0.10 * 2789)`) |
| Total Training Images | `2,975` | **`298`** |
| Labeled Ratio | `6.252%` | **`6.376%`** |
| Validation Set (`val.txt`) | `500` (Full) | **`500` (Full, Unreduced!)** |
| Sampling Algorithm | Official UniMatch V2 | City-stratified Hamilton quotas + `SHA-256("evigeo_pilot:2026:<path>")` |
| Unlabeled GT Leakage | None | **Zero** (`unlabeled.txt` stripped to single RGB path column) |
| Optimizer Steps / Epoch (`bs=2, accum=4`) | `349` | **`35`** (`ceil(279/4)*4 = 280` $\rightarrow$ `280 / 8 = 35` steps/epoch) |

---

## 3. Pilot Experiment Sequence

1. **`P00` — Official Pretrained Checkpoint Verification & Weakness Diagnostics**:
   - Config: `configs/experiments/p00_official_eval_base_1_16.yaml`
   - Evaluates official HuggingFace `DINOv2-Base` `1/16` checkpoint on all 500 `val` images.
   - Acceptance criterion: Reproduces `83.52%` (`best.pth` Epoch-152) or `83.60%` (Epoch-120 EMA) within `±0.15%` mIoU, confirming preprocessing, class mapping, and sliding-window correctness.
2. **Smoke & Throughput Gate (`03_run_tests_and_smoke.sh`)**:
   - Runs `pytest tests/ -v`, 20-step speed/VRAM benchmark, and 1-epoch -> 2-epoch interrupt/resume verification.
3. **`P01` — Matched 10% Baseline (`UniMatch V2` + `DINOv2-Base`)**:
   - Config: `configs/experiments/p01_pilot10_baseline_base_1_16.yaml`
   - Schedule: `schedule_epochs: 180`, paused cleanly at `stop_at_epoch: 60` (`2,100` optimizer steps; ~35–45 minutes training + validation on 1x A100-80GB; seamlessly resumable to `180` epochs if borderline!).
4. **`P02` — Matched 10% Cycle-1 Method (`EviGeo-SSL` v1 + `DINOv2-Base`, Preserved Historical Run)**:
   - Config: `configs/experiments/p02_pilot10_evigeo_base_1_16.yaml`
   - Measured A100 Result: `62.252%` Best EMA mIoU vs. `62.488%` `P01` Baseline (`Final EMA: 61.910%` vs `61.561%`), motivating the Cycle-2 structural redesign (`EviGeo-SSL v2`).
5. **`P06` — Matched 10% Cycle-2 Improved Method (`EviGeo-SSL v2` / `ProtoGeo-SSL` + `DINOv2-Base`)**:
   - Config: `configs/experiments/p06_pilot10_evigeo_v2_base_1_16.yaml`
   - Server Runner: `bash scripts/server/07_run_pilot10_v2.sh` (preserves `P01` and `P02` outputs on disk!)
   - Exact same `19` labeled + `279` unlabeled manifests, `seed: 2026`, initial `dinov2_base.pth`, `batch_size: 2, grad_accum_steps: 4`, `BF16` + `FP32` loss, and `60`-of-`180` epoch (`2,100` optimizer steps) budget.
6. **Optional Targeted Component Screening (`P03–P05` for v1; `P07–P09` for v2)**:
   - `P07`: Baseline + `DPR` + `MAB-Loss`
   - `P08`: `EviGeo-SSL v2` without `SGMix`
   - `P09`: `EviGeo-SSL v2` without `HR-FeatDistill`

---

## 4. Quantitative Go / No-Go Criteria for Proceeding to Stage 2 (100% Dataset)

Proceed to Stage 2 (`F01` and `F02`) **only** when all six gates are satisfied and reviewed:

1. **Numerical Stability**: Zero `NaN`/`Inf` losses or gradient explosions across all `P01` and `P02` iterations.
2. **Accuracy Gain**: `P02` (`EviGeo-SSL`) exceeds matched `P01` (`Baseline`) in Best EMA mIoU (target `>= +0.30%` on the 10% pilot) **and** reduces late-epoch EMA degradation (`Best EMA - Final EMA`).
3. **Safety-Critical & Tail Class Health**: Non-negative or improved mean IoU on Small/Thin autonomous driving classes (`pole, traffic light, traffic sign, person, rider, motorcycle, bicycle`) and Tail classes (`terrain, fence, wall, rider`), with no catastrophic single-class collapse (`> -2.0%` on well-represented classes).
4. **Calibration & Reliability**: Lower or comparable validation `ECE (%)` and healthy pseudo-label acceptance coverage (`60%–93%`, avoiding `0%` starvation or `99.9%` uncalibrated saturation).
5. **Computational Efficiency**: Training wall-clock step time overhead `<= +12%` (`target: +3% to +8%`), peak VRAM `< 40 GB` (comfortably within 80GB A100), and **`0%` inference overhead**.
6. **Diagnostic Iteration Loop (if `P02` fails Gate 2–4)**:
   - Inspect `metrics_iter.jsonl` (`mean_vacuity`, `recovered_pixel_ratio`, `head_grad_cos`) and `metrics_epoch.jsonl` (`ema_class_iou`).
   - Run `P03` (`EADR` only) and `P04` (`PGC` only) to isolate which component helped or over-regularized on the 19-image regime, refine cleanly, and re-verify on `10%` before touching `100%`.
