# Master Experimental Protocol & Scientific Fairness Charter

## 1. Fundamental Scientific Non-Negotiables

1. **Strict Semi-Supervised Annotation Firewall**:
   - In Cityscapes `1/16`, **only the 186 official labeled images** (`splits/cityscapes/1_16/labeled.txt`) may provide ground-truth semantic masks.
   - The **2,789 unlabeled training images** (`splits/cityscapes/1_16/unlabeled.txt`) are treated strictly as raw RGB inputs. Their ground-truth `gtFine` masks **never** participate in training, calibration, class-prior estimation, pilot subset sampling, pseudo-label filtering, or hyperparameter selection.
2. **Validation Set Isolation**:
   - All **500 official Cityscapes validation images** (`splits/cityscapes/val.txt`, resolution `2048 x 1024`) are used **unaltered** in both Stage 1 (10% pilot) and Stage 2 (100% official) comparative evaluations.
   - Hyperparameter tuning must not repeatedly overfit the 500-image validation split; both **Best-Checkpoint EMA mIoU** (matching upstream reporting convention) and **Final-Epoch EMA mIoU** are logged and reported side by side.
3. **Clean Initialization Boundary**:
   - Official HuggingFace UniMatch V2 checkpoints (`cityscapes_unimatch_v2_*`) are used **strictly** for `P00` evaluation verification and pre-training failure-mode diagnostics.
   - All comparative training runs (`P01`, `P02`, `P03–P05`, `F01`, `F02`) initialize exclusively from the **identical Meta DINOv2 pretrained encoder** (`dinov2_base.pth`) + freshly seeded `DPTHead` (`seed: 2026`).
   - Stage 2 (`100%`) runs **never** initialize from Stage 1 (`10%`) pilot checkpoints.

---

## 2. Matched Hyperparameter & Optimization Invariants

Every matched comparison (`P01` vs. `P02`, and `F01` vs. `F02`) shares identical core settings:

| Parameter | Primary Setting (`1x NVIDIA A100-SXM4-80GB`) | Upstream 4-GPU Reference | Equivalence Notes |
|---|---|---|---|
| Dataset | Cityscapes (`19` classes, `ignore_index=255`) | Identical | Verified `0` split overlap |
| Backbone | `DINOv2-Base` (`86.6M` encoder, `97.5M` total inference) | Identical | Patch size `14 x 14` |
| Crop Size | `798 x 798` (`57 x 57` tokens) | `798 x 798` | Exact match |
| Micro-Batch $\times$ Grad Accum | `2 x 4` (`8` labeled + `8` unlabeled global) | `2 x 4 GPUs` (`8 + 8`) | Exact micro-batch OHEM & CutMix parity |
| Optimizer Steps / Epoch (`1/16` Full) | `349` (`DDPEquivalentSampler` pads `2789 -> 2792`) | `349` | Exact integer step parity |
| Total Schedule Epochs | `180` (`62,820` optimizer steps on Full `1/16`) | `180` (`62,820` steps) | Exact match |
| Optimizer | `AdamW` ($\beta_1=0.9, \beta_2=0.999$, `wd=0.01`) | Identical | Exact match |
| Learning Rates | Encoder `5e-6`, Decoder `2e-4` (`lr_multi=40.0`), Poly `0.9` | Identical | Updated once per optimizer step |
| EMA Teacher Decay | $\gamma_t = \min(1 - \frac{1}{t+1}, 0.996)$ | Identical | Updated in FP32 per optimizer step |
| Supervised Criterion | `SafeProbOhemCrossEntropy2d` (`thresh=0.7, min_kept=200000`) | `ProbOhemCrossEntropy2d` | Exact `15.70%` hard-pixel ratio |
| Mixed Precision | `BF16` matmul/conv + `FP32` softmax/loss/OHEM/Dirichlet | `FP32` / `AMP` | `f01_..._fp32_ref.yaml` retained as fallback |
| Evaluation Protocol | Sliding window (`798 x 798`, stride `532`) on all `500` val images | Identical | Reports Student & EMA independently |

---

## 3. Four-Tier Distinction of Reported Metrics

In all tables and text (`RESULTS.md` and paper drafts), numbers are strictly categorized into four non-interchangeable tiers:

1. **Tier 1 — Published Reference**: Numbers printed in Table 2 of Yang et al., *IEEE TPAMI 2025* (e.g., `83.6%` for `DINOv2-Base` Cityscapes `1/16`, corresponding to `EMA: 83.60% @epoch-120` in the official log).
2. **Tier 2 — Official Checkpoint Evaluation (`P00`)**: Measured on our A100 server by running `tools/eval_checkpoint.py` on the official HuggingFace `.pth` file (noting `AUDIT-CRIT-02`: upstream `best.pth` saved Student peak at Epoch 152 = `83.52%` rather than Epoch 120 = `83.60%`).
3. **Tier 3 — Locally Reproduced Baseline (`P01` Pilot / `F01` Full)**: Independently trained from `dinov2_base.pth` on our single A100-80GB server using identical pipeline and seed.
4. **Tier 4 — Proposed `EviGeo-SSL` (`P02` Pilot / `F02` Full)**: Independently trained under the exact matched protocol of Tier 3.

---

## 4. Separation of Engineering Fixes vs. Scientific Contributions (Ablation Strategy)

To ensure reviewer-proof attribution, engineering fixes (`SafeOHEM`, `DDPEquivalentSampler`, `BF16+FP32`, dual-best checkpointing, worker seeding) are **already active inside the Tier 3 Baseline (`P01` and `F01`)**! Thus, every `0.01%` difference between `P01`/`F01` and `P02`/`F02` comes **100% from the scientific `EviGeo-SSL` modules**:

| Config File | `EADR` (Evidential + Dual Agreement) | `PGC` (Seam + Chromatic Boundary + Tail) | `DecGradProj` (Head Conflict Damping) | Purpose |
|---|:---:|:---:|:---:|---|
| `p01` / `f01` (Baseline) | Off | Off | Monitor-Only (`0` effect) | Pure UniMatch V2 baseline with identical engineering |
| `p03_ablation_eadr_only` | **On** | Off | Monitor-Only | Isolates distributional reliability & dual-view agreement |
| `p04_ablation_pgc_only` | Off | **On** | Monitor-Only | Isolates CutMix seam masking & chromatic boundary focus |
| `p05_ablation_eadr_pgc` | **On** | **On** | Monitor-Only | Combined reliability + geometry without gradient damping |
| `p02` / `f02` (`EviGeo-SSL`) | **On** | **On** | **On** | Complete proposed method |
| `x01_backbone_dinov3` | **On** | **On** | **On** | Separate Track-X backbone upgrade (`DINOv3-Base`, `crop=800`) |
