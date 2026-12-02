# System & Mathematical Architecture: UniMatch V2 Research Framework (`EviGeo-SSL`)

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph DataLayer["1. Leakage-Firewalled Data & Split Layer (evigeo/data)"]
        SFull["Official Cityscapes Splits (1/16: 186 L + 2789 U)"]
        SPilot["Deterministic 10% Pilot Splits (SHA-256 Seed 2026: 19 L + 279 U)"]
        Audit["Dataset & Leakage Auditor (Zero Unlabeled GT Firewall)"]
        SafeDS["SafeSemiDataset + Worker-Seeded Transforms + Optional RelCutMix"]
        SFull --> Audit --> SafeDS
        SFull --> SPilot --> Audit
    end

    subgraph ModelLayer["2. Foundation Model & Decoder Layer (evigeo/models)"]
        Student["Student EviGeoDPT (DINOv2-B 86.6M + DPTHead 10.9M + Aux EviHead 0.08M)"]
        Teacher["EMA Teacher EviGeoDPT (gamma = min(1 - 1/(t+1), 0.996))"]
    end

    subgraph MethodLayer["3. Toggleable EviGeo-SSL Research Modules (evigeo/methods)"]
        EADR["Component 1: EADR (Dirichlet Vacuity + Bounded Class Gate + Dual-View JSD)"]
        PGC["Component 2: PGC (CutMix Seam Mask + Chromatic Edge Boost + Bounded Tail Focus)"]
        GradProj["Component 3: DecGradProj (0.2ms Terminal Classifier Cosine Conflict Damping)"]
    end

    subgraph EngineLayer["4. Single-A100 DDP-Equivalent Engine (evigeo/engine)"]
        Accum["Micro-Batch = 2 x GradAccum = 4 (Exact 8L + 8U Global Batch, 349 Steps/Epoch)"]
        AMP["BF16 Backbone/Decoder Compute + FP32 Loss/Evidence/OHEM Precision"]
        Ckpt["Atomic Checkpointer (latest, latest_backup, best_student, best_ema, final)"]
        Eval["GPU-Accelerated Sliding-Window Evaluator (500 Val: mIoU, Boundary IoU, Small-Obj IoU, ECE)"]
    end

    SafeDS --> Student
    SafeDS --> Teacher
    Teacher --> EADR
    Student --> EADR
    EADR --> PGC --> GradProj --> Accum
    Accum --> AMP --> Ckpt
    Student --> Eval
    Teacher --> Eval
```

---

## 2. Single-A100 80GB Adaptation & Mathematical Equivalence to 4-GPU DDP

The upstream UniMatch V2 Cityscapes baseline was trained on **4x NVIDIA A100 GPUs** with `per_gpu_batch_size = 2`. Naive single-GPU adaptations routinely fail to reproduce upstream results due to subtle batch-dependent operators. Our engine (`evigeo/engine/trainer.py`) explicitly preserves every mathematical invariant:

| Mechanism | Official 4x A100 DDP (`ngpus=4, bs=2`) | Naive 1x GPU (`bs=2, accum=1`) | Naive 1x GPU (`bs=8, accum=1`) | **Our 1x A100 Default (`bs=2, accum=4`, DDP-Equivalent)** |
|---|---|---|---|---|
| Global Labeled + Unlabeled Batch | `8 + 8` | `2 + 2` (**Broken: 4x smaller**) | `8 + 8` | **`8 + 8` (Exact match)** |
| Unlabeled Samples / Epoch (`1/16`) | `ceil(2789/4)*4 = 2792` $\rightarrow$ `349` steps | `1394` steps (**Broken: 4x steps**) | `348` steps | **`2792` $\rightarrow$ `349` steps (Exact match)** |
| Total Optimizer Steps (180 Epochs) | `62,820` | `250,920` (**Broken**) | `62,640` | **`62,820` (Exact match)** |
| CutMix `.flip(0)` Pair Pool Size | Pairs of `2` (`img[0] <-> img[1]`) | Pairs of `2` | Reversed `8`-tuple | **Pairs of `2` per micro-step (Exact match)** |
| OHEM `min_kept=200000` Ratio | `200k / 1.27M = 15.70%` | `15.70%` | `200k / 5.09M = 3.93%` (**Broken unless scaled**) | **`15.70%` per micro-step (Exact match; auto-scaled if `bs!=2`)** |
| Complementary Dropout Quota | `1` of `2` samples (`50%`) | `50%` (or `100%` if `bs=1`!) | `4` of `8` (`50%`) | **`50%` (`legacy_batch_quota` or `independent_bernoulli`)** |
| Batch Normalization Sync | **None** (`DINOv2` uses `LayerNorm`, `DPTHead` sets `use_bn=False`) | None | None | **Exact bitwise layer parity (0 BN layers)** |
| Peak VRAM (`DINOv2-B`, `798x798`) | ~24 GB / GPU (FP32) | ~24 GB | ~68 GB (FP32) / ~36 GB (BF16) | **~16 GB (BF16) / ~25 GB (FP32) on 80GB A100** |

### Gradient Accumulation Normalization Rules (`trainer.py`)
For accumulation window $A = 4$ (with explicit handling of any tail window $A_{\text{eff}} \le A$ if `drop_last=False`):
1. Every micro-step $a \in \{0, \dots, A_{\text{eff}}-1\}$ computes micro-loss $\ell^{(a)}$ and calls `(_loss / A_eff).backward()`, ensuring $\sum_{a=0}^{A_{\text{eff}}-1} \nabla (\ell^{(a)} / A_{\text{eff}}) = \frac{1}{A_{\text{eff}}} \sum_a \nabla \ell^{(a)}$ — **numerically identical** to `DistributedDataParallel`'s `all_reduce(AVG)` across 4 ranks!
2. `optimizer.step()`, `optimizer.zero_grad(set_to_none=True)`, polynomial LR update `lr * (1 - opt_step / total_opt_steps) ** 0.9`, and EMA teacher update `ema_ratio = min(1 - 1 / (opt_step + 1), 0.996)` execute **strictly once per completed accumulation window** (`opt_step`).

---

## 3. Data Flow & Tensor Shapes (`DINOv2-Base`, `crop_size = 798`, Micro-Batch $B_m = 2$)

1. **Inputs per Micro-Batch**:
   - Labeled: `img_x` $(2, 3, 798, 798)$, `mask_x` $(2, 798, 798) \in \{0..18, 255\}$
   - Unlabeled Weak: `img_u_w` $(2, 3, 798, 798)$
   - Unlabeled Strong: `img_u_s1`, `img_u_s2` $(2, 3, 798, 798)$, `ignore_mask` $(2, 798, 798)$, `cutmix_box1`, `cutmix_box2` $(2, 798, 798) \in \{0, 1\}$
2. **Teacher Forward (`torch.no_grad()`, BF16 compute $\rightarrow$ FP32 outputs)**:
   - `DINOv2-Base` intermediate blocks `[2, 5, 8, 11]` $\rightarrow$ 4 token tensors of shape $(2, 3249, 768)$ (`57 x 57 = 3249` patches).
   - `DPTHead.scratch` RefineNet fusion $\rightarrow$ penultimate `path_1` $(2, 128, 456, 456)$.
   - Primary logits `pred_u_w` upsampled to $(2, 19, 798, 798)$ (FP32).
   - If `eadr.enabled=True`: `evi_alpha_w` upsampled to $(2, 19, 798, 798)$ (FP32), yielding vacuity $u_{\text{vac}} \in (2, 798, 798)$.
3. **CutMix Application**:
   - Optional `RelCutMix` refines `cutmix_box1/2` using teacher reliability + non-road structure score (zero GT!).
   - Spatial swap `.flip(0)` applied identically to `img_u_s{1,2}`, `mask_u_w`, `conf_u_w`, `entropy_u_w`, `vacuity_u_w`, and `ignore_mask`.
4. **Student Forward (BF16 compute $\rightarrow$ FP32 losses)**:
   - Labeled stream: `pred_x`, `feat_x` = `model(img_x, return_features=True)`.
   - Supervised OHEM loss $\mathcal{L}_x = \text{SafeOHEM}(\text{pred}_x^{\text{fp32}}, \text{mask}_x)$ + optional auxiliary evidential loss $\mathcal{L}_{\text{evi}}(\text{sg}(\text{feat}_x), \text{mask}_x)$.
   - Unlabeled dual stream: `pred_u_s1, pred_u_s2 = model(cat(img_u_s1, img_u_s2), comp_drop=True).chunk(2)` $\rightarrow$ each $(2, 19, 798, 798)$.
5. **Reliability & Geometric Weighting (FP32)**:
   - **Baseline Mode (`method_variant: baseline`)**: Exact upstream binary mask `(conf >= 0.95) & (ignore != 255)` normalized by `(ignore != 255).sum()`.
   - **`EviGeo-SSL` Mode (`method_variant: evigeo`)**:
     - `EADR` computes dual-view aligned JSD $d_{\text{JS}}$, updates class confidence EMA $\boldsymbol{\mu}_t$, evaluates bounded class-adaptive + vacuity + agreement acceptance gate, and produces continuous reliability $w_{\text{rel}} \in [0, 1]$.
     - `PGC` applies CutMix seam attenuation $(1 - \alpha_{\text{seam}} S_{\text{seam}})$, chromatic-edge verified boundary boost $(1 + \lambda_{\text{bnd}} B_{\text{sem}} G_{\text{rgb}})$, and bounded tail multiplier $\psi_{\text{tail}}$, normalized to preserve exact mean unsupervised weight scale.
     - `DecGradProj` measures terminal `output_conv[2]` gradient cosine $\cos(\mathbf{g}_x, \mathbf{g}_u)$ and damps $\lambda_u^{\text{eff}}$ only upon conflict ($\cos < 0$).

---

## 4. Modular Configuration Switches (Clean Ablation Matrix)

Every research feature is independently controlled under `research:` in YAML configs, defaulting to **`False` (100% pure baseline)**:

```yaml
research:
  method_variant: baseline          # "baseline" | "evigeo"
  eadr:
    enabled: false                  # Component 1: Evidential-Agreement Distributional Reliability
    use_dirichlet_head: true        # Auxiliary FP32 Dirichlet concentration head (0 inference cost)
    use_dual_view_agreement: true   # Zero-cost JSD agreement from pred_u_s1 & pred_u_s2
    use_class_adaptive_thresh: true # Bounded saturation-aware per-class threshold [tau_min, tau_max]
  pgc:
    enabled: false                  # Component 2: Patch-Seam & Chromatic-Geometric Consistency
    cutmix_seam_suppress: true      # Attenuate 14x14 chimeric CutMix seam band
    chromatic_boundary_boost: true  # Boost teacher boundaries verified by clean RGB edges
    bounded_tail_focus: true        # Conservative [1.0, 1.5] rare-class pixel focus on reliable pixels
    reliability_cutmix: false       # Optional Candidate G: teacher-reliability guided CutMix
  grad_harmonizer:
    enabled: false                  # Component 3: Terminal-head cosine telemetry & conflict damping
    monitor_only: false             # If true, logs cos(g_x, g_u) without modifying baseline loss!
  temporal_anchor:
    enabled: false                  # Optional Candidate B: slow-EMA disagreement gate (off by default)
```

Notice `grad_harmonizer.monitor_only: true` can even be enabled on diagnostic baseline runs to **measure exact gradient conflict $\cos(\mathbf{g}_x, \mathbf{g}_u)$ without changing a single weight update**!
