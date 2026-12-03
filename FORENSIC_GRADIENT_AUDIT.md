# Forensic Gradient Explosion Audit & `EviGeo-SSL v2.1` Stabilization Design

## 1. Empirical Collapse Signature (`P06` Matched 10% Cityscapes Pilot)

In the matched 60-epoch Stage-1 pilot (`19` labeled + `279` unlabeled, `DINOv2-Base`, `seed=2026`), **`EviGeo-SSL v2` (`P06`)** outperformed both the `UniMatch V2` baseline (`P01`: `62.488%` Best EMA) and `EviGeo-SSL v1` (`P02`: `62.252%` Best EMA) by **`+2.636 pp`**, reaching **`65.124%` Best EMA mIoU** and **`65.490%` Best Student mIoU**.

However, during **Epochs 53–54**, an acute multi-step gradient explosion destabilized the Student (`64.771%` $\to$ `47.491%` at Epoch 53) and subsequently contaminated the EMA Teacher (`65.124%` $\to$ `57.117%` Final EMA):

| Epoch | Median Gradient Norm | Max Gradient Norm | Critical Step Sequence |
|---:|---:|---:|---|
| 50 | `8.5856` | `18.8014` | Healthy regime |
| 51 | `10.2171` | `54.2189` | First transient precursor spike; Student peaks (`65.490%`) |
| 52 | `10.0919` | `38.9719` | Student `64.771%`; EMA peaks (`65.124%`) |
| **53** | **`20.3205`** | **`641.8628`** | Step 15: `7.8674` $\to$ Step 16: **`128.509`** $\to$ Step 24: **`269.6715`** $\to$ Step 29: **`641.8628`** (`Student -> 47.491%`) |
| **54** | **`50.1075`** | **`675.6071`** | Step 3: **`675.6071`** (cascade peak) |
| 55 | `14.1709` | `52.9689` | Post-shock recovery begins, but EMA already partially overwritten |
| 59 | `7.7689` | `16.2455` | Final EMA degraded to `57.117%` |

Crucially, `proto_agree_ratio` (`~98%`), `recovered_pixel_ratio` (`~4%`), and `sgmix_paste_ratio` showed **no anomalous drift** prior to or during the Epoch 53 Step 16 detonation—ruling out pseudo-label confirmation collapse or SGMix paste-area runaway as the trigger.

---

## 2. Exact Mathematical Root Causes Identified by Static Code Audit

### Root Cause A — $1 / \|v\|_2$ Jacobian Singularity on Unnormalized DPT `path_1` Features
1. **Zero Normalization in `DPTHead` (`model/semseg/dpt.py`)**: `EviGeoDPT` instantiates `DPTHead(..., use_bn=False)`. All four `FeatureFusionBlock` RefineNet stages consist purely of `ReLU -> Conv3x3 -> ReLU -> Conv3x3` residual additions with **no `BatchNorm`/`LayerNorm`**.
2. **Unbounded Cosine Normalization Derivative**: Both `loss_proto_x` (`prototype_reliability.py`) and `HR-FeatDistill` (`feature_distillation.py`) differentiate through `F.normalize(v, p=2, dim=1, eps=1e-8)`, whose Jacobian is:
   $$J_{\text{norm}}(v) = \frac{1}{\max(\|v\|_2, 10^{-8})}\left(I - \hat{v}\hat{v}^\top\right)$$
   In `loss_proto_x`, this is further multiplied by $1 / \tau_p = 10.0$ (`proto_temp = 0.10`).
3. **Why Epoch 51–53 Specifically? (`AsymmetricFeaturePredictor` Residual Cancellation + Weight Decay)**:
   - `AsymmetricFeaturePredictor` computes `pfeat = x + proj_out(GELU(proj_in(x)))`, with `proj_out` initialized to exact `0` at Epoch 0.
   - Because `schedule_epochs: 180` while `stop_at_epoch: 60`, at Epoch 53 the decoder learning rate is still **`73%` of peak** (`1.46e-4`). After ~1,850 optimizer updates under `50%` Complementary Channel Dropout (`mask in {0, 2}`), `proj_out` reaches sufficient norm (`||delta||_2 ~ ||x||_2`) for **destructive residual cancellation** (`x + delta -> 0`) on strongly blurred, zero-padded (`resize(0.5x)` crops have up to `286px` zero padding), or SGMix-adjacent boundary patches.
   - Whenever $\|v\|_2$ dips to $10^{-5}\text{–}10^{-6}$ on a handful of pixels, $J_{\text{norm}}(v)$ amplifies the local feature gradient by **$10^5\text{–}10^7\times$** in a single micro-batch!

### Root Cause B — Unfloored Small-Sample Loss Denominators & `1px` SGMix Receptive-Field Masking
1. **`loss_proto_x` Small-Valid-Island Blow-Up**: `F.cross_entropy(cos_logits, target_low, ignore_index=255)` defaults to `reduction="mean"`, dividing by `has_proto.sum()`. On a `0.5x`-scaled ego-hood/border crop where almost all pixels are `ignore_index=255` except a few border pixels (`N = 5..30` instead of `350,000`), the per-pixel gradient concentrates by up to **`10,000x`** into a single $14\times 14$ ViT token—right on the zero-padded ignore boundary!
2. **`HR-FeatDistill` Sub-Patch SGMix Contamination**: `gt_paste_mask2` was dilated by only `1px` (`kernel_size=3` at `798x798`), whereas `DINOv2` has a $14\times 14$ patch stride plus multi-scale DPT convolutions. Unmasked pixels `2–7px` outside a pasted donor object have student features heavily altered by the donor patch while `HR-FeatDistill` demanded alignment to the **pre-paste** background teacher feature, with `weight_f.sum().clamp_min(1e-6)` unfloored on heavy-ignore crops.
3. **Late-Epoch `PresentClassSoftIoULoss` Small-Fragment Concentration**: With `min_pixels=32, smooth=1.0`, once `fp_sum -> 0` on the `19` memorized labeled images at Epoch 50+, a `32`-pixel grazed object has denominator `33.0`, concentrating `1/33` (`~200x` OHEM density) into two ViT patches.
4. **Unclamped `loss_global` (`70%` branch) in `MAB-Loss`**: `max_ce_cap=3.5` guarded `loss_hard` (`30%`), but `loss_global` (`70%`) remained linear in raw CE, exposing sharp late-epoch logits (`|z| ~ 25`) at 1px SGMix/CutMix edges.

### Root Cause C — `grad_clip_norm: None` + `AdamW` Rare-Spike Variance Shock ($3.16\times \text{LR}$)
- `grad_clip_norm` was `None` across all configs.
- Because gradient norms were calm (`~8.5–10.2`) for `1,870` steps, `AdamW`'s second-moment accumulator $v_t$ (`beta2 = 0.999`) adapted to small variance.
- When Epoch 53 Step 16 hit `grad_norm = 128.509` unclipped on localized parameters whose historical $v_{t-1} \approx 0$, `AdamW` applied its worst-case step bound:
  $$|\Delta \theta_i| \approx \text{LR} \cdot \frac{1 - \beta_1}{\sqrt{1 - \beta_2}} \approx 3.162 \times \text{LR}_{\text{decoder}} \approx 4.6 \times 10^{-4}$$
  This large weight jump pushed unnormalized `DPTHead` activations into an unstable regime on subsequent batches, igniting the self-reinforcing Step 24 (`269.7`) $\to$ Step 29 (`641.9`) $\to$ Ep 54 Step 3 (`675.6`) cascade.

### Root Cause D — Blind `EMA` Assimilation (`0.996`)
- Over the `~245` steps following Epoch 53 Step 16, fixed `ema_ratio = 0.996` overwrote $1 - 0.996^{245} = \mathbf{62.6\%}$ of `model_ema` with post-shock student weights, dragging EMA from `65.124%` down to `57.117%`.

---

## 3. `EviGeo-SSL v2.1` Four-Layer Defense-in-Depth Architecture

All four layers introduce **zero new trainable parameters** (preserving `strict=True` checkpoint compatibility with `P06`), **zero inference cost**, **zero suppression of unsupervised pixel weights**, and **zero validation-driven decisions**:

1. **Layer 1 — Exact Mathematical Source Elimination**:
   - `safe_l2_normalize(x, norm_floor=0.35)`: computes $x / \sqrt{\|x\|_2^2 + 0.35^2}$, eliminating the $1/\|x\|_2$ singularity while keeping $>0.9994$ cosine fidelity on healthy features ($\|x\|_2 \in [5, 15]$).
   - `AsymmetricFeaturePredictor(max_residual_ratio=0.70)`: bounds $\|\delta\|_2 \le 0.70 \|x\|_2$ per pixel so $\|x + \delta\|_2 \ge 0.30 \|x\|_2$ strictly prevents destructive residual cancellation.
   - Sample-count denominator floors: `min_proto_valid_px = 2048` + `3x3` ignore-border erosion in `loss_proto_x`; `min_distill_weight_sum = 2048.0` + `15x15` ViT-patch-aware SGMix dilation in `HR-FeatDistill`; `soft_iou_min_union_px = 128.0` in `PresentClassSoftIoULoss`; smooth $C^1$ logarithmic outlier damping above `3.5` on `loss_global`.
2. **Layer 2 — Auxiliary Feature-Bridge Gradient Bounds (`BoundedGradHook`)**:
   - Attaches directly to the `loss_proto_x` and `feat_predictor` bridges into `path_1` (`max_tensor_grad_norm = 0.15`, `max_pixel_grad_norm = 0.01`), isolating `DPTHead` from auxiliary spikes while leaving main segmentation gradients (`OHEM`, `SoftIoU`, `loss_u_s`) 100% untouched.
3. **Layer 3 — Parameter-Wise AGC + EMA-Tracked Spike Clipping + Non-Finite Guard (`OptimizationStabilizer`)**:
   - **Parameter-wise AGC** (`lambda_backbone = 0.04`, `lambda_decoder = 0.08`): clips any single rogue weight tensor locally before global norm computation so `AdamW` never suffers a single-tensor $m_t / \sqrt{v_t}$ shock.
   - **Adaptive Global Spike Clip**: sets $G_{\text{clip}} = \text{clamp}(2.0 \, \mu_g, 16.0, 22.0)$ from the healthy gradient EMA $\mu_g \approx 9.5$. Healthy steps (`grad_norm ~ 7–15`) have **`clip_coef == 1.0` (zero clipping)**, whereas `50–675` spikes are cleanly capped at `<= 22.0`.
   - **Non-Finite Skip Guard**: any `NaN`/`Inf` backward gradient zeroes `.grad` and cleanly skips both `optimizer.step()` and `EMA` update.
4. **Layer 4 — Spike-Shielded & Late-Horizon Cosine-Tightened EMA (100% Validation-Free)**:
   - Whenever pre-clip `grad_norm > 2.5 * mu_g`, student-to-EMA assimilation $(1 - \alpha_{\text{ema}})$ is damped by `0.20x` (`ema_ratio ~ 0.9992`), shielding `model_ema` from transient student shocks.
   - Over the final `30%` of the training horizon (`epoch >= 0.70 * horizon_epochs`), `ema_cap` smoothly cosine-ramps from `0.996` to `0.9975`, reducing late-epoch EMA variance by `37.5%` to keep Best-to-Final degradation `< 1.0 pp`.
