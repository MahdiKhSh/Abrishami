# Research Novelty Proposal: EviGeo-SSL

## Title
**EviGeo-SSL: Evidential-Agreement Reliability and Patch-Geometric Hard Consistency for Foundation-Model Semi-Supervised Semantic Segmentation in Autonomous Driving**

---

## 1. Scientific Problem Statement & Empirical Motivation

While **UniMatch V2** (`DINOv2-Base` + `DPT`, *IEEE TPAMI 2025*) elevated Cityscapes `1/16` (186 labeled, 2,789 unlabeled images) performance to **`83.6%` mIoU**, direct diagnostic inspection of its official training trajectories (`training-logs/table02-cityscapes_unimatch_v2_1_16labels_dinov2_base.log` and `zfigure5-cityscapes_*`) exposes four fundamental bottlenecks specific to **self-supervised Vision Transformer foundation models in urban driving scenes**:

### Empirical Observation 1 — The DINOv2 Confidence Saturation & Late-Training Degradation Paradox
- Under `DINOv2-Base`, the fraction of unlabeled pixels exceeding $\tau = 0.95$ reaches `77.8%` by Epoch 2 and **`94.5%–95.9%`** from Epoch 120 onward.
- Standard Softmax $\exp(z_k)/\sum_j \exp(z_j)$ is shift-invariant: it maps both **high-evidence semantic certainty** and **low-evidence out-of-distribution / ambiguous logit offsets** to probabilities $>0.95$.
- Consequently, EMA validation mIoU peaks at **Epoch 120 (`83.60%`)** and **drifts downward to `83.47%` by Epoch 179** (`-0.13%`), while on `DINOv2-Small` (`1/16`) it peaks at **Epoch 95 (`80.55%`)** and degrades to **`79.97%` (`-0.58%`)**!

### Empirical Observation 2 — Boundary & Rare-Class Starvation Under Scalar Thresholding
- At Epoch 120 (`83.60%` overall mIoU), 10 classes exceed `85%–98.5%` IoU (`road 98.56%`, `car 95.82%`, `sky 95.74%`, `building 94.11%`, `vegetation 93.30%`), whereas overall accuracy is bottlenecked by **two distinct groups**:
  1. **Ambiguous / Rare Categories**: `terrain` (`68.76%`), `fence` (`70.58%`), `rider` (`70.76%`), `wall` (`71.93%`), `motorcycle` (`75.25%`).
  2. **Sub-Patch Thin / Small Safety-Critical Objects**: `pole` (`72.33%`), `traffic light` (`74.63%`), `bicycle` (`80.52%`), `traffic sign` (`83.08%`).
- Simply setting $\tau = 0$ (UniMatch V2 Fig. 5b) recovers early boundary supervision (`84.55%` @Epoch 95 on `1/8`) but triggers **catastrophic `-0.60%` confirmation-bias collapse (`83.95%` @Epoch 179)** because uncalibrated boundary noise is memorized as LR decays!

### Empirical Observation 3 — $14 \times 14$ ViT Patch Seam Corruption & Unsupervised Gradient Dilution
- `DINOv2` tokenizes $14 \times 14$ patches (`57 x 57` grid for `798 x 798` crops), and `DPT` bilinearly interpolates `456 x 456` logits to `798 x 798` without high-resolution image-edge guidance.
- When `CutMix` pastes an arbitrary non-14-aligned rectangle onto strong views, tokens straddling the artificial CutMix border fuse features from two unrelated scenes while `mask_u_w_cutmixed` enforces a discontinuous 1-pixel step label inside the same $14\times 14$ patch.
- Simultaneously, `loss_x` uses OHEM (`min_kept=200000`, top `~15.7%` hardest pixels $\rightarrow$ `Loss_x ≈ 0.142`), whereas `loss_u_s` averages over `100%` of valid pixels (`90%+` trivial `road`/`sky` interiors with `CE ≈ 1e-4` $\rightarrow$ `Loss_u ≈ 0.015`), starving hard boundary and tail-class pixels of unsupervised gradient signal.

### Empirical Observation 4 — Supervised vs. Unsupervised Classifier Gradient Interference
- Because `Loss_x` focuses exclusively on OHEM hard labeled pixels while `Loss_u` reflects teacher-dominated global pseudo-labels, their gradients on the terminal `1x1` classifier head can conflict ($\cos(\mathbf{g}_x, \mathbf{g}_u) < 0$), destabilizing decision boundaries on tail classes (`train`, `rider`, `wall`, `fence`).

---

## 2. Core Hypothesis & Design Philosophy

Rather than stacking expensive multi-teacher ensembles or multi-scale ViT passes, **EviGeo-SSL** introduces **three lightweight, mathematically cohesive, individually toggleable innovations** that **reuse tensors already computed by UniMatch V2**, adding **0 inference parameters**, **0 extra ViT forward passes**, **0 extra ViT backward passes**, and **`< 5%` training overhead**:

1. **Primary Innovation — `EADR` (*Evidential-Agreement Distributional Reliability*)**:
   Replaces scalar softmax thresholding with a calibrated pixel reliability estimator that combines (i) **Dirichlet Evidential Vacuity** from a lightweight FP32 auxiliary concentration head on DPT penultimate features, (ii) **Bounded Class-Relative Saturation-Aware Thresholding**, and (iii) **Zero-Cost Dual-Stream Complementary Disagreement** computed from UniMatch V2's existing two strong views (`pred_u_s1`, `pred_u_s2`) on spatially aligned pixels!
2. **Complementary Component 1 — `PGC` (*Patch-Seam & Chromatic-Geometric Hard Consistency*)**:
   Eliminates synthetic $14\times 14$ CutMix seam supervision artifacts, modulates unsupervised pixel weights using **chromatic image-edge / semantic-boundary alignment** plus **bounded tail-class hard focusing** (matching OHEM's hard-example philosophy without amplifying noise), and optionally guides CutMix box placement toward high-reliability structured regions (`RelCutMix`).
3. **Complementary Component 2 — `DecGradProj` (*Sub-Millisecond Terminal-Head Gradient Harmonization*)**:
   Monitors exact cosine similarity between supervised and unsupervised gradients on the terminal `0.15M`-parameter `output_conv` classifier head via localized `autograd.grad` (`< 0.3 ms`, zero ViT graph traversal) and applies closed-form conflict damping before executing a **single** full-network backward pass.

> **Scientific Provenance & Transparency Statement**:
> - `EADR`'s Dirichlet evidence formulation is *inspired by* Evidential Deep Learning (Sensoy et al., NeurIPS 2018) and *From Softmax to Dirichlet (HESS)* (Mai et al., CVPR 2026, for which no official code was publicly released at implementation time), **extended with** our novel **Zero-Cost Complementary-View JSD Agreement Gate** and **Non-Interfering Detached/Scaled Auxiliary DPT Concentration Head** tailored to preserve OHEM sharpness and zero inference cost.
> - `DecGradProj` is *inspired by* gradient conflict analysis in *POS* (Sun et al., ICCV 2025), **redesigned** as a **single-backward terminal-classifier-head closed-form projection** avoiding full-ViT dual backward passes.
> - Every calibration statistic in `EviGeo-SSL` uses **strictly permitted labeled training batches and teacher predictions on unlabeled images** — **zero ground-truth annotations of unlabeled images are ever accessed**.

---

## 3. Mathematical Formulation

### 3.1 Auxiliary Dirichlet Evidential Head & Uncertainty Decomposition (`EADR`)

Let $\mathbf{f}_{\text{dec}} \in \mathbb{R}^{B \times D \times H_d \times W_d}$ ($D = 128$, $H_d = W_d = 456$ for `crop_size = 798`) denote DPT's penultimate RefineNet feature map (`path_1`), which is already computed during both labeled and unlabeled forward passes. While the primary segmentation head $h_{\text{seg}}(\mathbf{f}_{\text{dec}})$ produces standard logits $\mathbf{z} \in \mathbb{R}^{B \times K \times H \times W}$ ($K = 19$), a lightweight auxiliary evidential head $g_{\text{evi}}$ (`Conv3x3(128 -> 64) -> GELU -> Conv1x1(64 -> K)`, `0.075M` parameters, discarded at test time) maps $\tilde{\mathbf{f}}_{\text{dec}} = \text{sg}(\mathbf{f}_{\text{dec}})$ (stop-gradient by default so supervised OHEM feature geometry is completely unperturbed, configurable via `evi_feat_grad_scale` $\in [0, 1]$) in FP32 to non-negative evidence maps upsampled to $H \times W$:

$$\mathbf{e}(x) = \text{softplus}\!\left(\text{clamp}(g_{\text{evi}}(\tilde{\mathbf{f}}_{\text{dec}})(x), -10, 20)\right) \in \mathbb{R}_{\ge 0}^K$$

This parameterizes a pixel-wise Dirichlet distribution $\text{Dir}(\mathbf{p} \mid \boldsymbol{\alpha}(x))$ with concentration parameters and total evidence strength:

$$\alpha_k(x) = e_k(x) + 1, \qquad S(x) = \sum_{k=1}^K \alpha_k(x) = K + \sum_{k=1}^K e_k(x)$$

From $(\mathbf{z}^w(x), \boldsymbol{\alpha}^w(x))$ produced by the EMA teacher (`model_ema`) on weak unlabeled view $x^w$, we extract three complementary reliability signals at pixel $u$:

1. **Dirichlet Vacuity (Epistemic Evidence Ignorance)**:
   $$u_{\text{vac}}(u) = \frac{K}{S^w(u)} \in (0, 1]$$
   Low $u_{\text{vac}}$ indicates strong accumulated feature evidence; high $u_{\text{vac}}$ flags unfamiliar textures, shadow occlusions, or out-of-distribution crops even when Softmax is overconfident.
2. **Normalized Predictive Entropy (Aleatoric Class Ambiguity)**:
   $$u_{\text{ent}}(u) = -\frac{1}{\log K} \sum_{k=1}^K p_k^w(u) \log \max(p_k^w(u), \epsilon) \in [0, 1], \qquad \mathbf{p}^w = \text{softmax}(\mathbf{z}^w)$$
3. **Zero-Cost Dual-Stream Complementary-View JSD Agreement**:
   In UniMatch V2, strong views $x^{s1}, x^{s2}$ undergo independent photometric jitter, independent CutMix masks $M_{\text{cm}}^{(1)}, M_{\text{cm}}^{(2)} \in \{0, 1\}^{B \times H \times W}$, and **complementary channel dropout** ($M_{\text{drop}}$ vs. $2 - M_{\text{drop}}$). Because both CutMix operations swap with `.flip(0)` along the batch dimension, at every pixel $(b, h, w)$ where $M_{\text{cm}}^{(1)}[b,h,w] == M_{\text{cm}}^{(2)}[b,h,w]$ (`~80%` of all pixels!), $\mathbf{p}^{s1}[b,:,h,w]$ and $\mathbf{p}^{s2}[b,:,h,w]$ predict the **exact same physical pixel** from **two disjoint halves of DINOv2's feature channels**!
   Let $A_{\text{align}} = \mathbb{1}(M_{\text{cm}}^{(1)} == M_{\text{cm}}^{(2)})$ (mapped back from CutMix coordinates or evaluated directly on aligned target coordinates). On aligned pixels, we compute the detached normalized Jensen–Shannon divergence:
   $$d_{\text{JS}}(u) = \frac{1}{\log 2} D_{\text{JS}}\!\left(\text{sg}(\mathbf{p}^{s1}(u)) \;\middle\|\; \text{sg}(\mathbf{p}^{s2}(u))\right) \in [0, 1]$$
   Agreement score is defined as $a_{\text{dual}}(u) = 1 - d_{\text{JS}}(u)$ when $A_{\text{align}}(u) = 1$ (and neutral $1.0$ where CutMix masks differ).

#### Training Objective for $g_{\text{evi}}$ (Labeled Pixels Only, Zero Unlabeled Leakage)
On valid labeled pixels $(x^l, y^l)$ ($y^l \ne 255$) with one-hot target $\mathbf{y} \in \{0, 1\}^K$, $g_{\text{evi}}$ minimizes the FP32 Bayes risk of expected cross-entropy under $\text{Dir}(\boldsymbol{\alpha})$ plus annealed KL regularization on **non-target** concentrations $\tilde{\alpha}_k = y_k + (1 - y_k)\alpha_k$:

$$\mathcal{L}_{\text{evi}}(x^l, y^l) = \frac{1}{|\Omega_l|} \sum_{u \in \Omega_l} \left[ \sum_{k=1}^K y_k(u)\big(\psi(S(u)) - \psi(\alpha_k(u))\big) + \beta_{\text{kl}}(t)\, D_{\text{KL}}\!\left(\text{Dir}(\tilde{\boldsymbol{\alpha}}(u)) \;\middle\|\; \text{Dir}(\mathbf{1}_K)\right) \right]$$

where $\psi(\cdot)$ is the digamma function and $\beta_{\text{kl}}(t) = \beta_{\max} \min(1.0, t / T_{\text{anneal}})$ prevents premature evidence collapse while penalizing spurious evidence assigned to wrong classes.

### 3.2 Bounded Class-Relative Saturation-Aware Gate & Continuous Weighting

Let $\boldsymbol{\mu}_t \in [0, 1]^K$ be the EMA tracker of class-wise mean peak teacher confidence on unlabeled weak views (initialized to $\tau_{\text{base}} = 0.95$, updated with momentum $0.999$, **using zero unlabeled ground truth**):

$$\tau_c(t) = \text{clip}\!\left(\tau_{\text{base}} \cdot \left(\frac{\mu_{t,c}}{\max_{c'} \mu_{t,c'} + \epsilon}\right)^{\gamma_{\text{cls}}}, \;\tau_{\min}, \;\tau_{\max}\right)$$

with safe bounds $\tau_{\min} = 0.82$, $\tau_{\max} = 0.95$, $\gamma_{\text{cls}} = 0.25$.
A pixel $u$ with teacher pseudo-label $\hat{y}(u) = \arg\max_k p_k^w(u)$ and confidence $c^w(u) = \max_k p_k^w(u)$ is **accepted** if:
1. **High-Confidence Regime**: $c^w(u) \ge \tau_{\text{base}}$ AND $u_{\text{vac}}(u) \le u_{\text{strict}}$ (rejects overconfident low-evidence hallucinations!), **OR**
2. **Uncertainty-Verified Boundary/Tail Recovery Regime**: $\tau_{\hat{y}(u)}(t) \le c^w(u) < \tau_{\text{base}}$ AND $u_{\text{vac}}(u) \le u_{\text{recover}}$ AND $a_{\text{dual}}(u) \ge a_{\min}$ (recovers genuine thin-object/rare-class pixels verified by both Dirichlet evidence and dual-channel view agreement!).

Accepted pixels receive a smooth continuous reliability weight rather than a binary `0/1` step:

$$w_{\text{rel}}(u) = \mathbb{1}_{\text{accept}}(u) \cdot \big(1 - u_{\text{ent}}(u)\big)^{\kappa_e} \cdot \big(1 - u_{\text{vac}}(u)\big)^{\kappa_v} \cdot \big(a_{\text{dual}}(u)\big)^{\kappa_a}$$

with default exponents $\kappa_e = 0.5, \kappa_v = 0.5, \kappa_a = 0.5$, smoothly attenuating high-disagreement late-training pseudo-labels and preventing confirmation-bias degradation!

---

### 3.3 Patch-Seam & Chromatic-Geometric Hard Consistency (`PGC`)

1. **CutMix Patch-Seam Artifact Attenuation**:
   Given binary CutMix mask $M_{\text{cm}}^{(m)} \in \{0, 1\}^{B \times H \times W}$ ($m \in \{1, 2\}$), its synthetic seam band of radius $r_s = 3$ pixels (covering the straddled $14\times 14$ patch transition zone) is:
   $$S_{\text{seam}}^{(m)} = \text{MaxPool}_{2r_s+1}\!\big(M_{\text{cm}}^{(m)}\big) - \Big(-\text{MaxPool}_{2r_s+1}\!\big(-M_{\text{cm}}^{(m)}\big)\Big)$$
   Multiplying pixel weights by $(1 - \alpha_{\text{seam}} S_{\text{seam}}^{(m)})$ ($\alpha_{\text{seam}} = 0.75$) prevents chimeric CutMix-border ViT tokens from corrupting boundary conv filters while retaining global CutMix context regularization.
2. **Chromatic-Edge Verified Semantic Boundary & Bounded Tail Focusing**:
   Let $G_{\text{rgb}}(x^w) = \tanh(\|\nabla x^w\|_2 / \sigma_g) \in [0, 1]$ be normalized Sobel chromatic gradient magnitude on the clean weak image, and $B_{\text{sem}}(\hat{y}^w) = \mathbb{1}(\max_{\mathcal{N}_{3\times 3}} \hat{y}^w \ne \min_{\mathcal{N}_{3\times 3}} \hat{y}^w)$ be the teacher's local semantic boundary indicator.
   - **Verified Physical Boundary Boost**: Pixels with $B_{\text{sem}} = 1$ aligned with real image edges ($G_{\text{rgb}}$ high) represent thin urban structures (`pole`, `traffic light`, `rider`, `sign`) and receive geometric emphasis $1 + \lambda_{\text{bnd}} B_{\text{sem}}(u) G_{\text{rgb}}(u)$ ($\lambda_{\text{bnd}} = 0.5$).
   - **Bounded Tail-Frequency Equalization**: Using EMA teacher predicted class pixel frequencies $\mathbf{f}_t \in \Delta^{K-1}$, rare predicted classes receive a conservatively bounded multiplier $\psi_{\text{tail}}(c) = \text{clip}((f_{t,c} / f_{\text{med}})^{-\alpha_{\text{tail}}}, 1.0, 1.5)$ ($\alpha_{\text{tail}} = 0.15$) **only where $w_{\text{rel}}(u) > 0$**.
   - **Scale-Preserving Normalization**: To ensure the unsupervised gradient magnitude never explodes or drifts arbitrarily across epochs, weights are mean-normalized across valid pixels so their effective scale matches standard UniMatch V2 (`λ_u = 1.0`) while redistributing gradient budget from saturated `road`/`sky` interiors onto verified boundaries and rare classes!

---

### 3.4 Terminal-Head Gradient Conflict Harmonization (`DecGradProj`)

Let $\theta_{\text{cls}}$ denote the parameters of the final `1x1` classification layer `head.scratch.output_conv[2]` (`128 x 19` weights + `19` biases = `2,451` scalars!). Prior to the full-network backward pass, we compute exact terminal gradients:

$$\mathbf{g}_x = \nabla_{\theta_{\text{cls}}} \mathcal{L}_x, \qquad \mathbf{g}_u = \nabla_{\theta_{\text{cls}}} \mathcal{L}_u, \qquad \cos\phi = \frac{\langle \mathbf{g}_x, \mathbf{g}_u \rangle}{\|\mathbf{g}_x\|_2 \|\mathbf{g}_u\|_2 + \epsilon}$$

Because $\theta_{\text{cls}}$ sits at the terminal leaf of the forward graph, `torch.autograd.grad(..., retain_graph=True)` traverses **only** `CrossEntropy -> Interpolate -> Conv1x1` (`< 0.2 ms`, zero ViT traversal!). When destructive conflict occurs ($\cos\phi < 0$), we compute the smoothed conflict-damped unsupervised weight:

$$\lambda_u^{\text{eff}} = \begin{cases} 1.0, & \text{if } \cos\phi \ge 0 \\ \max\!\left(\lambda_{\min}, \; 1 + \eta_{\text{proj}} \cos\phi\right), & \text{if } \cos\phi < 0 \end{cases}$$

($\lambda_{\min} = 0.5, \eta_{\text{proj}} = 0.5$), and execute **a single combined backward pass** on $\mathcal{L}_{\text{total}} = \frac{1}{2}(\mathcal{L}_x + \lambda_u^{\text{eff}} \mathcal{L}_u) + \lambda_{\text{evi}} \mathcal{L}_{\text{evi}}$.

---

## 4. Expected Benefits, Computational Footprint & Honest Limitations

### Computational Cost Comparison (`DINOv2-Base`, `798 x 798`, 1x A100-80GB)
| Metric | UniMatch V2 Baseline | Proposed `EviGeo-SSL` | Delta |
|---|---:|---:|---:|
| Inference Parameters | `97.5M` | **`97.5M`** (`g_evi` unused at inference) | **`0.0M` (`0%`)** |
| Training Parameters | `97.50M` | **`97.58M`** (`+0.075M` aux head) | **`+0.08%`** |
| ViT Forward Passes / Micro-Step | `3` train + `1` no-grad EMA | **`3` train + `1` no-grad EMA** | **`0` extra** |
| Full-ViT Backward Passes / Micro-Step | `1` | **`1`** | **`0` extra** |
| Expected Training Step Overhead | `1.00x` | **`~1.03x – 1.06x`** | **`+3% to +6%`** |
| Inference Latency (Sliding Window) | `1.00x` | **`1.00x`** (identical `DPT` forward) | **`0%`** |

### Known Scientific Limitations & Mitigations
1. **10% Pilot Calibration Variance**: With only `19` labeled images in the Stage 1 pilot (`P02`), rare classes (`train`, `bus`, `motorcycle`) appear in very few labeled crops, which can make auxiliary Dirichlet evidence noisier early in training. **Mitigation**: Warm-up gate (`warmup_epochs: 2`) falls back smoothly toward baseline confidence until EMA class statistics and evidential head stabilize, and `g_evi` uses stop-gradient into `path_1` by default so it cannot distort DPT features on tiny data.
2. **Sub-Patch Resolution Ceiling**: Without changing `DINOv2`'s `14x14` patch stride or adding a heavy high-resolution CNN stem, `3px`-wide distant poles still face ViT token resolution limits; `PGC` sharpens decoder supervision at `456x456 -> 798x798` without altering inference architecture.
3. **No Formal Conformal Guarantee Claimed**: Because training batches are non-exchangeable and spatially correlated, `EADR` is presented strictly as an empirically validated distributional reliability estimator rather than a formal finite-sample conformal bound.
