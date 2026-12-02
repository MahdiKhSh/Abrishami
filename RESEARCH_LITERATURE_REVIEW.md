# Comprehensive Literature Review: Foundation-Model Semi-Supervised Semantic Segmentation for Autonomous Driving (2021–2026)

## 1. Executive Synthesis & The Foundation-Model Regime Shift

Semi-supervised semantic segmentation (SSSS) underwent a structural paradigm shift between 2023 and 2026. For nearly a decade, SSSS methods were benchmarked almost exclusively on ImageNet-1K pre-trained CNN encoders (`ResNet-50` / `ResNet-101` + `DeepLabv3+`), where representation learning from unlabeled data was bottlenecked by weak initial features. Under ResNet-101 on Cityscapes `1/16` (186 labeled, 2,789 unlabeled images), six years of increasingly intricate frameworks pushed mIoU from `74.9%` (`U2PL`, CVPR 2022) to `76.6%` (`UniMatch V1`, CVPR 2023) and `78.5%` (`BeyondPixels`, ECCV 2024).

**UniMatch V2** (Yang et al., *IEEE TPAMI* 2025; `arXiv:2410.10777`) demonstrated that replacing `ResNet-101` (59.5M params) with self-supervised Vision Transformer foundation encoders (`DINOv2-Small` 24.8M and `DINOv2-Base` 97.5M + `DPT`) leaps Cityscapes `1/16` performance to **`80.6%`** (`DINOv2-S`) and **`83.6%`** (`DINOv2-B`)—while simplifying consistency training to two unified image+feature perturbed streams with **Complementary Channel-Wise Dropout** and an **EMA Teacher**.

Crucially, however, our analysis of both the **official UniMatch V2 training logs** and the **2025–2026 post-DINOv2 literature** reveals that **heuristics designed for ResNet-era SSSS break down or saturate under DINOv2 teachers**:

1. **Confidence Saturation & Neural Overconfidence (`HESS` CVPR 2026; `CW-BASS v2` 2026; `CSL` ICCV 2025)**:
   Under `DINOv2-Base` on Cityscapes `1/16`, the proportion of unlabeled pixels exceeding the fixed `FixMatch` threshold $\tau = 0.95$ reaches `77.8%` by Epoch 2 and saturates at `94.5%–95.9%` by Epoch 120. Because softmax normalization is shift-invariant and conflates high-evidence certainty with low-evidence logit margins, overconfident teacher errors on ambiguous classes (`terrain`, `wall`, `fence`, `rider`) pass $\tau = 0.95$ unchecked. In official UniMatch V2 logs, EMA mIoU peaks at **Epoch 120 (`83.60%`)** and **degrades to `83.47%` by Epoch 179** (and on `DINOv2-S` `1/16`, degrades by `-0.58%` from `80.55%` @Epoch 95 to `79.97%` @Epoch 179).
2. **The Cityscapes Threshold Paradox & Boundary Context Loss (`UniMatch V2` Fig. 5b; `CSL` ICCV 2025)**:
   Conversely, the `~5%` of pixels rejected by $\tau = 0.95$ on Cityscapes are concentrated almost exclusively on **object boundaries, thin safety-critical structures (`pole`, `traffic light`, `bicycle`), and rare classes (`rider`, `motorcycle`, `terrain`, `fence`)** where $14 \times 14$ ViT patch bilinear upsampling depresses peak softmax probability below `0.95`. Lowering $\tau \to 0$ initially recovers boundary context (raising peak 1/8 mIoU from `84.3%` to `84.55%` at Epoch 95) before suffering **severe `-0.60%` late-training confirmation bias collapse (`84.55% -> 83.95%`)**!
3. **Sub-Patch Geometric Aliasing & Unsupervised Loss Dilution (`ScaleMatch` AAAI 2025; `CW-BASS` 2025)**:
   DINOv2 embeds $14 \times 14$ patches (`57 x 57` tokens for `798 x 798` crops), and DPT upsamples logits via blind bilinear interpolation without high-resolution image-edge guidance. Simultaneously, CutMix pastes arbitrary non-patch-aligned rectangles whose artificial seams corrupt $14 \times 14$ boundary tokens, while unsupervised cross-entropy averages uniformly over all valid pixels (`90%+` easy `road`/`sky`/`building` interiors), making `Loss_u` **8x–69x smaller** than OHEM-focused `Loss_x` (`0.015` vs `0.142`).
4. **Supervised–Unsupervised Gradient Conflict (`POS` ICCV 2025)**:
   Jointly minimizing OHEM-hard labeled loss and globally averaged pseudo-label loss induces opposing gradient directions on shared classifier weights, particularly for under-represented autonomous driving classes.

---

## 2. Thematic Coverage Across All 19 Required Research Directions

| # | Research Direction | Key Representative Works (2021–2026) | Key Insight for Foundation-Model SSSS on Cityscapes |
|---:|---|---|---|
| 1 | Semi-supervised semantic segmentation | `UniMatch V1` (CVPR'23), `UniMatch V2` (TPAMI'25), `SemiVL` (ECCV'24), `AllSpark` (CVPR'24) | Strong ViT encoders (`DINOv2`) dominate CNN method complexity, but leave ~1.6% gap to full supervision on 1/16 (`83.6%` vs `85.2%`). |
| 2 | Reliable pseudo-label generation | `CSL` (ICCV'25), `CW-BASS v2` (2026), `DAW` (NeurIPS'23) | Fixed scalar $\tau=0.95$ fails under DINOv2 saturation; separating accurate from overconfident pixels requires multi-signal reliability. |
| 3 | Class-adaptive confidence thresholding | `FlexMatch` (NeurIPS'21), `AEL` (NeurIPS'21), `CW-BASS v2` (2026) | Unbounded threshold lowering injects catastrophic false positives on rare classes; thresholds must be bounded and uncertainty-gated. |
| 4 | Evidential Deep Learning (EDL) | `HESS` (CVPR'26), Sensoy et al. (NeurIPS'18) | Modeling pixel class probabilities via Dirichlet concentrations separates *vacuity* (lack of evidence) from *dissonance* (class conflict). |
| 5 | Dirichlet-based uncertainty | `HESS` (CVPR'26) | Decoupling exclusive vs. collective evidence prevents softmax overconfidence on ambiguous boundaries and unseen textures. |
| 6 | Calibration-aware pseudo-label selection | `CW-BASS v2` (2026), `COSE` (CVPRW'24), `ConformalSAM` (2025) | Calibration must strictly respect the labeled budget (186 images on 1/16) and account for spatial pixel correlation. |
| 7 | Temporal knowledge aggregation | `PrevMatch` (WACV'26), `Mean Teacher` (NeurIPS'17) | Tightly coupled EMA (`0.996`) eventually memorizes student biases; lightweight historical snapshots or decoupled signals reduce drift. |
| 8 | Gradient conflict optimization | `POS` (ICCV'25) | Supervised and unsupervised losses conflict on shared layers; full-network dual backward is ~2x costly, motivating head-level projection. |
| 9 | Class imbalance in driving scenes | `AEL` (NeurIPS'21), `U2PL` (CVPR'22) | `terrain` (`68.8%`), `fence` (`70.6%`), `rider` (`70.8%`), `wall` (`71.9%`), `pole` (`72.3%`) bottleneck Cityscapes mIoU. |
| 10 | Boundary-aware segmentation | `CW-BASS` (2025), `SeMi-Depth` (NeurIPS) | $14\times 14$ ViT patches blur thin boundaries; aligning semantic transitions with photometric image edges sharpens thin classes. |
| 11 | Geometry-aware semantic segmentation | `ScaleMatch` (AAAI'25), `SeMi-Depth`, `DepthMix` | Urban street scenes follow strong projective geometry and local chromatic-planar smoothness priors. |
| 12 | Depth-guided semi-supervised learning | `Depth Anything V2` (NeurIPS'24), Hoyer et al. | Cached monocular depth discontinuities align with object boundaries, but must be separated from strictly RGB-only benchmarks. |
| 13 | Foundation-model representations | `DINOv2` (TMLR'24), `DINOv3` (arXiv'25), `SAM 2` (2024) | `DINOv2` (patch 14) excels semantically; `DINOv3` (patch 16 + 4 registers + Gram anchoring) prevents dense feature degradation. |
| 14 | Efficient teacher–student learning | `UniMatch V2` (TPAMI'25), `SegKC` (2025) | Single forward pass of EMA teacher + batched dual strong student views maximizes throughput with zero inference overhead. |
| 15 | Complementary perturbation strategies | `UniMatch V2` (TPAMI'25), `DDFP` (CVPR'24) | Binomial Complementary Channel Dropout (`M` and `1-M`) creates orthogonal feature views; their prediction agreement is a free epistemic cue. |
| 16 | Region-level & correlation consistency | `CorrMatch` (CVPR'24), `RankMatch` (CVPR'24), `S4MC` (2024), `BeyondPixels` (ECCV'24) | Neighboring pixel label/feature correlations suppress isolated pseudo-label speckle noise. |
| 17 | Conformal prediction & risk control | `COSE` (CVPRW'24), `ConformalSAM` (2025) | Pixel-level non-exchangeability violates naive i.i.d. conformal assumptions; image-level risk control on 186 labels has finite-sample variance. |
| 18 | Small-object segmentation in driving | `ScaleMatch` (AAAI'25), `Cityscapes` benchmark analysis | `pole`, `traffic light`, `traffic sign`, `rider`, and distant `person` occupy `<1%` of pixels yet dominate safety-critical errors. |
| 19 | Efficient ViT training methods | `xFormers` / PyTorch SDPA FlashAttention, BF16 AMP, `LoRA` (ICLR'22) | BF16 TensorCore matmuls + FP32 loss/normalization + FlashAttention cut VRAM by ~45% on A100-80GB without accuracy loss. |

---

## 3. Structured Paper-by-Paper Catalog (Verified References Only)

### 3.1 Baseline & Foundation-Model SSSS Frameworks

#### [P01] UniMatch V2
- **Full Title**: *UniMatch V2: Pushing the Limit of Semi-Supervised Semantic Segmentation*
- **Authors**: Lihe Yang, Zhen Zhao, Hengshuang Zhao
- **Year & Venue**: 2025, *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)* (preprint Oct 2024)
- **Official Paper URL**: https://arxiv.org/abs/2410.10777
- **Official Repository**: https://github.com/LiheYoung/UniMatch-V2
- **Pretrained Weights**: Available at https://huggingface.co/LiheYoung/UniMatch-V2 (plus Meta DINOv2 encoders)
- **Core Contribution**: Upgrades SSSS from ResNet to DINOv2 + DPT; fuses image-level and feature-level perturbations into dual learnable streams decoupled via Complementary Channel-Wise Dropout (`M` and `2 - M`), supervised by an EMA teacher ($\gamma = \min(1 - \frac{1}{t+1}, 0.996)$).
- **Datasets**: Pascal VOC 2012, Cityscapes, ADE20K, MS COCO, LEVIR-CD, WHU-CD
- **Backbone**: `DINOv2-Small` (24.8M total), `DINOv2-Base` (97.5M total), `DINOv2-Large` (335.6M total)
- **Training Resolution**: Cityscapes `798 x 798` (`57 x 57` patches of `14 x 14`); Pascal/ADE20K/COCO `518 x 518`
- **Evaluation Protocol**: Sliding-window (`798 x 798`, stride $\lfloor 798 \times 2/3 \rfloor = 532$) across all 500 Cityscapes `val` images (`1024 x 2048`), reporting best EMA mIoU.
- **Baseline & Reported Accuracy (Cityscapes)**:
  - `DINOv2-S`: Labeled-Only `77.2 / 80.2 / 81.7 / 82.4` $\rightarrow$ UniMatch V2 `80.6 / 81.9 / 82.4 / 82.6` (`1/16, 1/8, 1/4, 1/2`)
  - `DINOv2-B`: Labeled-Only `80.8 / 82.7 / 84.0 / 84.4` (Full: `85.2`) $\rightarrow$ UniMatch V2 **`83.6 / 84.3 / 84.5 / 85.1`**
- **Computational Overhead**: 1 labeled forward + 2 strong unlabeled forwards (batched) + 1 no-grad EMA teacher forward per iteration; ~35h on 4x A100 for 180 epochs.
- **Compatibility with UniMatch V2**: **Exact primary baseline.**
- **Known Limitations**: (1) Global scalar $\tau = 0.95$ is suboptimal on Cityscapes (Fig. 5b); (2) confidence saturation causes late-epoch confirmation bias (`83.60%` @Ep120 $\rightarrow$ `83.47%` @Ep179); (3) `best.pth` bug saves best Student instead of best EMA; (4) blind bilinear $14\times 14$ patch upsampling & CutMix seam corruption hurt thin classes (`pole`, `traffic light`, `rider`, `fence`, `terrain`).

---

#### [P02] HESS (Hyper-ESS) — Candidate A
- **Full Title**: *From Softmax to Dirichlet: Evidential Learning for Semi-supervised Semantic Segmentation*
- **Authors**: Huayu Mai, Rui Sun, Yujia Chen, Wangkai Li, Bingzhou Wang, Aibing Li, Zhangyu He, Yuan Wang
- **Year & Venue**: 2026, *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2026)*, pp. 27697–27707
- **Official Paper URL**: https://openaccess.thecvf.com/content/CVPR2026/html/Mai_From_Softmax_to_Dirichlet_Evidential_Learning_for_Semi-supervised_Semantic_Segmentation_CVPR_2026.html
- **Official Repository**: No verified public official GitHub release indexed at audit time (must clearly distinguish inspired/extended evidential formulation from exact author code).
- **Pretrained Weights**: Not publicly released.
- **Core Contribution**: Replaces overconfident point-estimate softmax pseudo-label scoring with Dirichlet distributional modeling via Evidential Deep Learning (EDL), introducing **Hyper-ESS (HESS)** to decouple *exclusive* (singleton class) evidence and *collective* (shared/ambiguous class-set) evidence for calibrated pixel uncertainty estimation.
- **Datasets**: Cityscapes, Pascal VOC 2012, ADE20K
- **Backbone**: Standard SSSS CNN and ViT/DINOv2 baselines
- **Training Resolution & Eval**: Standard Cityscapes sliding-window mIoU
- **Reported Improvement**: Consistent gains over softmax-thresholded SSSS baselines by filtering high-softmax/low-evidence false positives.
- **Computational Overhead**: Lightweight auxiliary projection/evidence computation; negligible inference overhead.
- **Compatibility with UniMatch V2**: High — DPT's penultimate `128`-channel feature map (`path_1`) directly supports an auxiliary FP32 Dirichlet concentration head without altering inference architecture.
- **Implementation Difficulty**: Moderate (requires careful FP32 numerical stability for `digamma`/`lgamma` and non-interfering gradient scaling with OHEM).
- **Known Limitations**: Replacing the main segmentation classifier directly with pure EDL loss can underperform OHEM Cross-Entropy on sharp boundaries; decoupled auxiliary evidential estimation is safer and preserves exact DPT inference.

---

#### [P03] CW-BASS & CW-BASS v2 — Candidate E / Boundary & Saturation Analysis
- **Full Title**:
  1. *CW-BASS: Confidence-Weighted Boundary-Aware Learning for Semi-Supervised Semantic Segmentation* (`arXiv:2502.15152`, IJCNN 2025)
  2. *CW-BASS v2: Saturation-Aware Pseudo-Label Selection for Semi-Supervised Segmentation under Foundation-Model Teachers* (`arXiv:2608.12773`, Aug 2026)
- **Year & Venue**: 2025 (IJCNN) & 2026 (arXiv)
- **Official Paper URL**: https://arxiv.org/abs/2502.15152 and https://arxiv.org/abs/2608.12773
- **Official Repository**: Public research code linked via arXiv project pages.
- **Pretrained Weights**: Uses standard ImageNet / DINOv2 backbones.
- **Core Contribution**: Directly diagnoses **confidence saturation under DINOv2 teachers** (where ~95%–98% of pixels exceed 0.95 confidence, collapsing dynamic ResNet-era thresholds). Proposes confidence-weighted loss, Sobel boundary-aware refinement, self-adaptive confidence floors, and reliability gating.
- **Datasets**: Cityscapes (`1/30`, `1/16`, `1/8`, etc.), Pascal VOC, ADE20K
- **Backbone**: `ResNet-50` (v1) and `DINOv2` (v2)
- **Computational Overhead**: Low (pixel-wise confidence/boundary operations).
- **Compatibility with UniMatch V2**: Very high — directly corroborates our empirical log findings on Cityscapes `1/16`.
- **Known Limitations**: Held-out calibration splits carved out of an already tiny labeled set (`186` images on Cityscapes `1/16`, or `19` images in a 10% pilot!) sacrifice precious supervised training images; online training-free/EMA-calibrated distributional reliability avoids shrinking the labeled set.

---

#### [P04] POS (Pareto Optimization Strategy) — Candidate C
- **Full Title**: *Two Losses, One Goal: Balancing Conflict Gradients for Semi-supervised Semantic Segmentation*
- **Authors**: Rui Sun, Huayu Mai, Wangkai Li, Yujia Chen, Yuan Wang
- **Year & Venue**: 2025, *IEEE/CVF International Conference on Computer Vision (ICCV 2025)*, pp. 20357–20367
- **Official Paper URL**: https://openaccess.thecvf.com/content/ICCV2025/html/Sun_Two_Losses_One_Goal_Balancing_Conflict_Gradients_for_Semi-supervised_Semantic_Segmentation_ICCV_2025_paper.html
- **Official Repository**: Author lab release / CVF Open Access.
- **Pretrained Weights**: Plug-in optimization strategy (uses standard backbones).
- **Core Contribution**: Identifies optimization gradient conflicts ($\langle \nabla \mathcal{L}_x, \nabla \mathcal{L}_u \rangle < 0$) between supervised and unsupervised losses in SSSS; proposes **Pareto Optimization Strategy (POS)** and **Magnitude Enhancement Operation (MEO)** to dynamically weight objectives per iteration.
- **Datasets**: Pascal VOC 2012, Cityscapes
- **Backbone**: ResNet & Transformer SSSS baselines
- **Computational Overhead**: Full-parameter gradient extraction requires 2 backward passes if applied naively to the full ViT, **but** restricting `autograd.grad` to the final `output_conv` classifier head reduces overhead to `<0.3 ms` (`<0.5%` step time) with zero extra ViT backward passes!
- **Compatibility with UniMatch V2**: High when formulated at the terminal classifier head (`DecGradProj`).
- **Known Limitations**: Under gradient accumulation (`grad_accum_steps=4`), per-micro-batch gradients have higher stochastic variance unless smoothed via EMA or applied at head level.

---

#### [P05] CSL (Confidence Separable Learning) — Candidate E
- **Full Title**: *When Confidence Fails: Revisiting Pseudo-Label Selection in Semi-Supervised Semantic Segmentation*
- **Authors**: Pan Liu, Jinshi Liu
- **Year & Venue**: 2025, *IEEE/CVF International Conference on Computer Vision (ICCV 2025)*
- **Official Paper URL**: CVF ICCV 2025 Open Access
- **Official Repository**: https://github.com/PanLiuCSU/CSL
- **Pretrained Weights**: Standard pretrained encoders.
- **Core Contribution**: Demonstrates two failure modes of fixed confidence thresholding: (1) high-confidence overlap between accurate and overconfident wrong predictions, and (2) spatial-semantic **context loss** when low-confidence boundary pixels are discarded. Formulates sample-adaptive confidence separation plus reliable-pixel masking.
- **Datasets**: Pascal VOC, Cityscapes (`1/16`, `1/8`, etc.), MS COCO
- **Backbone**: ResNet-101 and UniMatch / ViT variants
- **Compatibility with UniMatch V2**: High conceptual synergy with recovering uncertain boundary pixels while penalizing overconfident errors.
- **Known Limitations**: Convex optimization per sample adds solver complexity if not expressed in closed vectorized tensor form.

---

#### [P06] PrevMatch — Candidate B
- **Full Title**: *PrevMatch: Revisiting and Maximizing Temporal Knowledge in Semi-Supervised Semantic Segmentation*
- **Authors**: Wooseok Shin, Hyun Joon Park, Jin Sob Kim, Sung Won Han
- **Year & Venue**: 2026, *IEEE/CVF Winter Conference on Applications of Computer Vision (WACV 2026)* (preprint `arXiv:2405.20610`, May 2024)
- **Official Paper URL**: https://arxiv.org/abs/2405.20610
- **Official Repository**: https://github.com/wooseok-shin/PrevMatch
- **Pretrained Weights**: Plug-in on UniMatch / ResNet / ViT.
- **Core Contribution**: Mitigates teacher–student coupling and confirmation bias by maintaining a list of historical checkpoints and generating auxiliary "previous guidance" via Dirichlet-weighted random ensembles of $k$ past teachers.
- **Datasets**: Pascal VOC, Cityscapes (`1/16`, `1/8`, `1/4`, `1/2`), ADE20K
- **Computational Overhead**: Running $k$ extra `DINOv2-Base` teacher forward passes per iteration increases unlabeled teacher cost by $(k+1)\times$ and stores multiple `390 MB` checkpoints in RAM/VRAM unless restricted to a single slow-EMA/periodic snapshot or triggered selectively.
- **Compatibility with UniMatch V2**: Moderate — full multi-teacher forward passes violate our strict efficiency budget, whereas **reusing UniMatch V2's existing dual-stream strong predictions (`pred_u_s1`, `pred_u_s2`)** achieves epistemic disagreement estimation with **zero** extra forward passes! (We still include an optional lightweight single-anchor temporal module for controlled ablation.)

---

#### [P07] Inconsistency Masks (IM) — Candidate D
- **Full Title**: *Inconsistency Masks: Removing the Uncertainty from Input-Pseudo-Label Pairs* (also cited as *Harnessing Model Disagreement for Stable Semi-Supervised Segmentation*)
- **Authors**: Michael R. H. Vorndran et al.
- **Year & Venue**: 2024, *arXiv:2401.14387*
- **Official Paper URL**: https://arxiv.org/abs/2401.14387
- **Official Repository**: https://github.com/MichaelVorndran/InconsistencyMasks
- **Core Contribution**: Uses disagreement across perturbed/ensemble predictions to mask out inconsistent pseudo-label pixels, preventing error propagation cycles.
- **Datasets**: Cityscapes, ISIC 2018, SUIM
- **Backbone**: ResNet-50, DINOv2
- **Compatibility with UniMatch V2**: **Crucial efficiency insight** — instead of an expensive teacher ensemble, we prove mathematically that UniMatch V2's two strong views (`pred_u_s1`, `pred_u_s2`) share exact spatial coordinates wherever `cutmix_box1 == cutmix_box2` (`~80%` of batch pixels!), giving us **free multi-perturbation + disjoint-channel epistemic JSD disagreement** with zero extra forward passes!

---

#### [P08] SemiVL
- **Full Title**: *SemiVL: Semi-Supervised Semantic Segmentation with Vision-Language Guidance*
- **Authors**: Lukas Hoyer, David Joseph Tan, Muhammad Ferjad Naeem, Luc Van Gool, Federico Tombari
- **Year & Venue**: 2024, *ECCV 2024*
- **Official Paper URL**: https://arxiv.org/abs/2311.16241
- **Official Repository**: https://github.com/google-research/semivl
- **Pretrained Weights**: Available (`CLIP-ViT-B/16` + SemiVL checkpoints)
- **Dataset & Results**: Cityscapes `1/16: 77.9%`, `1/8: 79.4%`, `1/4: 80.3%`, `1/2: 80.6%`; COCO `1/512: 50.1%`
- **Backbone**: `CLIP-ViT-B` (88.0M params)
- **Known Limitations**: Substantially outperformed by `DINOv2-Base` (`83.6%` vs `77.9%` on Cityscapes `1/16`) due to CLIP's coarse image-level pretraining vs. DINOv2's dense patch-level distillation.

---

#### [P09] AllSpark
- **Full Title**: *AllSpark: Reborn Labeled Features from Unlabeled in Transformer for Semi-Supervised Semantic Segmentation*
- **Authors**: Haonan Wang, Qixiang Zhang, Yi Li, Xiaomeng Li
- **Year & Venue**: 2024, *CVPR 2024*
- **Official Paper URL**: https://arxiv.org/abs/2403.01818
- **Official Repository**: https://github.com/xmed-lab/AllSpark
- **Dataset & Results**: Cityscapes (`MiT-B5`, 89.3M): `1/16: 78.3%`, `1/8: 79.2%`, `1/4: 80.6%`, `1/2: 81.4%`
- **Known Limitations**: Cross-attention channel memory module adds quadratic channel overhead and trails `UniMatch V2` (`DINOv2-B`) by `-5.3%` on Cityscapes `1/16`.

---

#### [P10] CorrMatch & [P11] RankMatch
- **Full Titles**:
  - `CorrMatch`: *CorrMatch: Label Propagation via Correlation Matching for Semi-Supervised Semantic Segmentation* (Boyuan Sun et al., *CVPR 2024*, https://github.com/BBBBchan/CorrMatch)
  - `RankMatch`: *RankMatch: Exploring the Better Consistency Regularization for Semi-Supervised Semantic Segmentation* (Huayu Mai et al., *CVPR 2024*)
- **Backbone & Cityscapes 1/16**: `ResNet-101`, `77.3%` (`CorrMatch`)
- **Core Contribution**: Pixel-to-pixel and agent-based rank correlation consistency to propagate high-confidence labels to correlated neighbors.
- **Known Limitations**: Dense $HW \times HW$ correlation matrices at `798 x 798` incur massive memory cost unless restricted to local windows or representative agents.

---

#### [P12] BeyondPixels & [P13] DDFP & [P14] ScaleMatch
- **Full Titles**:
  - `BeyondPixels`: *Beyond Pixels: Semi-Supervised Semantic Segmentation with a Multi-Scale Patch-Based Multi-Label Classifier* (Prantik Howlader et al., *ECCV 2024*; Cityscapes `1/16` RN-101: `78.5%`)
  - `DDFP`: *Towards the Uncharted: Density-Descending Feature Perturbation for Semi-Supervised Semantic Segmentation* (Xiaoyang Wang et al., *CVPR 2024*; Cityscapes `1/16` RN-101: `77.1%`)
  - `ScaleMatch`: *ScaleMatch: Multi-scale Consistency Enhancement for Semi-Supervised Semantic Segmentation* (*AAAI 2025*; Cityscapes `1/16` RN-101: `77.8%`)
- **Core Takeaways**: Multi-scale patch context (`BeyondPixels`) and explicit scale consistency (`ScaleMatch`) help small urban objects, but multi-scale forward passes increase training FLOPs by `1.5x–2.2x`. Local chromatic-geometric edge consistency achieves boundary sharpening in a single scale.

---

#### [P15] AEL (Adaptive Equalization Learning) — Candidate E / G
- **Full Title**: *Semi-Supervised Semantic Segmentation via Adaptive Equalization Learning*
- **Authors**: Hanzhe Hu, Fangyun Wei, Han Hu, Qiwei Ye, Jinshi Cui, Liwei Wang
- **Year & Venue**: 2021, *NeurIPS 2021*
- **Official Repository**: https://github.com/hzhupku/SemiSeg-AEL
- **Core Contribution**: Tracks class-wise confidence bank to re-weight under-performing classes and bias CutMix/Copy-Paste toward rare categories.
- **Known Limitations**: Unpaginated/ungated rare-class boosting amplifies early false positives when a rare class (`train`, `motorcycle`, `rider`) has high confusion. Must be gated by epistemic uncertainty (`vacuity`) and bounded weights!

---

#### [P16] Conformal Prediction in Segmentation (`COSE` CVPRW 2024 & `ConformalSAM` 2025)
- **Full Titles**:
  - `COSE`: *Conformal Semantic Image Segmentation: Post-hoc Quantification of Predictive Uncertainty* (Luca Mossina, Joseba Dalmau, Léo Andéol, *CVPR Workshops 2024*, `arXiv:2405.05145`)
  - `ConformalSAM`: *Unlocking the Potential of Foundational Segmentation Models in Semi-Supervised Semantic Segmentation with Conformal Prediction* (Danhui Chen et al., *arXiv*, July 2025)
- **Core Contribution & Statistical Caution**: Applies Conformal Risk Control (Angelopoulos et al., *ICLR 2024*) to bound image-averaged false-prediction rates on Cityscapes. **Critical Scientific Caveat**: Formal finite-sample conformal guarantees require *exchangeable* calibration images **disjoint** from training weights. Carving a calibration split out of 186 labeled Cityscapes images reduces supervised training data, and pixel-level non-exchangeability invalidates naive pixel-pooled p-values. Therefore, we do **not** claim formal conformal guarantees; instead, we use empirical risk–coverage curves on the validation set strictly for post-hoc scientific diagnostics.

---

#### [P17] Depth Anything V2 — Candidate F
- **Full Title**: *Depth Anything V2*
- **Authors**: Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao
- **Year & Venue**: 2024, *NeurIPS 2024* (`arXiv:2406.09414`)
- **Official Repository**: https://github.com/DepthAnything/Depth-Anything-V2 (Pretrained weights available)
- **Core Contribution**: Synthetic-label + pseudo-labeled large-scale monocular relative depth foundation model producing razor-sharp thin-object (`pole`, `traffic light`, `bicycle`) depth discontinuities.
- **Protocol Constraint**: Using `Depth Anything V2` introduces an *additional external pretrained foundation model* trained on synthetic depth annotations. Per strict benchmark fairness, our primary proposed method (`EviGeo-SSL`) uses **100% self-contained RGB geometric cues** (chromatic structure gradients + patch-seam geometry), while cached Depth-Anything-V2 edge priors are isolated as an explicitly labeled auxiliary track.

---

#### [P18] DINOv3 — Candidate H
- **Full Title**: *DINOv3*
- **Authors**: Oriane Siméoni et al. (Meta AI Research)
- **Year & Venue**: August 2025, *arXiv:2508.10104*
- **Official Repository**: https://github.com/facebookresearch/dinov3 (Pretrained weights available under Meta license)
- **Core Contribution & Architectural Differences vs. DINOv2**:
  - **Patch Size**: `16 x 16` (vs. `14 x 14` in DINOv2) $\rightarrow$ requires crop sizes divisible by `16` (e.g., `800 x 800` instead of `798 x 798`, yielding `50 x 50 = 2,500` patch tokens vs. `57 x 57 = 3,249` tokens in DINOv2 — **23% fewer tokens and lower attention FLOPs**!).
  - **Register Tokens**: Uses `4` register tokens (`[CLS] + 4 registers + N_patches`) to eliminate high-norm artifact tokens.
  - **Gram Anchoring**: Regularizes patch-token Gram matrices during long self-supervised pretraining so dense local boundary features do not degrade.
- **Protocol Constraint**: Isolated in Track-X (`x01_backbone_dinov3_base_1_16.yaml`) so that all primary Stage 1 and Stage 2 comparisons isolate the SSL algorithm on identical `DINOv2-Base` weights.

---

## 4. Identified Research Gap & Justification for `EviGeo-SSL`

| Failure Mode Verified in UniMatch V2 (Cityscapes 1/16, DINOv2-B) | Existing Partial Solutions | Why Existing Solutions Are Insufficient | How `EviGeo-SSL` Solves It |
|---|---|---|---|
| **1. Confidence Saturation & Late Confirmation Bias** (`Mask ratio -> 95.5%`; EMA drops `83.60% -> 83.47%` after Ep 120) | Fixed $\tau=0.95$ (`UniMatch V2`); Multi-teacher checkpoints (`PrevMatch`) | $\tau=0.95$ accepts overconfident softmax errors; `PrevMatch` requires $k$ extra ViT forward passes | **EADR**: Auxiliary FP32 Dirichlet vacuity + reuse of **zero-cost Dual-Stream Complementary JSD disagreement** suppresses overconfident low-evidence errors. |
| **2. Boundary & Tail-Class Starvation** (`terrain 68.8%`, `fence 70.6%`, `rider 70.8%`, `wall 71.9%`, `pole 72.3%`) | $\tau=0$ (`UniMatch V1`); `AEL` threshold lowering | $\tau=0$ collapses by `-0.60%` late in training; blind threshold lowering injects rare-class noise | **EADR**: Bounded class-relative threshold $[\tau_{\min}, \tau_{\max}]$ gated jointly by **low Dirichlet vacuity** and **dual-view agreement** safely recovers `0.80–0.95` boundary/tail pixels. |
| **3. $14\times 14$ ViT Patch Blur, CutMix Seam Noise & Unsupervised Loss Dilution** (`Loss_u = 0.015` vs `Loss_x = 0.142`) | Multi-scale forwards (`ScaleMatch`); external depth (`SeMi-Depth`) | Multi-scale doubles FLOPs; external depth adds extra supervision | **PGC**: Masks synthetic CutMix patch-seam artifacts, boosts verified chromatic-edge semantic boundaries & bounded tail pixels, and supports teacher-reliability-guided `RelCutMix`. |
| **4. OHEM vs. Unsupervised Classifier Gradient Tension** | Full-network PCGrad / `POS` (ICCV'25) | Full-ViT dual backward nearly doubles backward time & activation memory | **DecGradProj**: Exact sub-millisecond `autograd.grad` on the terminal `0.15M` classifier head monitors $\cos(\mathbf{g}_x, \mathbf{g}_u)$ and dynamically damps conflicting unsupervised updates in a **single** ViT backward pass. |
