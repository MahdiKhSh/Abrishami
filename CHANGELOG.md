# Project Changelog

All upstream files from `LiheYoung/UniMatch-V2` are preserved untouched in the root baseline commit. Engineering infrastructure and scientific research contributions are strictly separated across modular commits and configuration toggles.

---

## [1.0.0] — 2026-12-02

### Commit Layer 1 — Untouched Upstream Snapshot
- Preserved official `UniMatch V2` (`unimatch_v2.py`, `supervised.py`, `fixmatch.py`, `dataset/*`, `model/*`, `util/*`, `configs/*`, `splits/*`, `training-logs/*`, `docs/paper.pdf`) completely unmodified.

### Commit Layer 2 — Single-A100 Engineering & Reproducibility Infrastructure (`evigeo/` Core, `tools/`, `tests/`)
- **Single-A100 DDP-Equivalent Execution (`AUDIT-CRIT-01`)**: Implemented standalone single-GPU initialization + `DDPEquivalentSampler` + micro-batch gradient accumulation (`batch_size=2, grad_accum_steps=4`), matching 4-GPU DDP global batch (`8+8`), CutMix pair pool, OHEM ratio, and exact `349` optimizer steps/epoch on Cityscapes `1/16`.
- **Dual-Best Atomic Checkpointing (`AUDIT-CRIT-02`, `AUDIT-HIGH-03`)**: Added `evigeo/checkpoint_manager.py` saving `latest.pth`, `latest_backup.pth`, `best_student.pth`, `best_ema.pth`, and `final.pth` atomically via `.tmp` + `fsync` + `os.replace`, with automatic corruption fallback and SHA-256 config/split resume guards.
- **Unlabeled Annotation Firewall (`AUDIT-CRIT-03`)**: Created `SafeSemiDataset`, `pilot_split_generator.py` (cryptographic SHA-256 city-stratified 10% pilot subset `19L + 279U`), and `dataset_auditor.py` guaranteeing zero access to unlabeled ground-truth masks.
- **Complementary Dropout & SafeOHEM Fixes (`AUDIT-CRIT-04`, `AUDIT-HIGH-01`, `AUDIT-MED-02`)**: Fixed `int(bs // 2 * 0.5) == 0` micro-batch truncation bug, eliminated OHEM CPU-to-GPU index sync, added proportional `min_kept` scaling, guarded zero-valid-pixel denominators, and enforced FP32 loss/OHEM/EMA computation under BF16 TensorCore forward passes.
- **Multi-Worker Seeding & Structured Telemetry (`AUDIT-MED-01`, `AUDIT-LOW-01/02`)**: Added distinct per-worker `(seed, epoch, worker_id)` seeding, JSONL/CSV/TensorBoard/log outputs, Boundary IoU, Small-Object IoU, ECE, Risk-Coverage curves, pytest verification suite (`tests/`), and Ubuntu A100 scripts (`scripts/server/`).

### Commit Layer 3 — Scientific Research Innovations (`EviGeo-SSL` in `evigeo/methods/` & `configs/experiments/`)
- **Component 1 (`EADR` — Primary Innovation)**: Implemented `AuxiliaryDirichletHead` (`0.075M` training-only params, `0` inference overhead) + FP32 Bayes/KL Dirichlet evidential loss + bounded saturation-aware class-relative thresholds + **zero-forward-pass Dual-Stream Complementary JSD Agreement** reusing `pred_u_s1` and `pred_u_s2`.
- **Component 2 (`PGC` — Geometric Consistency)**: Implemented synthetic $14\times 14$ CutMix patch-seam artifact attenuation, chromatic-edge verified semantic boundary boosting, bounded tail-class hard pixel focusing, and optional teacher-guided `RelCutMix`.
- **Component 3 (`DecGradProj` — Conflict Harmonization)**: Implemented `<0.2 ms` localized `autograd.grad` cosine conflict monitoring and dynamic conflict damping on the terminal `1x1` classifier head (`output_conv[2]`), plus isolated `DINOv3Adapter` (`Track-X`) for future backbone ablation.


---

## [2.0.0] — 2026-12-03

### Cycle-2 Post-Mortem & `EviGeo-SSL v2` (`ProtoGeo-SSL`) Scientific Redesign
- **Recorded Cycle-1 A100 Pilot Ledger (`RESULTS.md`)**: Documented verified A100-80GB measurements (`P00` Official Eval `83.5165%`; `P01` 10% Baseline `62.488%` Best EMA, `36.445%` Boundary IoU, `67.734%` Small-Object mIoU; `P02` `EviGeo-SSL` v1 `62.252%` Best EMA, `36.282%` Boundary IoU, `67.575%` Small-Object mIoU) while preserving all v1 modules, configs, and tests untouched.
- **Component 1 (`DPR` — `evigeo/methods/prototype_reliability.py`)**: Replaced v1's clamped Dirichlet vacuity gate with a unit-hypersphere `PrototypeBank` on DPT `path_1` (`456x456`) supervised by spherical cosine margin loss (`loss_proto_x`), enforcing strict zero-suppression of confident pixels (`w=1.0` for `conf >= 0.95`), prototype-verified `[0.68–0.80, 0.95)` boundary/tail recovery, and temperature-sharpened convex prototype-classifier soft boundary distillation.
- **Component 2 (`SGMix` — `evigeo/methods/structure_mix.py`)**: Implemented zero-leakage GPU-vectorized photometrically matched ClassMix of small/thin and rare ground-truth structures from permitted `train_l` crops onto Stream 2 (`img_u_s2`) under Complementary Channel Dropout.
- **Component 3 (`HR-FeatDistill` — `evigeo/methods/feature_distillation.py` & `AsymmetricFeaturePredictor`)**: Added zero-initialized residual bottleneck feature predictor (`0.017M` training-only params, `0` inference overhead) enforcing boundary/uncertainty-weighted `456x456` cosine alignment to clean EMA teacher features.
- **Component 4 (`MAB-Loss` — `evigeo/losses/metric_aligned_loss.py`)**: Added memory-free `scatter_add` `PresentClassSoftIoULoss` directly optimizing Cityscapes class-balanced Jaccard mIoU + `compute_double_verified_unsup_loss` (`max_ce_cap=3.5`) resolving Cityscapes' `17x–69x` `Loss_x / Loss_u` OHEM denominator asymmetry without active `DecGradProj` damping.
- **Configs, Server Runners & Tests**: Added `p06`–`p09`, `f06`–`f09`, `scripts/server/07_run_pilot10_v2.sh`, `scripts/server/08_run_full_stage2_v2.sh`, enhanced `report_exporter.py` with Boundary/SmallObj/ECE columns, and added `tests/test_evigeo_v2_methods.py`.

---

## [2.1.0] — 2026-12-03

### Forensic Gradient Explosion Resolution & `EviGeo-SSL v2.1` Stabilization
- **Recorded `P06` Pilot Breakthrough & Collapse Forensics (`RESULTS.md`, `FORENSIC_GRADIENT_AUDIT.md`)**: Logged measured A100-80GB `P06` pilot (`65.124%` Best EMA, `+2.636 pp` over `P01` Baseline; `65.490%` Best Student) and traced the Epoch 53–54 gradient explosion (`641.86` / `675.61`) to $1/\|v\|_2$ cosine-normalization singularities on unnormalized DPT `path_1` features (`AsymmetricFeaturePredictor` residual cancellation + dead zero-padding borders), unfloored tiny-sample denominators, `1px` SGMix receptive-field masking, unclipped `AdamW` $m_t / \sqrt{v_t}$ variance shock, and blind `0.996` EMA assimilation.
- **Defense-in-Depth Stabilization Engine (`evigeo/engine/stabilizer.py`)**: Implemented `safe_l2_normalize(norm_floor=0.35)`, `BoundedGradHook` on auxiliary `path_1` bridges, parameter-wise Adaptive Gradient Clipping (`AGC`), EMA-tracked spike-aware global clipping (`clip_coef == 1.0` on healthy `~8–15` steps, capped `<= 22.0` on spikes), `NaN`/`Inf` step-skip guard, and 100% validation-free spike-shielded + late-horizon cosine-tightened EMA teacher updates.
- **Module-Level Mathematical Safeguards (`evigeo_dpt.py`, `prototype_reliability.py`, `feature_distillation.py`, `metric_aligned_loss.py`)**: Added `max_residual_ratio=0.70` in `AsymmetricFeaturePredictor` (zero new parameters, `strict=True` checkpoint compatible), `min_proto_valid_px=2048` + ignore-border erosion, `15x15` ViT-patch-aware SGMix dilation + `min_distill_weight_sum=2048`, `soft_iou_min_union_px=128`, and $C^1$ log-damped global unsupervised CE.
- **Isolated Continuation & Fresh Pilot Infrastructure**: Added `--resume-from` external seed continuation support (`load_external_seed_checkpoint`) + milestone epoch saving in `CheckpointManager`, `tools/inspect_forensic_checkpoints.py`, `c01_cont_ep51_unchanged_v2.yaml`, `c02_cont_ep51_stabilized_v2_1.yaml`, `p10_pilot10_evigeo_v2_1_stabilized_base_1_16.yaml`, `f10_full_evigeo_v2_1_stabilized_base_1_16.yaml`, server scripts `09`/`10`/`11`, and `tests/test_v2_1_stabilization.py`.
