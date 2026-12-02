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
