# Line-by-Line Technical & Scientific Audit of Official UniMatch V2

**Audited Baseline**: Official `LiheYoung/UniMatch-V2` (*IEEE TPAMI 2025*, `arXiv:2410.10777`)  
**Audit Policy**: Upstream source files (`unimatch_v2.py`, `supervised.py`, `fixmatch.py`, `dataset/*`, `model/*`, `util/*`) are preserved **100% unmodified** in the baseline snapshot. All engineering corrections and research extensions are cleanly isolated inside `evigeo/`, `tools/`, `configs/experiments/`, and `tests/`, with explicit configuration toggles so upstream behavior and corrected/extended behavior remain strictly separable.

---

## Summary Matrix of Findings

| ID | Severity | File & Lines | Category | Short Title | Validation Test |
|---|---|---|---|---|---|
| `AUDIT-CRIT-01` | **CRITICAL** | `util/dist_helper.py:31-40`, `unimatch_v2.py:41,80-86,112-125` | Single-GPU / DDP | Hardcoded DDP env vars crash single-GPU runs or silently shrink global batch `8 -> 2` | `tests/test_training_and_resume.py::test_single_gpu_ddp_step_equivalence` |
| `AUDIT-CRIT-02` | **CRITICAL** | `unimatch_v2.py:255-277`, `fixmatch.py:246-268` | Checkpointing / Eval | `best.pth` is overwritten on **Student** mIoU instead of paper-reported **EMA** mIoU (`83.52%` vs `83.60%`) | `tests/test_training_and_resume.py::test_dual_best_student_and_ema_checkpoints` |
| `AUDIT-CRIT-03` | **CRITICAL** | `splits/cityscapes/*/unlabeled.txt:1-2789`, `dataset/semi.py:33-38` | Data Leakage Risk | Official `unlabeled.txt` includes `gtFine` label paths in column 2 | `tests/test_dataset_and_splits.py::test_unlabeled_annotation_firewall` |
| `AUDIT-CRIT-04` | **CRITICAL** | `model/semseg/dpt.py:149-159` | Perturbation Math | Complementary Dropout `int(bs // 2 * 0.5)` silently jumps from `50%` to `100%` drop rate when micro-batch is `1` | `tests/test_model_and_compdrop.py::test_comp_drop_microbatch_invariance` |
| `AUDIT-HIGH-01` | **HIGH** | `configs/cityscapes.yaml:17`, `util/ohem.py:9-57` | Loss / Device Sync | `min_kept=200000` is unscaled to micro-batch size; CPU `torch.arange` indexes CUDA tensor every step | `tests/test_evigeo_methods.py::test_safe_ohem_scaling_and_device` |
| `AUDIT-HIGH-02` | **HIGH** | `supervised.py:36-102`, `unimatch_v2.py:122-125` | Validation Metrics | `DistributedSampler(valset)` pads/duplicates val images if `500 % world_size != 0`; `19` classes hardcoded at L50 | `tests/test_evaluation_metrics.py::test_sliding_window_exact_500_no_padding` |
| `AUDIT-HIGH-03` | **HIGH** | `unimatch_v2.py:132-145,264-277`, `fixmatch.py:134` | Reliability / Resume | Non-atomic `torch.save` corrupts `latest.pth` on preemption; missing RNG/GradScaler/step/config-hash verification | `tests/test_training_and_resume.py::test_atomic_checkpoint_and_exact_resume` |
| `AUDIT-HIGH-04` | **HIGH** | `unimatch_v2.py:196,200,213` | Numerical Stability | Unsupervised loss divides by `(ignore_mask != 255).sum().item()` without zero-guard (`ZeroDivisionError` / `NaN`) | `tests/test_evigeo_methods.py::test_all_ignore_mask_zero_loss_stability` |
| `AUDIT-HIGH-05` | **HIGH** | `configs/cityscapes.yaml:3,22`, `unimatch_v2.py:61` | Config Trap | Default `cityscapes.yaml` uses `dinov2_small` instead of primary `dinov2_base` & hardcoded `./pretrained/` path | `tests/test_training_and_resume.py::test_config_hash_and_backbone_validation` |
| `AUDIT-MED-01` | **MEDIUM** | `dataset/semi.py:54-64`, `dataset/transform.py:17-80` | Reproducibility | Unseeded `np.random` inside forked `DataLoader` workers duplicates CutMix boxes & blur sigmas across workers | `tests/test_dataset_and_splits.py::test_worker_rng_independence_and_determinism` |
| `AUDIT-MED-02` | **MEDIUM** | `model/util/blocks.py:55,119`, `util/ohem.py:35` | AMP / BF16 Precision | Legacy `nn.quantized.FloatFunctional()` skip-adds; BF16 `0.0039` ULP near `0.95` quantizes confidence thresholding | `tests/test_training_and_resume.py::test_bf16_fp32_loss_numerical_stability` |
| `AUDIT-MED-03` | **MEDIUM** | `unimatch_v2.py:36,47-49` | Safety / Init Order | Unsafe `yaml.Loader` execution & `SummaryWriter` instantiated before `os.makedirs(save_path)` | `tests/test_training_and_resume.py::test_safe_config_loading` |
| `AUDIT-MED-04` | **MEDIUM** | `dataset/semi.py:66-72` | CPU / Memory | `np.zeros((H, W))` defaults to `float64` (`mode='F'` PIL image) for `ignore_mask` instead of `uint8` | `tests/test_dataset_and_splits.py::test_safe_semi_dataset_shapes_and_dtypes` |
| `AUDIT-MED-05` | **MEDIUM** | `unimatch_v2.py:216-226` | Optimization Schedule | Poly LR & EMA ratio must index **optimizer steps**, not micro-batches, under gradient accumulation | `tests/test_training_and_resume.py::test_grad_accum_lr_and_ema_schedule` |
| `AUDIT-MED-06` | **MEDIUM** | `unimatch_v2.py:81,85`, `model/backbone/dinov2.py:168` | GPU Throughput | `SyncBatchNorm` is a no-op (`use_bn=False`); unused `backbone.mask_token` triggers DDP graph traversal | `tests/test_model_and_compdrop.py::test_unused_mask_token_frozen_clean_grads` |
| `AUDIT-LOW-01` | **LOW** | `unimatch_v2.py:234`, `supervised.py:238` | Logging Crash | `len(trainloader_u) // 8 == 0` raises `ZeroDivisionError` when epoch has `< 8` steps (e.g., smoke tests) | `tests/test_training_and_resume.py::test_short_epoch_logging_guard` |
| `AUDIT-LOW-02` | **LOW** | `util/utils.py:62-65` | Testability Bug | `init_log` returns `None` on second call with identical `(name, level)` tuple | `tests/test_training_and_resume.py::test_logger_idempotency` |
| `AUDIT-LOW-03` | **LOW** | `dataset/semi.py:52`, `unimatch_v2.py:114-125` | Data Pipeline Speed | Redundant `deepcopy(img)` for `img_w`; missing `persistent_workers=True` & `non_blocking=True` H2D copies | `tests/test_dataset_and_splits.py::test_safe_semi_dataset_shapes_and_dtypes` |

---

## Detailed Finding Specifications

### `AUDIT-CRIT-01`: Single-GPU Crash & Effective Batch / Step Semantics Distortion
- **Source Files**: `util/dist_helper.py` (`setup_distributed`, L8–41); `unimatch_v2.py` (`main`, L41, L80–86, L112–125).
- **Root Cause**:
  1. `setup_distributed()` unconditionally reads `os.environ["RANK"]` and `os.environ["WORLD_SIZE"]` when `SLURM_JOB_ID` is absent, crashing standalone single-GPU Python invocations.
  2. In the official 4-GPU A100 setup (`ngpus=4, batch_size=2`), `DistributedSampler` partitions 2,789 unlabeled images into `ceil(2789 / 4) = 698` samples per GPU, `drop_last=True` yields **`349` optimizer steps per epoch** (`62,820` total steps over 180 epochs), with global batch **`8` labeled + `8` unlabeled (`16` strong views)**.
  3. Running `torchrun --nproc_per_node=1 unimatch_v2.py` with `batch_size=2` without gradient accumulation changes global batch from `8+8` to `2+2`, multiplies total optimizer steps by `4x` (`1,394` steps/epoch), accelerates EMA saturation `4x` earlier, and injects `4x` higher gradient variance under `lr=5e-6 / 2e-4`.
- **Scientific & Engineering Impact**: Invalidates baseline reproduction on 1x A100-80GB.
- **Proposed Correction**: Implement single-GPU native execution + `DDPEquivalentBatchPlanner` (`micro_batch_size=2, grad_accum_steps=4`, padding `2789 -> 2792` exactly like 4-replica `DistributedSampler`, yielding **exact `349` optimizer steps/epoch**, exact 2-sample CutMix pairing, and exact 2-sample OHEM statistics; also supporting `micro_batch_size=4, grad_accum_steps=2` with scaled OHEM when benchmarked).
- **Validation Test**: `tests/test_training_and_resume.py::test_single_gpu_ddp_step_equivalence`.

---

### `AUDIT-CRIT-02`: `best.pth` Overwritten by Student Peak Instead of Reported EMA Teacher Peak
- **Source Files**: `unimatch_v2.py` (`main`, L255–277); `fixmatch.py` (`main`, L246–268).
- **Root Cause**:
  ```python
  is_best = mIoU >= previous_best   # <-- Uses Student mIoU, NOT mIoU_ema!
  ...
  if is_best:
      torch.save(checkpoint, os.path.join(args.save_path, 'best.pth'))
  ```
  Direct inspection of `training-logs/table02-cityscapes_unimatch_v2_1_16labels_dinov2_base.log` proves:
  - **Epoch 120** (L3778): `Student MeanIoU = 83.44%, EMA MeanIoU = 83.60%` (the **`83.6%`** reported in Table 2 of the paper!).
  - **Epoch 152** (L4770): `Student MeanIoU = 83.52%, EMA MeanIoU = 83.52%`. Because `83.52 >= 83.51`, `best.pth` was overwritten at Epoch 152, permanently discarding the `83.60%` Epoch-120 EMA weights!
  - Similarly, in `table02-cityscapes_unimatch_v2_1_16labels_dinov2_small.log` (L5578): `Previous best: 80.52 @epoch-91, EMA: 80.55 @epoch-95` (`best.pth` saved Epoch 91, missing Epoch 95!).
- **Scientific & Engineering Impact**: Evaluating `best.pth` from an upstream run yields the Student-best epoch (`83.52%`) rather than the logged best EMA (`83.60%`).
- **Proposed Correction**: Save **`best_student.pth`** and **`best_ema.pth`** independently (plus `latest.pth`, `latest_backup.pth`, and `final.pth`), and report **both** Best EMA mIoU and Final-Epoch EMA mIoU transparently.
- **Validation Test**: `tests/test_training_and_resume.py::test_dual_best_student_and_ema_checkpoints`.

---

### `AUDIT-CRIT-03`: Unlabeled Manifests Contain Ground-Truth Mask Paths (`unlabeled.txt`)
- **Source Files**: `splits/cityscapes/*/unlabeled.txt`; `dataset/semi.py` (`SemiDataset.__getitem__`, L33–38).
- **Root Cause**: Every line in `splits/cityscapes/1_16/unlabeled.txt` has two columns:
  `leftImg8bit/train/jena/jena_000032_000019_leftImg8bit.png gtFine/train/jena/jena_000032_000019_gtFine_labelTrainIds.png`.
- **Scientific Impact**: Any split stratifier, class-prior estimator, or diagnostic script that inadvertently parses `line.split()[1]` on `unlabeled.txt` commits a catastrophic semi-supervised data-leakage violation.
- **Proposed Correction**:
  1. `evigeo/data/safe_semi_dataset.py` strips everything after `line.split()[0]` in `train_u` mode at initialization (`self.mask_paths = None`) and raises a `RuntimeError` if mask access is ever attempted in `train_u` mode.
  2. `evigeo/data/pilot_split_generator.py` writes **single-column** image-only lines to `splits/cityscapes_pilot10/*/unlabeled.txt` and uses only city prefixes parsed from filenames (plus labeled-only masks if requested) — zero unlabeled mask reads.
- **Validation Test**: `tests/test_dataset_and_splits.py::test_unlabeled_annotation_firewall`.

---

### `AUDIT-CRIT-04`: Complementary Dropout Micro-Batch Truncation Bug (`dpt.py:154`)
- **Source Files**: `model/semseg/dpt.py` (`DPT.forward`, L148–167).
- **Root Cause**:
  ```python
  bs, dim = features[0].shape[0], features[0].shape[-1]
  dropout_mask1 = self.binomial.sample((bs // 2, dim)).cuda() * 2.0
  dropout_mask2 = 2.0 - dropout_mask1
  dropout_prob = 0.5
  num_kept = int(bs // 2 * (1 - dropout_prob))
  kept_indexes = torch.randperm(bs // 2)[:num_kept]
  ```
  Here `bs` is `2 * B_u` (concatenated `img_u_s1` and `img_u_s2`). When `B_u = 1` (`bs // 2 = 1`), `num_kept = int(0.5) = 0`, so Complementary Dropout is applied `100%` of the time instead of `50%`! Furthermore, `.cuda()` is hardcoded instead of `device=features[0].device, dtype=features[0].dtype`.
- **Scientific & Engineering Impact**: Breaks micro-batch invariance for odd `B_u` and fails on non-default CUDA devices or CPU unit tests.
- **Proposed Correction**: In `evigeo/models/evigeo_dpt.py`, preserve an exact `legacy_batch_quota` mode (matching upstream `B_u=2` when `B_u` is even) AND provide `independent_bernoulli` sample-wise gating (`torch.rand(B_u, device=device) < (1 - dropout_prob)`) that has exact expectation `0.5` for **any** `B_u >= 1`, on `features[0].device` and `features[0].dtype`.
- **Validation Test**: `tests/test_model_and_compdrop.py::test_comp_drop_microbatch_invariance`.

---

### `AUDIT-HIGH-01` through `AUDIT-LOW-03`: Engineering & Numerical Corrections
1. **`SafeProbOhemCrossEntropy2d` (`evigeo/losses/safe_ohem.py`)**:
   - Computes softmax and sorting explicitly in `torch.float32` (preventing BF16 tie-quantization).
   - Allocates `torch.arange(len(target), device=pred.device, dtype=torch.long)` directly on GPU (eliminating CPU-to-GPU sync).
   - Scales `min_kept` proportionally to `(B * H * W) / (2 * 798 * 798)` when `scale_min_kept_by_batch=True` so `batch_size=4` or `1` retains the exact `15.703%` hard-pixel fraction of upstream `batch_size=2`.
   - Registers class `weight` as a proper `nn.Module` buffer so `.to(device)` moves it automatically.
2. **Exact Non-Duplicating Validation (`evigeo/eval/evaluator.py`)**:
   - Uses `cfg['nclass']` instead of hardcoded `19`.
   - Evaluates all `500` validation images without `DistributedSampler` duplicate padding.
   - Accumulates `64-bit integer` `intersection`, `union`, and `K x K` confusion matrix on GPU before a single host transfer at the end of validation (eliminating 500 per-image CPU-GPU roundtrips!).
3. **Atomic Checkpointing & Strict Resume Verification (`evigeo/checkpoint_manager.py`)**:
   - Writes to `<target>.tmp.<pid>` + `os.fsync()` + atomic `os.replace()`, rotating `latest.pth -> latest_backup.pth` prior to replacement.
   - Stores RNG states (`python`, `numpy`, `torch_cpu`, `torch_cuda`), `GradScaler`, `optimizer_step`, `config_sha256`, `labeled_split_sha256`, `unlabeled_split_sha256`, and `git_commit`, refusing to cross-contaminate mismatched experiments unless `--allow-config-override` is explicitly passed.
4. **Zero-Guard Unsupervised Loss & BF16 Safety (`evigeo/engine/trainer.py`)**:
   - Clamps valid-pixel denominators with `clamp_min(1)` and zeroes numerator when valid pixels `== 0`.
   - Runs teacher/student ViT+DPT forward passes in `torch.bfloat16` on A100 while executing softmax, Dirichlet evidence/KL, entropy, JSD, and Cross-Entropy/OHEM in `torch.float32`.
   - Freezes `backbone.mask_token.requires_grad_(False)` when masks are unused so every trainable parameter receives valid gradients cleanly.
5. **Deterministic Multi-Worker Seeding (`evigeo/reproducibility.py`)**:
   - Seeds `random`, `np.random`, and `torch` distinctly per `(worker_id, epoch, base_seed)` inside `worker_init_fn`, eliminating the Linux `fork` NumPy CutMix/blur cloning bug.
