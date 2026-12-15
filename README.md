# ProtoSMet-SSL: Prototype-Guided Structural Mixing and Metric-Aligned Optimization for Semi-Supervised Semantic Segmentation

> **Naming and reproducibility:** ProtoSMet-SSL is the final research name of the selected A4 configuration. Earlier experiments were developed under the working name EviGeo-SSL. Historical experiment IDs, Python module names, configuration files, checkpoint names and release tags are intentionally retained for reproducibility.


**Research implementation | Cityscapes | DINOv2-Base + DPT | Single-GPU training**

ProtoSMet-SSL is a research extension of UniMatch V2 for semi-supervised semantic segmentation. It investigates prototype-guided pseudo-label recovery, structure-grounded mixing, metric-aligned optimization and gradient/EMA stabilization. The selected configuration is **A4 (ProtoSMet-SSL, Ours)**, which removes the high-resolution feature-distillation branch from the original full configuration F10.

| Selected model | Best validation mIoU | Published reference | Improvement |
|:--|--:|--:|--:|
| **ProtoSMet-SSL (Ours / A4)** | **84.522%** | 83.600% | **+0.922 pp** |

All six full experiments (F10 and five ablations) completed 180 epochs. Results are measured on the 500-image Cityscapes validation set with the official 1/16 labeled partition; they are not Cityscapes test-server scores. Training and model selection use seed 2026 only.

**Research snapshot:** [final results](publication/ablation_snapshots/20261215T071933Z/README.md) · [CSV](publication/ablation_snapshots/20261215T071933Z/all_results.csv) · [JSON](publication/ablation_snapshots/20261215T071933Z/all_results.json) · [figures and artifact index](docs/handoff/RESULTS_INDEX.md) · [model downloads](https://github.com/MahdiKhSh/Abrishami/releases)

## Contents

- [Method](#method)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data and pretrained initialization](#data-and-pretrained-initialization)
- [Download weights](#download-weights)
- [Quick inference](#quick-inference)
- [Full validation](#full-validation)
- [Reproduce training](#reproduce-training)
- [Figures and diagnostics](#figures-and-diagnostics)
- [Research scope and attribution](#research-scope-and-attribution)

## Method

The architecture retains the DINOv2-Base encoder and DPT segmentation decoder of the upstream framework. A student network is optimized on labeled data and pseudo-labeled unlabeled data; an exponential-moving-average (EMA) teacher provides pseudo-labels. The experimental contributions concern the training pipeline, not a claim of a new inference backbone.

```mermaid
flowchart LR
    L[Labeled RGB + masks] --> S[Student: DINOv2 + DPT]
    U[Unlabeled RGB] --> T[EMA teacher]
    T --> D[DPR: confidence and prototypes]
    L --> M[SGMix: labeled class regions]
    D --> M
    M --> S
    S --> O[MAB loss + supervised and unsupervised CE]
    O --> G[Gradient stabilization + AdamW]
    G --> S
    G --> E[EMA update]
    E --> T
    T --> P[Semantic segmentation at inference]
```

The diagram summarizes the training flow rather than every tensor-level operation. Inference uses the selected EMA segmentation network; augmentation and auxiliary training losses are not executed at inference.

| Component | Function | Selected A4 |
|---|---|:---:|
| DPR | Dual-space prototype reliability; confidence/prototype agreement, pseudo-label recovery and soft targets | On |
| SGMix | Structure-grounded mixing of labeled class regions into unlabeled training views | On |
| MAB-Loss | Present-class soft IoU supervision and double-verified hard-pixel mining | On |
| Stabilization | Adaptive gradient clipping, guarded optimizer steps and spike-aware EMA updates | On |
| HR-FeatDistill | Auxiliary high-resolution feature distillation during training | Off |

In the DPR-disabled ablation, MAB's candidate gate falls back to confidence and pasted ground-truth pixels; this interaction should be considered when interpreting the component comparison.

## Results

### Full-data ablation study

Protocol: 2,975 training images (186 labeled + 2,789 unlabeled), 500 validation images, 19 classes, 180 epochs, 62,820 optimizer steps per run. All trained variants use DINOv2-Base, seed 2026, BF16 and the same full split. Stabilization remains enabled across F10 and A1–A5.

| Model | DPR | SGMix | MAB | HR-FD | Best EMA mIoU (%) ↑ | Final EMA (%) ↑ | Δ vs F10 (pp) |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|
| UniMatch V2 (published reference) | — | — | — | — | 83.600 | — | — |
| F10 — original full variant | ✓ | ✓ | ✓ | ✓ | 84.395 | 83.671 | 0.000 |
| A1 — w/o DPR | ✗ | ✓ | ✓ | ✓ | 84.240 | 83.449 | -0.155 |
| A2 — w/o MAB | ✓ | ✓ | ✗ | ✓ | 84.191 | 83.573 | -0.204 |
| A3 — w/o SGMix | ✓ | ✗ | ✓ | ✓ | 84.290 | 83.646 | -0.105 |
| **ProtoSMet-SSL (Ours / A4)** | ✓ | ✓ | ✓ | ✗ | **84.522** | **83.982** | **+0.127** |
| A5 — w/o SGMix and HR-FD | ✓ | ✗ | ✓ | ✗ | 84.438 | 83.883 | +0.043 |

### Additional measurements

| Model | Best Student mIoU ↑ | Boundary IoU ↑ | Small-object mIoU ↑ | ECE ↓ | Peak training VRAM (GB, logged) ↓ | Training + validation hours ↓ | Best EMA epoch (1-based) |
|---|---:|---:|---:|---:|---:|---:|---:|
| F10 | 84.186 | **53.558** | 78.062 | 1.5737 | 14.574 | 37.54 | 57 |
| A1 | 84.011 | 53.416 | 78.275 | 1.6925 | 14.264 | 35.63 | 78 |
| A2 | 83.939 | 52.827 | 77.892 | 1.4900 | 14.374 | 36.38 | 59 |
| A3 | 83.964 | 53.208 | 77.976 | 1.4895 | 14.556 | 37.32 | 50 |
| **ProtoSMet-SSL (A4)** | **84.246** | 53.447 | 78.344 | **1.4453** | 13.060 | **35.06** | 49 |
| A5 | 84.155 | 53.469 | **78.439** | 1.6457 | **13.053** | 36.04 | 66 |

Boundary IoU, small-object mIoU and ECE (%) refer to the best EMA epoch. Best Student is independently maximized over epochs. Timing includes training and validation; memory figures are training log values, not minimum hardware requirements. A4 is the highest-mIoU observed configuration, with approximately 10.4% lower logged peak training memory and 6.6% shorter training time than F10. The removal of HR-FeatDistill does not imply a measured inference speedup.

The published UniMatch V2 reference is 83.600%; the official public checkpoint was independently evaluated at 83.5165% in the earlier audit. This is **not** a newly trained matched full baseline. The observed improvement is +0.922 percentage points over the published reference, not a relative 0.922% increase. No multi-seed significance claim is made. Total recorded full-run time for F10 plus the five ablations: approximately 217.98 hours (1,080 epochs).

### Visual results

**Best validation mIoU**

![Best validation mIoU](docs/handoff/figures/comparison_best_ema.png)

**Validation mIoU across 180 epochs**

![Validation mIoU across 180 epochs](docs/handoff/figures/recorded_ema_miou.png)

**Per-class IoU from completed independent validation**

![Per-class IoU from completed independent validation](docs/handoff/figures/inference_class_iou_heatmap.png)

**Prediction masks: fixed selected validation examples**

![Prediction masks: fixed selected validation examples](docs/handoff/figures/qualitative_prediction_masks.png)

The mask-only panel compares the first three available examples in sorted order from the fixed qualitative sample set. It excludes original RGB and ground-truth imagery.

[Browse all available figures and data →](docs/handoff/RESULTS_INDEX.md)


## Repository structure

```text
.
├── README.md                       # This research handoff
├── configs/experiments/            # Experiment YAMLs and common settings
├── evigeo/
│   ├── models/                    # EviGeoDPT and backbone adapters
│   ├── methods/                   # DPR, SGMix, distillation and related modules
│   ├── losses/                    # Metric-aligned loss and OHEM
│   ├── engine/                    # Trainer and stabilization
│   ├── data/                      # Dataset auditing and sampling
│   └── eval/                      # Segmentation evaluation and diagnostics
├── model/                         # Upstream segmentation/backbone implementation
├── splits/cityscapes/             # Official labeled/unlabeled/validation manifests
├── tools/                         # Training, evaluation and export entry points
├── tests/                         # Automated research tests
├── scripts/server/                # Original server automation (review paths first)
├── publication/
│   ├── ablation_snapshots/20261215T071933Z/  # Complete F10 and A1–A5 records
│   └── paper_export_20261215/      # Generated figures/tables when published
└── docs/handoff/                   # Environment, results index, original README
```

### Experiment map

| Experiment | Configuration |
|---|---|
| F10 | [`f10_full_evigeo_v2_1_stabilized_base_1_16.yaml`](configs/experiments/f10_full_evigeo_v2_1_stabilized_base_1_16.yaml) |
| A1 | [`a1_full_no_dpr_v2_1_s2026.yaml`](configs/experiments/a1_full_no_dpr_v2_1_s2026.yaml) |
| A2 | [`a2_full_no_mab_loss_v2_1_s2026.yaml`](configs/experiments/a2_full_no_mab_loss_v2_1_s2026.yaml) |
| A3 | [`a3_full_no_sgmix_v2_1_s2026.yaml`](configs/experiments/a3_full_no_sgmix_v2_1_s2026.yaml) |
| **ProtoSMet-SSL (A4)** | [`a4_full_no_featdistill_v2_1_s2026.yaml`](configs/experiments/a4_full_no_featdistill_v2_1_s2026.yaml) |
| A5 | [`a5_full_no_sgmix_no_featdistill_v2_1_s2026.yaml`](configs/experiments/a5_full_no_sgmix_no_featdistill_v2_1_s2026.yaml) |

## Installation

The recorded environment is Ubuntu 22.04, Python 3.10, PyTorch 2.10.0+cu128, CUDA runtime 12.8 and NVIDIA A100-SXM4-80GB. The logged selected-model peak training memory was about 13.06 GB; a different GPU/driver may require adaptations. Linux with a supported NVIDIA CUDA GPU is recommended. Inference can also run on CPU via the single-image helper, but will be much slower. No GPU is needed to browse results or regenerate training-history plots.

```bash
git clone --branch unimatch-v2-evigeo --single-branch https://github.com/MahdiKhSh/Abrishami.git ProtoSMet-SSL
cd ProtoSMet-SSL
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r docs/handoff/requirements-a100.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

The requirements file captures version-pinned packages from the research environment. Local/editable and non-version-pinned entries are omitted for portability. The original server setup is in `scripts/server/01_setup_venv.sh`; inspect it before use. A clean installation on a different machine has not been independently tested. The research unit suite previously recorded 31 passing tests; reproduce locally with `python -m pytest -q tests/` if desired.

## Data and pretrained initialization

Obtain Cityscapes through its [official website](https://www.cityscapes-dataset.com/). The dataset itself is not distributed in this repository. Extract the RGB and fine annotation archives into one directory. The research code uses Cityscapes `labelTrainIds` masks (19 training classes, void = 255); if missing, generate them with the official `cityscapesscripts` package. Do not use raw `labelIds` as training IDs.

```text
cityscapes/
├── leftImg8bit/{train,val,test}/<city>/*_leftImg8bit.png
└── gtFine/{train,val}/<city>/*_gtFine_labelTrainIds.png
```

```bash
export CITYSCAPES_ROOT=/absolute/path/to/cityscapes
export OUTPUT_ROOT="$PWD/outputs"
export PRETRAINED_DIR="$PWD/pretrained"
export HF_CKPT_DIR="$PWD/official_checkpoints"
mkdir -p "$OUTPUT_ROOT" "$PRETRAINED_DIR" "$HF_CKPT_DIR" weights
# For training initialization, not required by the single-image helper:
curl --fail --location https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth -o "$PRETRAINED_DIR/dinov2_base.pth"
# Optional if labelTrainIds do not exist:
python -m pip install cityscapesscripts
CITYSCAPES_DATASET="$CITYSCAPES_ROOT" python -m cityscapesscripts.preparation.createTrainIdLabelImgs
```

Verify the official partition and data files before training:

```bash
python tools/audit_dataset.py --data-root "$CITYSCAPES_ROOT" \
  --labeled-id-path splits/cityscapes/1_16/labeled.txt \
  --unlabeled-id-path splits/cityscapes/1_16/unlabeled.txt \
  --val-id-path splits/cityscapes/val.txt --split-name 1_16 \
  --output-json "$OUTPUT_ROOT/audit_full_1_16.json"
```

For optional baseline comparison, obtain the official DINOv2-Base 1/16 checkpoint from [LiheYoung/UniMatch-V2 on Hugging Face](https://huggingface.co/LiheYoung/UniMatch-V2), and save it as `$HF_CKPT_DIR/cityscapes_unimatch_v2_1_16labels_dinov2_base.pth`.

## Download weights

See [GitHub Releases](https://github.com/MahdiKhSh/Abrishami/releases) and the [artifact inventory](docs/handoff/RESULTS_INDEX.md). The full checkpoint contains model/EMA and training state; the compact checkpoint contains only the exact EMA tensors and is preferred for inference. The release upload status is not implied by the presence of a release name. Draft releases and incomplete multipart uploads are not distribution-ready.

With GitHub CLI (`gh`) installed, authenticate if the repository is private and run:

```bash
bash tools/download_selected_weights.sh
```

The helper tries the published full-ablation releases first and the compact multipart A4 backup second. It validates the downloaded A4 file against the corresponding SHA256 manifest and refuses incomplete sets. On success the file is `weights/A4_best_ema.pth`. The script does not download Cityscapes or train a model. Manual download and part reassembly are also described in [the artifact index](docs/handoff/RESULTS_INDEX.md).

## Quick inference

Use any RGB image. No Cityscapes dataset is required for this example. Only load checkpoints from a trusted source. The helper accepts the A4 full checkpoint or a compact raw EMA state dictionary.

```bash
python tools/handoff_infer.py --image /absolute/path/to/image.png \
  --checkpoint weights/A4_best_ema.pth --device cuda \
  --output-dir demo_output
```

Outputs: `prediction_trainId.png` (class IDs 0–18), `prediction_color.png` (Cityscapes palette), `overlay.png` and `confidence.png` (maximum softmax probability mapped to 0–255). Use `--device cpu` for a slower CPU demonstration. This helper follows the tiled inference approach; the single-image example is not a benchmark.

## Full validation

Run the inference-only exporter on all 500 validation images using the selected weight file. This is evaluation of an already trained model, not new training:

```bash
export EVI_A4_CHECKPOINT="$PWD/weights/A4_best_ema.pth"
export EVI_PAPER_DEST="$PWD/paper_outputs"
python tools/paper_export_portable.py infer --models A4
python tools/paper_export_portable.py render
```

For an original full research checkpoint, the repository's evaluator can also be used:

```bash
python tools/eval_checkpoint.py \
  --config configs/experiments/a4_full_no_featdistill_v2_1_s2026.yaml \
  --checkpoint weights/A4_best_ema.pth --branch both
```

Use `--branch both` only for a full checkpoint that contains both branches; use the portable exporter for compact EMA-only weights. The portable exporter uses 798-pixel tiles, stride 532, BF16 inference and FP32 overlapping softmax averaging. The independent protocol and original training evaluator are reported separately. Consult `inference_summary.json` for the actual measured scores; numerical differences across environments are possible.

## Reproduce training

The following command is optional, for a recipient who wants to retrain A4. It is not necessary to inspect results or use the pretrained model. Set the data/initialization variables above and choose a **new** output directory to prevent automatic resumption from an unrelated checkpoint.

```bash
export CUDA_VISIBLE_DEVICES=0
python tools/train_research.py \
  --config configs/experiments/a4_full_no_featdistill_v2_1_s2026.yaml \
  --opts "seed=2026" "experiment_id=A4_reproduction_s2026" \
  "logging.save_path=$OUTPUT_ROOT/A4_reproduction_s2026"
```

Replace the YAML with another configuration from the experiment map to reproduce an ablation. Do not use the historical 10% pilot or full-v2 scripts as substitutes for the stabilized A4 configuration.

| Training parameter | Recorded setting |
|---|---|
| Encoder / decoder | DINOv2-Base / DPT |
| Training schedule | 180 epochs, polynomial LR decay (power 0.9) |
| Crop | 798 × 798 |
| Microbatch / accumulation | 2 / 4; effective 8 labeled + 8 unlabeled |
| Encoder LR / decoder multiplier | 5e-6 / 40 |
| Optimizer / weight decay | AdamW / 0.01 |
| AMP | BF16 |
| Seed / supervised criterion | 2026 / OHEM |
| Validation | 500 images, every epoch |

The experiment YAMLs are the authoritative settings. A4 took about 35.06 recorded hours on the A100 including validation. Full retraining on other hardware is not guaranteed to reproduce the same result bit-for-bit.

## Figures and diagnostics

The [results index](docs/handoff/RESULTS_INDEX.md) links to available plots, per-model CSV/JSON, and validation artifacts. Recorded epoch metrics and independent inference metrics are kept separate. The paper exporter can also regenerate training curves from the committed snapshot without GPU:

```bash
python tools/paper_export_portable.py plots
```

The portable plotting entry point automatically uses the final snapshot's epoch CSVs when the local training output directories are unavailable. PNG, PDF and SVG outputs are written to `$EVI_PAPER_DEST/figures` (default `outputs/paper_export`). For independent comparison and qualitative panels, place each model's full `best_ema.pth` in its corresponding experiment directory under `$OUTPUT_ROOT`, supply the official baseline checkpoint, and run `python tools/paper_export_portable.py infer`. The `render` mode creates figures from existing predictions without GPU. Original dataset images and labels must be obtained by the recipient under the dataset terms; local qualitative panels can be regenerated rather than redistributed.

## Research scope and attribution

- This is a research handoff and single-seed evaluation, not a claim of statistical significance or a new benchmark-wide state of the art. The selected architecture was chosen after examining validation ablations. No independent Cityscapes test-server result or multi-seed confidence interval is reported.
- Original upstream method and implementation: [UniMatch V2](https://github.com/LiheYoung/UniMatch-V2). Pretrained backbone: [DINOv2](https://github.com/facebookresearch/dinov2). Dataset: [Cityscapes](https://www.cityscapes-dataset.com/). Respect their respective licenses and dataset conditions; existing license files are retained.
- The original upstream documentation is preserved in [docs/handoff/UPSTREAM_README.md](docs/handoff/UPSTREAM_README.md). No fabricated publication DOI or acceptance status is assigned to ProtoSMet-SSL.
- Training-code provenance: `d62e2553824335389d6456e9770065d878a2935c` (lazy-import fix present during full training). Final results snapshot commit: `2471a90d81c8e269f7073d6ebc37491496b4304e`. See snapshot `provenance.json` and SHA256 manifests for split/checkpoint integrity.

**Research project: ProtoSMet-SSL — Mahdi Khori Shandiz.**
