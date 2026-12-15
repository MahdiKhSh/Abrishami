# ProtoSMet-SSL — Results and Downloadable Artifacts

## Recorded results (all completed)

[Final report](../../publication/ablation_snapshots/20261215T071933Z/README.md) · [CSV](../../publication/ablation_snapshots/20261215T071933Z/all_results.csv) · [JSON](../../publication/ablation_snapshots/20261215T071933Z/all_results.json) · [Training log](../../publication/ablation_snapshots/20261215T071933Z/training_epoch_log.txt) · [Provenance](../../publication/ablation_snapshots/20261215T071933Z/provenance.json)

| Experiment | Epoch history | Summary | Config |
|---|---|---|---|
| F10 | [CSV](../../publication/ablation_snapshots/20261215T071933Z/F10/metrics_epoch.csv) | [JSON](../../publication/ablation_snapshots/20261215T071933Z/F10/summary.json) | [YAML](../../publication/ablation_snapshots/20261215T071933Z/F10/experiment.yaml) |
| A1 | [CSV](../../publication/ablation_snapshots/20261215T071933Z/A1/metrics_epoch.csv) | [JSON](../../publication/ablation_snapshots/20261215T071933Z/A1/summary.json) | [YAML](../../publication/ablation_snapshots/20261215T071933Z/A1/experiment.yaml) |
| A2 | [CSV](../../publication/ablation_snapshots/20261215T071933Z/A2/metrics_epoch.csv) | [JSON](../../publication/ablation_snapshots/20261215T071933Z/A2/summary.json) | [YAML](../../publication/ablation_snapshots/20261215T071933Z/A2/experiment.yaml) |
| A3 | [CSV](../../publication/ablation_snapshots/20261215T071933Z/A3/metrics_epoch.csv) | [JSON](../../publication/ablation_snapshots/20261215T071933Z/A3/summary.json) | [YAML](../../publication/ablation_snapshots/20261215T071933Z/A3/experiment.yaml) |
| **ProtoSMet-SSL (Ours / A4)** | [CSV](../../publication/ablation_snapshots/20261215T071933Z/A4/metrics_epoch.csv) | [JSON](../../publication/ablation_snapshots/20261215T071933Z/A4/summary.json) | [YAML](../../publication/ablation_snapshots/20261215T071933Z/A4/experiment.yaml) |
| A5 | [CSV](../../publication/ablation_snapshots/20261215T071933Z/A5/metrics_epoch.csv) | [JSON](../../publication/ablation_snapshots/20261215T071933Z/A5/summary.json) | [YAML](../../publication/ablation_snapshots/20261215T071933Z/A5/experiment.yaml) |

## Independent validation results

Only models with a completed 500-image inference summary are listed. This section can be refreshed by the installer after additional existing-checkpoint inference finishes. The original training-evaluator numbers remain in the main README.

| Model | mIoU (%) | Pixel accuracy (%) | ECE (%) | Artifacts |
|---|---:|---:|---:|---|
| Baseline | 83.516505 | 96.871988 | 1.898111 | [Summary](validation/Baseline/inference_summary.json) · [Class IoU](validation/Baseline/per_class.csv) · [Image scores](validation/Baseline/per_image.csv) · [Calibration](validation/Baseline/calibration.csv) · [Confusion](validation/Baseline/confusion.npy) |
| F10 | 84.394895 | 97.045794 | 1.573764 | [Summary](validation/F10/inference_summary.json) · [Class IoU](validation/F10/per_class.csv) · [Image scores](validation/F10/per_image.csv) · [Calibration](validation/F10/calibration.csv) · [Confusion](validation/F10/confusion.npy) |
| A1 | 84.240011 | 96.994749 | 1.692528 | [Summary](validation/A1/inference_summary.json) · [Class IoU](validation/A1/per_class.csv) · [Image scores](validation/A1/per_image.csv) · [Calibration](validation/A1/calibration.csv) · [Confusion](validation/A1/confusion.npy) |
| A2 | 84.191770 | 97.031150 | 1.489969 | [Summary](validation/A2/inference_summary.json) · [Class IoU](validation/A2/per_class.csv) · [Image scores](validation/A2/per_image.csv) · [Calibration](validation/A2/calibration.csv) · [Confusion](validation/A2/confusion.npy) |
| A3 | 84.289344 | 97.024164 | 1.489478 | [Summary](validation/A3/inference_summary.json) · [Class IoU](validation/A3/per_class.csv) · [Image scores](validation/A3/per_image.csv) · [Calibration](validation/A3/calibration.csv) · [Confusion](validation/A3/confusion.npy) |
| **ProtoSMet-SSL (Ours / A4)** | 84.521683 | 97.070480 | 1.445262 | [Summary](validation/A4/inference_summary.json) · [Class IoU](validation/A4/per_class.csv) · [Image scores](validation/A4/per_image.csv) · [Calibration](validation/A4/calibration.csv) · [Confusion](validation/A4/confusion.npy) |
| A5 | 84.438299 | 96.974405 | 1.645711 | [Summary](validation/A5/inference_summary.json) · [Class IoU](validation/A5/per_class.csv) · [Image scores](validation/A5/per_image.csv) · [Calibration](validation/A5/calibration.csv) · [Confusion](validation/A5/confusion.npy) |

## Figures

A4 denotes the selected ProtoSMet-SSL model. Historical experiment identifiers are preserved.

Vector formats are available where generated. Raw Cityscapes images and ground truth are excluded.

- ablation delta: [PNG](figures/ablation_delta.png) · [PDF](figures/ablation_delta.pdf) · [SVG](figures/ablation_delta.svg)
- cityscapes legend: [PNG](figures/cityscapes_legend.png) · [PDF](figures/cityscapes_legend.pdf) · [SVG](figures/cityscapes_legend.svg)
- comparison best ema: [PNG](figures/comparison_best_ema.png) · [PDF](figures/comparison_best_ema.pdf) · [SVG](figures/comparison_best_ema.svg)
- comparison boundary at best: [PNG](figures/comparison_boundary_at_best.png) · [PDF](figures/comparison_boundary_at_best.pdf) · [SVG](figures/comparison_boundary_at_best.svg)
- comparison ece at best: [PNG](figures/comparison_ece_at_best.png) · [PDF](figures/comparison_ece_at_best.pdf) · [SVG](figures/comparison_ece_at_best.svg)
- comparison final ema: [PNG](figures/comparison_final_ema.png) · [PDF](figures/comparison_final_ema.pdf) · [SVG](figures/comparison_final_ema.svg)
- comparison hours: [PNG](figures/comparison_hours.png) · [PDF](figures/comparison_hours.pdf) · [SVG](figures/comparison_hours.svg)
- comparison peak vram: [PNG](figures/comparison_peak_vram.png) · [PDF](figures/comparison_peak_vram.pdf) · [SVG](figures/comparison_peak_vram.svg)
- comparison small at best: [PNG](figures/comparison_small_at_best.png) · [PDF](figures/comparison_small_at_best.pdf) · [SVG](figures/comparison_small_at_best.svg)
- inference a4 vs baseline class delta: [PNG](figures/inference_a4_vs_baseline_class_delta.png) · [PDF](figures/inference_a4_vs_baseline_class_delta.pdf) · [SVG](figures/inference_a4_vs_baseline_class_delta.svg)
- inference class iou heatmap: [PNG](figures/inference_class_iou_heatmap.png) · [PDF](figures/inference_class_iou_heatmap.pdf) · [SVG](figures/inference_class_iou_heatmap.svg)
- inference confusion A1: [PNG](figures/inference_confusion_A1.png) · [PDF](figures/inference_confusion_A1.pdf) · [SVG](figures/inference_confusion_A1.svg)
- inference confusion A2: [PNG](figures/inference_confusion_A2.png) · [PDF](figures/inference_confusion_A2.pdf) · [SVG](figures/inference_confusion_A2.svg)
- inference confusion A3: [PNG](figures/inference_confusion_A3.png) · [PDF](figures/inference_confusion_A3.pdf) · [SVG](figures/inference_confusion_A3.svg)
- inference confusion A4: [PNG](figures/inference_confusion_A4.png) · [PDF](figures/inference_confusion_A4.pdf) · [SVG](figures/inference_confusion_A4.svg)
- inference confusion A5: [PNG](figures/inference_confusion_A5.png) · [PDF](figures/inference_confusion_A5.pdf) · [SVG](figures/inference_confusion_A5.svg)
- inference confusion Baseline: [PNG](figures/inference_confusion_Baseline.png) · [PDF](figures/inference_confusion_Baseline.pdf) · [SVG](figures/inference_confusion_Baseline.svg)
- inference confusion F10: [PNG](figures/inference_confusion_F10.png) · [PDF](figures/inference_confusion_F10.pdf) · [SVG](figures/inference_confusion_F10.svg)
- inference reliability: [PNG](figures/inference_reliability.png) · [PDF](figures/inference_reliability.pdf) · [SVG](figures/inference_reliability.svg)
- qualitative prediction masks: [PNG](figures/qualitative_prediction_masks.png)
- recorded ema boundary iou: [PNG](figures/recorded_ema_boundary_iou.png) · [PDF](figures/recorded_ema_boundary_iou.pdf) · [SVG](figures/recorded_ema_boundary_iou.svg)
- recorded ema ece: [PNG](figures/recorded_ema_ece.png) · [PDF](figures/recorded_ema_ece.pdf) · [SVG](figures/recorded_ema_ece.svg)
- recorded ema miou: [PNG](figures/recorded_ema_miou.png) · [PDF](figures/recorded_ema_miou.pdf) · [SVG](figures/recorded_ema_miou.svg)
- recorded ema small obj miou: [PNG](figures/recorded_ema_small_obj_miou.png) · [PDF](figures/recorded_ema_small_obj_miou.pdf) · [SVG](figures/recorded_ema_small_obj_miou.svg)
- recorded grad norm post max: [PNG](figures/recorded_grad_norm_post_max.png) · [PDF](figures/recorded_grad_norm_post_max.pdf) · [SVG](figures/recorded_grad_norm_post_max.svg)
- recorded grad norm post median: [PNG](figures/recorded_grad_norm_post_median.png) · [PDF](figures/recorded_grad_norm_post_median.pdf) · [SVG](figures/recorded_grad_norm_post_median.svg)
- recorded grad norm pre max: [PNG](figures/recorded_grad_norm_pre_max.png) · [PDF](figures/recorded_grad_norm_pre_max.pdf) · [SVG](figures/recorded_grad_norm_pre_max.svg)
- recorded grad norm pre median: [PNG](figures/recorded_grad_norm_pre_median.png) · [PDF](figures/recorded_grad_norm_pre_median.pdf) · [SVG](figures/recorded_grad_norm_pre_median.svg)
- recorded loss total: [PNG](figures/recorded_loss_total.png) · [PDF](figures/recorded_loss_total.pdf) · [SVG](figures/recorded_loss_total.svg)
- recorded mask accept ratio: [PNG](figures/recorded_mask_accept_ratio.png) · [PDF](figures/recorded_mask_accept_ratio.pdf) · [SVG](figures/recorded_mask_accept_ratio.svg)
- recorded student miou: [PNG](figures/recorded_student_miou.png) · [PDF](figures/recorded_student_miou.pdf) · [SVG](figures/recorded_student_miou.svg)

## Tables

- [inference_only_summary.csv](tables/inference_only_summary.csv)
- [inference_per_class.csv](tables/inference_per_class.csv)
- [recorded_full_results.csv](tables/recorded_full_results.csv)

## Checkpoint releases

Use the [Releases page](https://github.com/MahdiKhSh/Abrishami/releases) to inspect currently published assets. A listed tag or draft is not evidence of a completed upload.

| Release | Intended contents |
|---|---|
| [F10 original release](https://github.com/MahdiKhSh/Abrishami/releases/tag/evigeo-v2.1-cityscapes-f10-s2026-20261206) | F10 full EMA and Student checkpoints |
| [Final full ablation release](https://github.com/MahdiKhSh/Abrishami/releases/tag/evigeo-v2.1-full-ablation-20261215T071933Z) | A1–A5 best full EMA and Student checkpoints |
| [Priority paper backup](https://github.com/MahdiKhSh/Abrishami/releases/tag/evigeo-paper-backup-20261215) | Compact EMA checkpoints, generated predictions and backup archives, as uploaded |

For the compact A4 release, download the `.sha256`, `.parts.sha256` (if split) and all numbered `.partNNNN` assets. The helper `bash tools/download_selected_weights.sh` checks the part and reconstructed-file manifests. A manual Linux reassembly is `sha256sum -c A4_best_ema_inference.pth.parts.sha256`, then `cat A4_best_ema_inference.pth.part[0-9]* > A4_best_ema_inference.pth`, then `sha256sum -c A4_best_ema_inference.pth.sha256`. Do not run the manual reassembly until every numbered part is present.

## Reproduction resources

[Pinned packages](requirements-a100.txt) · [Original README archive](UPSTREAM_README.md) · [Main README](../../README.md).

[Historical A100 ablation runner](historical_full_ablation_runner.sh) is archived for provenance only; it uses the original server paths and should not be used as a portable launcher. Follow the main README for a fresh run.
