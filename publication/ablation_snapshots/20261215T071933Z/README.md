# EviGeo-SSL v2.1 — Full Ablation Study

Snapshot UTC: 20261215T071933Z

## Experimental protocol

- Dataset: Cityscapes
- Official full 1/16 semi-supervised partition
- Labeled images: 186
- Unlabeled images: 2789
- Validation images: 500
- Backbone: DINOv2-Base
- Seed: 2026
- Target epochs: 180
- Target optimizer steps: 62820
- Precision: BF16
- Stabilization: enabled

## Quantitative results

| Experiment | Method | Status | Epochs | Best EMA | Best Student | Latest EMA | Delta vs F10 |
|---|---|---|---:|---:|---:|---:|---:|
| F10 | Full EviGeo-SSL v2.1 | COMPLETED | 180/180 | 84.395 | 84.186 | 83.671 | +0.000 |
| A1 | Without DPR | COMPLETED | 180/180 | 84.240 | 84.011 | 83.449 | -0.155 |
| A2 | Without MAB-Loss | COMPLETED | 180/180 | 84.191 | 83.939 | 83.573 | -0.204 |
| A3 | Without SGMix | COMPLETED | 180/180 | 84.290 | 83.964 | 83.646 | -0.105 |
| A4 | Without HR-FeatDistill | COMPLETED | 180/180 | 84.522 | 84.246 | 83.982 | +0.127 |
| A5 | Without SGMix and HR-FeatDistill | COMPLETED | 180/180 | 84.438 | 84.155 | 83.883 | +0.043 |

## Additional metrics

| Experiment | Boundary IoU | Small Object mIoU | ECE | Peak VRAM | Recorded hours |
|---|---:|---:|---:|---:|---:|
| F10 | 53.558 | 78.062 | 1.5737 | 14.574 | 37.54 |
| A1 | 53.416 | 78.275 | 1.6925 | 14.264 | 35.63 |
| A2 | 52.827 | 77.892 | 1.4900 | 14.374 | 36.38 |
| A3 | 53.208 | 77.976 | 1.4895 | 14.556 | 37.32 |
| A4 | 53.447 | 78.344 | 1.4453 | 13.060 | 35.06 |
| A5 | 53.469 | 78.439 | 1.6457 | 13.053 | 36.04 |

## Reporting notes

- Published UniMatch V2 reference: 83.600% mIoU.
- The reference is not an independently retrained baseline.
- Additional metrics are measured at the best EMA epoch.
- In-progress results are preliminary.
- Single-seed differences do not establish statistical significance.
- DPR-disabled hard mining uses the confidence-based fallback.
- F10 weights remain in the original F10 release.

## Checkpoints

https://github.com/MahdiKhSh/Abrishami/releases/tag/evigeo-v2.1-cityscapes-f10-s2026-20261206

Snapshot release:
https://github.com/MahdiKhSh/Abrishami/releases/tag/evigeo-v2.1-full-ablation-20261215T071933Z
