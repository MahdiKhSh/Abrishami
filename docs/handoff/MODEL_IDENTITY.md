# ProtoSMet-SSL

## Full research title

ProtoSMet-SSL: Prototype-Guided Structural Mixing and
Metric-Aligned Optimization for Semi-Supervised
Semantic Segmentation.

## Selected architecture

- Prototype-guided pseudo-label reliability (DPR)
- Structure-grounded mixing (SGMix)
- Metric-aligned optimization (MAB-Loss)
- Gradient and EMA stabilization
- DINOv2-Base encoder and DPT decoder

High-resolution feature distillation is disabled in
the selected architecture.

## Experiment identity

| Field | Value |
|---|---|
| Final method name | ProtoSMet-SSL |
| Selected experiment | A4 |
| Historical working name | EviGeo-SSL |
| Backbone | DINOv2-Base |
| Dataset | Cityscapes |
| Label partition | 1/16 |
| Seed | 2026 |
| Training epochs | 180 |
| Best recorded EMA mIoU | 84.522% |
| Independent validation mIoU | 84.5217% |
| Official checkpoint mIoU | 83.5165% |
| Independent improvement | +1.0052 pp |
| Published reference | 83.600% |

## Reproducibility

This naming update changes the research presentation only.
It introduces no new training result, model architecture,
checkpoint or optimization procedure.

Original experiment IDs, module names, checkpoint files,
release tags and configuration files remain unchanged.
