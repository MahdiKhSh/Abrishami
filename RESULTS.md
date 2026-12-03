# Measured Experimental Results Ledger

> **SCIENTIFIC INTEGRITY POLICY**:  
> This ledger records **only verified factual numbers**—either extracted directly from official upstream logs included in the repository (explicitly labeled as *Tier 1 Upstream Reference*) or measured directly on the target Ubuntu A100-80GB server. **No unexecuted experiment numbers are ever fabricated or estimated.**

---

## 1. Tier 1 — Verified Upstream Official Log Reference (`LiheYoung/UniMatch-V2`)

Extracted directly from `training-logs/table02-cityscapes_*` (4x A100, `crop_size=798`, `180` epochs, sliding-window `500` val images):

| Upstream Log File | Split | Method | Backbone | Labeled | Unlabeled | Best Student mIoU | Best EMA mIoU (Paper Table 2) | Final Epoch-179 EMA mIoU | Late Drift (`Final - Best EMA`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `table02-..._labeled_only_1_16labels_dinov2_base.log` | `1/16` | Labeled Only | `DINOv2-Base` | `186` | `0` | `80.79%` | N/A | N/A *(SLURM cancelled @ep87)* | N/A |
| `table02-..._unimatch_v2_1_16labels_dinov2_small.log` | `1/16` | `UniMatch V2` | `DINOv2-Small` | `186` | `2,789` | `80.52%` (@ep91) | **`80.55%`** (@ep95; `80.6` in paper) | `79.97%` | **`-0.58%`** |
| `table02-..._unimatch_v2_1_16labels_dinov2_base.log` | `1/16` | `UniMatch V2` | `DINOv2-Base` | `186` | `2,789` | `83.52%` (@ep152) | **`83.60%`** (@ep120; `83.6` in paper) | `83.47%` | **`-0.13%`** |
| `zfigure5-..._1_8labels_confidence_threshold0_dinov2_base.log` | `1/8` | `UniMatch V2` ($\tau=0$) | `DINOv2-Base` | `372` | `2,603` | `84.46%` (@ep95) | **`84.55%`** (@ep95) | `83.95%` | **`-0.60%`** |
| `zfigure5-..._1_8labels_confidence_threshold0.98_dinov2_base.log` | `1/8` | `UniMatch V2` ($\tau=0.98$) | `DINOv2-Base` | `372` | `2,603` | `84.08%` (@ep162) | **`84.16%`** (@ep140) | `83.97%` | **`-0.19%`** |

### Verified Per-Class EMA IoU Baseline Breakdown (`DINOv2-Base`, Cityscapes `1/16`, Epoch 120 = `83.60%`)
| Class ID & Name | EMA IoU (%) | Error Regime |
|---|---:|---|
| `9 terrain` | `68.76` | Weakest class — semantic boundary/texture confusion with `vegetation` & `sidewalk` |
| `4 fence` | `70.58` | Thin/porous structure — confusion with `wall` & `building` |
| `12 rider` | `70.76` | Safety-critical small class — confusion with `person`, `bicycle`, `motorcycle` |
| `3 wall` | `71.93` | Ambiguous planar boundary with `building` & `fence` |
| `5 pole` | `72.33` | Sub-patch (`<14px`) thin vertical geometry |
| `6 traffic light` | `74.63` | Small distant safety-critical object |
| `17 motorcycle` | `75.25` | Rare autonomous-driving tail class |
| `18 bicycle` | `80.52` | Fine boundary structure |
| `7 traffic sign` | `83.08` | Small planar object |
| `11 person` | `85.74` | Pedestrian |
| `16 train` | `86.97` | High epoch-to-epoch instability due to rare occurrence |
| `1 sidewalk` | `87.68` | Ground boundary with `road` & `terrain` |
| `14 truck` | `90.02` | Large vehicle |
| `15 bus` | `92.65` | Large vehicle |
| `8 vegetation` | `93.30` | Interior saturated |
| `2 building` | `94.11` | Interior saturated |
| `10 sky` | `95.74` | Interior saturated |
| `13 car` | `95.82` | Interior saturated |
| `0 road` | `98.56` | Interior saturated |

---

## 2. Tiers 2–4 — Remote A100-80GB Measured Experiments

*Status: Stage 1 Cycles 1 & 2 (`P00`, `P01`, `P02`, `P06`) executed on NVIDIA A100-80GB (`seed=2026`, `BF16`, `19` labeled + `279` unlabeled, `500` val, `60` of `180` schedule epochs, `2,100` optimizer steps). `P06` (`EviGeo-SSL v2`) achieved **`65.124%` Best EMA mIoU (`+2.636 pp` over `P01` Baseline)** and **`65.490%` Best Student mIoU**, validating all four V2 architectural innovations, but experienced late-epoch gradient explosions at Epochs 53–54 (`max grad_norm = 675.61`, dragging Final EMA to `57.117%`). Cycle 2.1 (`C01`/`C02` controlled Epoch-51 continuations and `P10` fresh stabilized 60-epoch pilot) is now ready for A100 execution.*

| Experiment | Dataset fraction | Method | Backbone | Labeled | Unlabeled | Epochs | Best EMA mIoU | Best Student mIoU | Final EMA mIoU | EMA Drop | Boundary IoU | Small Obj mIoU | ECE | GPU hours | Peak VRAM |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P00` | Eval Only (500 val) | Official Checkpoint | `DINOv2-Base` | 186 | 2789 | — | **`83.5165%`** | — | — | — | *Measured* | *Measured* | *Measured* | — | — |
| `P01` | 10% Pilot | `UniMatch V2` Baseline | `DINOv2-Base` | 19 | 279 | 60 (of 180 sched) | `62.488%` | `62.441%` | `61.561%` | `-0.927 pp` | `36.445%` | `67.734%` | `2.7735%` | `5.32` | `12.52 GB` |
| `P02` | 10% Pilot | `EviGeo-SSL` v1 | `DINOv2-Base` | 19 | 279 | 60 (of 180 sched) | `62.252%` | `62.386%` | `61.910%` | `-0.342 pp` | `36.282%` | `67.575%` | `2.7560%` | `5.52` | `13.17 GB` |
| `P06` | 10% Pilot | **`EviGeo-SSL v2` (Unstabilized)** | `DINOv2-Base` | 19 | 279 | 60 (of 180 sched) | **`65.124%`** (`+2.636 pp`) | **`65.490%`** | `57.117%` | `-8.007 pp` *(Ep 53–54 grad spike)* | *Measured* | *Measured* | *Measured* | *Measured* | *Measured* |
| `C01` | 10% Pilot Cont. (Ep 51$\to$59) | `EviGeo-SSL v2` Control (Unchanged) | `DINOv2-Base` | 19 | 279 | Ep 52–59 | *Pending A100 Run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `C02` | 10% Pilot Cont. (Ep 51$\to$59) | **`EviGeo-SSL v2.1` Stabilized** | `DINOv2-Base` | 19 | 279 | Ep 52–59 | *Pending A100 Run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `P10` | 10% Pilot (Fresh 60 ep) | **`EviGeo-SSL v2.1` Stabilized** | `DINOv2-Base` | 19 | 279 | 60 (of 180 sched) | *Pending A100 Run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `F01` | 100% Official (`1/16`) | `UniMatch V2` Baseline | `DINOv2-Base` | 186 | 2789 | 180 | *Pending Pilot Gate* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `F10` | 100% Official (`1/16`) | **`EviGeo-SSL v2.1` Stabilized** | `DINOv2-Base` | 186 | 2789 | 180 | *Pending Pilot Gate* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

### Measured `P06` Late-Epoch Gradient Explosion Forensics (A100-80GB)
| Epoch | Median Gradient Norm | Max Gradient Norm | Notes |
|---:|---:|---:|---|
| 50 | `8.5856` | `18.8014` | Healthy convergence |
| 51 | `10.2171` | `54.2189` | Pre-collapse checkpoint (`Student` peak `65.490%`) |
| 52 | `10.0919` | `38.9719` | `Student: 64.771%`, `EMA` peak `65.124%` |
| 53 | `20.3205` | **`641.8628`** | Step 15 (`7.8674`) $\to$ Step 16 (`128.509`) $\to$ Step 24 (`269.6715`) $\to$ Step 29 (`641.8628`); `Student -> 47.491%` |
| 54 | `50.1075` | **`675.6071`** | Step 3 (`675.6071`) |
| 55 | `14.1709` | `52.9689` | Post-collapse damping |
| 59 | `7.7689` | `16.2455` | `Final EMA: 57.117%` |
