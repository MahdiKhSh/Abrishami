# Target Server Setup Guide: Ubuntu 22.04 LTS + NVIDIA A100-SXM4-80GB

> **STRICT HARDWARE SAFETY RULE**:  
> Never execute training, evaluation, dataset audits, checkpoints, or pytest suites on the local Windows GTX 1650 (4 GB) development laptop. Every runtime step below is exclusively for the remote **Ubuntu 22.04 LTS + NVIDIA A100-SXM4-80GB** server.

---

## 1. Recommended Non-Destructive Server Directory Layout

Before creating directories, run `bash scripts/server/00_preflight_check.sh` to inspect actual mount points, existing directories, disk quotas, and active GPU jobs. Assuming `/data` is the high-capacity NVMe/SSD volume (`~2 TB`):

```text
/data/
├── projects/
│   └── UniMatch-V2-Research/          # Cloned / synced Git repository (source, configs, splits, scripts)
├── datasets/
│   └── cityscapes/                    # Official Cityscapes dataset (read-only during training!)
│       ├── leftImg8bit/
│       │   ├── train/                 # 2,975 RGB PNGs (2048 x 1024) across 18 cities
│       │   └── val/                   # 500 RGB PNGs (2048 x 1024) across 3 cities
│       └── gtFine/
│           ├── train/                 # *_gtFine_labelTrainIds.png (values in {0..18, 255})
│           └── val/                   # *_gtFine_labelTrainIds.png (values in {0..18, 255})
├── models/
│   └── unimatch_v2/
│       ├── pretrained/                # Permitted initialization encoders ONLY
│       │   ├── dinov2_small.pth       # Meta ViT-S/14 (~88 MB)
│       │   └── dinov2_base.pth        # Meta ViT-B/14 (~346 MB)
│       └── official_checkpoints/      # Official LiheYoung/UniMatch-V2 weights (for P00 eval ONLY!)
│           └── cityscapes_unimatch_v2_1_16labels_dinov2_base.pth
├── venvs/
│   └── unimatch_v2/                   # Dedicated isolated Python virtual environment
├── outputs/
│   └── unimatch_v2/                   # All experiment logs, JSONL/CSV metrics, checkpoints, plots
└── cache/
    ├── pip/                           # Isolated pip download cache (avoids filling /home quota)
    └── huggingface/                   # Isolated HF Hub cache
```

If `/data` is mounted under another path on your server (e.g., `/mnt/nvme` or `/scratch/$USER`), simply set `export DATA_BASE=/your/mount/path` — **no source code or YAML edits are required** because all configs resolve `${CITYSCAPES_ROOT}`, `${PRETRAINED_DIR}`, and `${OUTPUT_ROOT}` dynamically!

---

## 2. Cityscapes `labelTrainIds` Requirement

UniMatch V2 expects `*_gtFine_labelTrainIds.png` (19 train classes `0..18` + `255` ignore), **not** raw `*_gtFine_labelIds.png` (`0..33`).
- Option A (Official UniMatch V2 preprocessed `gtFine` archive linked in upstream `README.md`): already includes `*_gtFine_labelTrainIds.png`.
- Option B (Official `www.cityscapes-dataset.com` `gtFine_trainvaltest.zip`): run `cityscapesscripts/preparation/createTrainIdLabelImgs.py` once on the server, then verify with `python tools/audit_dataset.py` (which explicitly checks that every permitted mask contains only `{0..18, 255}`).

---

## 3. Persistent Execution via `tmux` (SSH Disconnect Protection)

All training and evaluation jobs exceeding 2 minutes must run inside a named `tmux` session on the Ubuntu server:

```bash
# Start a persistent research session
tmux new -s unimatch_v2

# Detach anytime without stopping training: press Ctrl+B, then D
# Reattach after reconnecting via SSH:
tmux attach -t unimatch_v2
```

---

## 4. Multi-Tenant GPU Etiquette Checklist

Before launching any GPU command:
1. Run `nvidia-smi` and verify `Memory-Usage` and active `Processes` on your target GPU.
2. Pin your job to the specific free A100 index via `export CUDA_VISIBLE_DEVICES=0` (or the free index).
3. Never run `kill`, `pkill`, or `fuser -k` against PIDs owned by other users or other experiments.
4. Verify at least `100 GB` free disk space on `${OUTPUT_ROOT}` (`each checkpoint set uses ~5 x 1.1 GB = ~5.5 GB`).
