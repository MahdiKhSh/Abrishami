#!/usr/bin/env python3
"""Single RGB image inference with the selected EviGeo-SSL A4 checkpoint.

Only load trusted research checkpoints. No training or dataset access occurs.
"""
import argparse
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from evigeo.config_schema import load_experiment_config
from evigeo.models.evigeo_dpt import build_segmentor_from_config
from paper_export_portable import PALETTE, checkpoint_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=PROJECT/'configs/experiments/a4_full_no_featdistill_v2_1_s2026.yaml')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--output-dir', type=Path, default=Path('demo_output'))
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Use --device cpu or install a compatible CUDA build.')
    os.environ.setdefault('CITYSCAPES_ROOT', str(PROJECT/'cityscapes'))
    os.environ.setdefault('PRETRAINED_DIR', str(PROJECT/'pretrained'))
    cfg = load_experiment_config(args.config)
    model = build_segmentor_from_config(cfg, load_pretrained_backbone=False)
    key = checkpoint_state(torch, args.checkpoint, model)
    device = torch.device(args.device)
    model = model.to(device).eval()
    tile = int(cfg['crop_size'])
    if tile % 14:
        raise ValueError('Tile size must be divisible by 14.')
    stride = tile * 2 // 3
    arr = np.array(Image.open(args.image).convert('RGB'))
    h, w = arr.shape[:2]
    x = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device).float() / 255.0
    mu = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    sd = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    x = (x-mu)/sd
    x = F.pad(x, (0, max(0, tile-w), 0, max(0, tile-h)), mode='replicate')
    ph, pw = x.shape[-2:]
    scores = torch.zeros((19, ph, pw), dtype=torch.float32, device=device)
    counts = torch.zeros((ph, pw), dtype=torch.float32, device=device)
    def starts(n):
        return list(dict.fromkeys(list(range(0, n-tile+1, stride))+[n-tile]))
    use_bf16 = args.device == 'cuda' and torch.cuda.is_bf16_supported()
    with torch.inference_mode():
        for y in starts(ph):
            for z in starts(pw):
                ctx = torch.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
                with ctx:
                    logits = model(x[:, :, y:y+tile, z:z+tile])
                if not isinstance(logits, torch.Tensor) or logits.shape != (1, 19, tile, tile):
                    raise RuntimeError(f'Unexpected output shape: {getattr(logits, "shape", None)}')
                scores[:, y:y+tile, z:z+tile] += logits[0].float().softmax(0)
                counts[y:y+tile, z:z+tile] += 1
        confidence, pred = (scores[:, :h, :w] / counts[:h, :w]).max(0)
        pred = pred.cpu().numpy().astype(np.uint8)
        confidence = confidence.cpu().numpy()
    if not np.isfinite(confidence).all():
        raise RuntimeError('Non-finite confidence encountered.')
    color = PALETTE[pred]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred).save(args.output_dir/'prediction_trainId.png')
    Image.fromarray(color).save(args.output_dir/'prediction_color.png')
    Image.fromarray((.55*arr + .45*color).round().astype(np.uint8)).save(args.output_dir/'overlay.png')
    Image.fromarray(np.round(confidence*255).clip(0,255).astype(np.uint8)).save(args.output_dir/'confidence.png')
    print(f'Loaded EMA state: {key}; outputs: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
