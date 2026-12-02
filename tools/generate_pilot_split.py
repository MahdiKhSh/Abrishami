#!/usr/bin/env python3
"""
Deterministic, zero-leakage 10% pilot split generator CLI.
Uses city-stratified SHA-256 sampling; reads ZERO unlabeled ground-truth masks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evigeo.data.pilot_split_generator import generate_pilot_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic 10% Cityscapes pilot split")
    parser.add_argument("--split", type=str, default="1_16", choices=["1_16", "1_8", "1_4", "1_2", "1_30"])
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--splits-root", type=str, default="splits/cityscapes")
    parser.add_argument("--output-root", type=str, default="splits/cityscapes_pilot10")
    args = parser.parse_args()

    src_lab = os.path.join(args.splits_root, args.split, "labeled.txt")
    src_unlab = os.path.join(args.splits_root, args.split, "unlabeled.txt")
    out_dir = os.path.join(args.output_root, args.split)

    meta = generate_pilot_split(
        official_labeled_path=src_lab,
        official_unlabeled_path=src_unlab,
        output_dir=out_dir,
        fraction=args.fraction,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
