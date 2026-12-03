#!/usr/bin/env python3
"""
Main CLI entrypoint for Stage 1 (10% Pilot), Ablation, and Stage 2 (100% Full) training.
NOTE: Execute ONLY on the remote Ubuntu A100 server (NEVER on the local GTX 1650 laptop).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evigeo.config_schema import load_experiment_config
from evigeo.engine.trainer import SemiSegResearchTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train UniMatch V2 Baseline or EviGeo-SSL")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML experiment config")
    parser.add_argument("--max-epochs", type=int, default=None, help="Optional epoch cap for smoke/pilot runs")
    parser.add_argument("--max-opt-steps", type=int, default=None, help="Optional optimizer steps cap per epoch")
    parser.add_argument("--skip-val", action="store_true", help="Skip validation during quick iteration smoke tests")
    parser.add_argument("--allow-config-override", action="store_true", help="Permit resuming with modified config")
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional external checkpoint (.pth) to seed an isolated continuation experiment cleanly",
    )
    parser.add_argument("--opts", nargs="*", default=None, help="Dot-path key=val config overrides")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config, cli_overrides=args.opts)
    trainer = SemiSegResearchTrainer(
        cfg,
        max_epochs_override=args.max_epochs,
        max_opt_steps_per_epoch=args.max_opt_steps,
        allow_config_override=args.allow_config_override,
        skip_val=args.skip_val,
        resume_from_checkpoint=args.resume_from,
    )
    summary = trainer.train()
    print("Training run completed. Final summary:")
    print(json.dumps({k: v for k, v in summary.items() if k != "ema_class_iou"}, indent=2))


if __name__ == "__main__":
    main()
