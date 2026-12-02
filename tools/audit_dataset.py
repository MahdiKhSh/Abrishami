#!/usr/bin/env python3
"""
Audit Cityscapes split manifests and on-disk image/mask integrity without touching unlabeled GT masks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evigeo.data.dataset_auditor import (
    EXPECTED_CITYSCAPES_SPLITS,
    audit_cityscapes_files_on_disk,
    audit_split_manifests,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Cityscapes splits and dataset files")
    parser.add_argument("--data-root", type=str, default=os.environ.get("CITYSCAPES_ROOT", "/data/datasets/cityscapes"))
    parser.add_argument("--labeled-id-path", type=str, default="splits/cityscapes/1_16/labeled.txt")
    parser.add_argument("--unlabeled-id-path", type=str, default="splits/cityscapes/1_16/unlabeled.txt")
    parser.add_argument("--val-id-path", type=str, default="splits/cityscapes/val.txt")
    parser.add_argument("--split-name", type=str, default="1_16", help="Optional split key for count verification")
    parser.add_argument("--manifests-only", action="store_true", help="Check split files without reading images")
    parser.add_argument("--max-decode-samples", type=int, default=None, help="Limit image decodes for quick checks")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    expected = None
    if args.split_name in EXPECTED_CITYSCAPES_SPLITS and "pilot" not in args.labeled_id_path:
        l_exp, u_exp = EXPECTED_CITYSCAPES_SPLITS[args.split_name]
        expected = (l_exp, u_exp, 500)

    if args.manifests_only:
        report = audit_split_manifests(
            args.labeled_id_path,
            args.unlabeled_id_path,
            args.val_id_path,
            expected_counts=expected,
        )
    else:
        report = audit_cityscapes_files_on_disk(
            data_root=args.data_root,
            labeled_path=args.labeled_id_path,
            unlabeled_path=args.unlabeled_id_path,
            val_path=args.val_id_path,
            max_decode_samples=args.max_decode_samples,
        )

    print(json.dumps(report, indent=2))
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
