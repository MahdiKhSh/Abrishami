"""Comprehensive Cityscapes split & dataset integrity auditor with zero-leakage guarantees."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Set

import numpy as np
from PIL import Image

from evigeo.config_schema import compute_file_sha256


EXPECTED_CITYSCAPES_SPLITS = {
    "1_16": (186, 2789),
    "1_8": (372, 2603),
    "1_4": (744, 2231),
    "1_2": (1488, 1487),
    "1_30": (100, 2875),
}


def _read_manifest_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f.read().splitlines() if ln.strip()]


def audit_split_manifests(
    labeled_path: str,
    unlabeled_path: str,
    val_path: str,
    expected_counts: Optional[tuple[int, int, int]] = None,
) -> Dict[str, Any]:
    """
    Verify split uniqueness, zero overlap (labeled vs unlabeled, train vs val), and SHA-256 hashes.
    """
    lab_lines = _read_manifest_lines(labeled_path)
    unlab_lines = _read_manifest_lines(unlabeled_path)
    val_lines = _read_manifest_lines(val_path)

    lab_imgs = [ln.split()[0] for ln in lab_lines]
    unlab_imgs = [ln.split()[0] for ln in unlab_lines]
    val_imgs = [ln.split()[0] for ln in val_lines]

    lab_set: Set[str] = set(lab_imgs)
    unlab_set: Set[str] = set(unlab_imgs)
    val_set: Set[str] = set(val_imgs)

    unlab_has_second_col = any(len(ln.split()) > 1 for ln in unlab_lines)

    errors: List[str] = []
    if len(lab_set) != len(lab_imgs):
        errors.append(f"Duplicate entries in labeled manifest ({len(lab_imgs)} vs {len(lab_set)} unique)")
    if len(unlab_set) != len(unlab_imgs):
        errors.append(f"Duplicate entries in unlabeled manifest ({len(unlab_imgs)} vs {len(unlab_set)} unique)")
    if len(val_set) != len(val_imgs):
        errors.append(f"Duplicate entries in val manifest ({len(val_imgs)} vs {len(val_set)} unique)")

    overlap_lu = lab_set.intersection(unlab_set)
    if overlap_lu:
        errors.append(f"DATA LEAKAGE: {len(overlap_lu)} images overlap between labeled and unlabeled!")

    overlap_tv = (lab_set | unlab_set).intersection(val_set)
    if overlap_tv:
        errors.append(f"DATA LEAKAGE: {len(overlap_tv)} images overlap between train and val!")

    if expected_counts is not None:
        exp_l, exp_u, exp_v = expected_counts
        if len(lab_lines) != exp_l:
            errors.append(f"Labeled count {len(lab_lines)} != expected {exp_l}")
        if len(unlab_lines) != exp_u:
            errors.append(f"Unlabeled count {len(unlab_lines)} != expected {exp_u}")
        if len(val_lines) != exp_v:
            errors.append(f"Val count {len(val_lines)} != expected {exp_v}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "labeled_count": len(lab_lines),
        "unlabeled_count": len(unlab_lines),
        "val_count": len(val_lines),
        "unlabeled_manifest_contains_mask_column": unlab_has_second_col,
        "labeled_sha256": compute_file_sha256(labeled_path),
        "unlabeled_sha256": compute_file_sha256(unlabeled_path),
        "val_sha256": compute_file_sha256(val_path),
    }


def audit_cityscapes_files_on_disk(
    data_root: str,
    labeled_path: str,
    unlabeled_path: str,
    val_path: str,
    nclass: int = 19,
    ignore_index: int = 255,
    max_decode_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Verify Cityscapes files exist and decode cleanly on the target Linux server.
    CRITICAL: Never opens or inspects ground-truth masks for unlabeled images!
    """
    report = audit_split_manifests(labeled_path, unlabeled_path, val_path)
    errors: List[str] = list(report["errors"])

    lab_lines = _read_manifest_lines(labeled_path)
    unlab_lines = _read_manifest_lines(unlabeled_path)
    val_lines = _read_manifest_lines(val_path)

    valid_label_values = set(range(nclass)) | {ignore_index}

    # 1. Check existence of all referenced files (images + ONLY permitted labeled/val masks!)
    missing_files: List[str] = []
    for ln in lab_lines + val_lines:
        img_rel, mask_rel = ln.split()[0], ln.split()[1]
        for rel in (img_rel, mask_rel):
            full = os.path.join(data_root, rel)
            if not os.path.isfile(full):
                missing_files.append(rel)

    for ln in unlab_lines:
        img_rel = ln.split()[0]  # Firewall: ONLY check RGB image for unlabeled split!
        full = os.path.join(data_root, img_rel)
        if not os.path.isfile(full):
            missing_files.append(img_rel)

    if missing_files:
        errors.append(f"Missing {len(missing_files)} files under {data_root} (e.g., {missing_files[:3]})")
        report["passed"] = False
        report["errors"] = errors
        report["missing_file_count"] = len(missing_files)
        return report

    # 2. Decode and verify image sizes + permitted mask class IDs
    labeled_and_val = lab_lines + val_lines
    if max_decode_samples is not None:
        labeled_and_val = labeled_and_val[:max_decode_samples]
        unlab_subset = unlab_lines[:max_decode_samples]
    else:
        unlab_subset = unlab_lines

    observed_classes: Set[int] = set()
    bad_shapes = 0
    invalid_mask_ids: Set[int] = set()

    for ln in labeled_and_val:
        img_rel, mask_rel = ln.split()[0], ln.split()[1]
        with Image.open(os.path.join(data_root, img_rel)) as im:
            w, h = im.size
            if (w, h) != (2048, 1024):
                bad_shapes += 1
        with Image.open(os.path.join(data_root, mask_rel)) as mk:
            arr = np.array(mk, dtype=np.uint8)
            if arr.shape != (1024, 2048):
                bad_shapes += 1
            uniq = set(np.unique(arr).tolist())
            observed_classes.update(uniq - {ignore_index})
            extra = uniq - valid_label_values
            if extra:
                invalid_mask_ids.update(extra)

    for ln in unlab_subset:
        img_rel = ln.split()[0]
        with Image.open(os.path.join(data_root, img_rel)) as im:
            w, h = im.size
            if (w, h) != (2048, 1024):
                bad_shapes += 1

    if bad_shapes > 0:
        errors.append(f"Detected {bad_shapes} images/masks with resolution != 2048x1024")
    if invalid_mask_ids:
        errors.append(f"Detected out-of-domain label IDs in masks: {sorted(invalid_mask_ids)} (did you pass labelIds instead of labelTrainIds?)")

    report["passed"] = len(errors) == 0
    report["errors"] = errors
    report["missing_file_count"] = 0
    report["observed_permitted_classes"] = sorted(observed_classes)
    return report
