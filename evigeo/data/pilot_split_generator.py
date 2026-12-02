"""Deterministic, zero-leakage 10% pilot split generator using SHA-256 city stratification."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Tuple


def _extract_city_from_rel_img_path(img_rel_path: str) -> str:
    """
    Extract Cityscapes city folder name solely from relative image path string:
    e.g., 'leftImg8bit/train/jena/jena_000078_000019_leftImg8bit.png' -> 'jena'.
    Reads ZERO image or annotation files!
    """
    norm = img_rel_path.replace("\\", "/").strip("/")
    parts = norm.split("/")
    if len(parts) >= 3 and parts[0] == "leftImg8bit":
        return parts[2]
    if len(parts) >= 2:
        return parts[-2]
    return "unknown"


def _largest_remainder_quotas(city_counts: Dict[str, int], target_total: int) -> Dict[str, int]:
    """Allocate exact integer quotas summing to `target_total` via Hamilton's method."""
    n_all = sum(city_counts.values())
    if target_total <= 0 or target_total > n_all:
        raise ValueError(f"Invalid target_total={target_total} for total count={n_all}")

    exact = {c: (cnt * target_total) / n_all for c, cnt in city_counts.items()}
    floors = {c: int(math.floor(val)) for c, val in exact.items()}
    remainder = target_total - sum(floors.values())

    # Deterministic tie-breaking by remainder desc, then city name asc
    ranked = sorted(
        city_counts.keys(),
        key=lambda c: (-(exact[c] - floors[c]), c),
    )
    for c in ranked[:remainder]:
        floors[c] += 1
    assert sum(floors.values()) == target_total
    return floors


def _deterministic_city_stratified_select(
    lines: List[str],
    fraction: float,
    seed: int,
    strip_second_column: bool,
) -> Tuple[List[str], Dict[str, int]]:
    """
    Select `round(len(lines) * fraction)` entries deterministically across cities using
    OS/Python-version-invariant SHA-256 sorting. Never touches ground-truth files.
    """
    target_n = max(1, int(round(len(lines) * fraction)))
    by_city: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    for raw in lines:
        parts = raw.strip().split()
        if not parts:
            continue
        img_rel = parts[0]
        clean_line = img_rel if strip_second_column else raw.strip()
        city = _extract_city_from_rel_img_path(img_rel)
        digest = hashlib.sha256(f"evigeo_pilot:{seed}:{img_rel}".encode("utf-8")).hexdigest()
        by_city[city].append((digest, clean_line))

    for city in by_city:
        by_city[city].sort(key=lambda pair: pair[0])

    quotas = _largest_remainder_quotas({c: len(items) for c, items in by_city.items()}, target_n)

    selected: List[str] = []
    selected_per_city: Dict[str, int] = {}
    for city in sorted(by_city.keys()):
        q = quotas[city]
        chosen = [item[1] for item in by_city[city][:q]]
        selected.extend(chosen)
        selected_per_city[city] = len(chosen)

    assert len(selected) == target_n
    return selected, selected_per_city


def _sha256_lines(lines: List[str]) -> str:
    content = ("\n".join(lines) + "\n").encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def generate_pilot_split(
    official_labeled_path: str,
    official_unlabeled_path: str,
    output_dir: str,
    fraction: float = 0.10,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Generate deterministic pilot labeled & firewalled unlabeled manifests and save metadata.
    """
    with open(official_labeled_path, "r", encoding="utf-8") as f:
        full_labeled = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
    with open(official_unlabeled_path, "r", encoding="utf-8") as f:
        full_unlabeled = [ln.strip() for ln in f.read().splitlines() if ln.strip()]

    pilot_labeled, labeled_cities = _deterministic_city_stratified_select(
        full_labeled,
        fraction=fraction,
        seed=seed,
        strip_second_column=False,
    )
    pilot_unlabeled, unlabeled_cities = _deterministic_city_stratified_select(
        full_unlabeled,
        fraction=fraction,
        seed=seed,
        strip_second_column=True,  # FIREWALL: remove gtFine column from pilot unlabeled.txt!
    )

    # Strict non-overlap verification on image paths
    lab_imgs = {ln.split()[0] for ln in pilot_labeled}
    unlab_imgs = {ln.split()[0] for ln in pilot_unlabeled}
    overlap = lab_imgs.intersection(unlab_imgs)
    if overlap:
        raise RuntimeError(f"CRITICAL: Overlap detected between pilot labeled and unlabeled sets: {overlap}")

    os.makedirs(output_dir, exist_ok=True)
    out_labeled_path = os.path.join(output_dir, "labeled.txt")
    out_unlabeled_path = os.path.join(output_dir, "unlabeled.txt")
    out_meta_path = os.path.join(output_dir, "manifest_metadata.json")

    with open(out_labeled_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(pilot_labeled) + "\n")
    with open(out_unlabeled_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(pilot_unlabeled) + "\n")

    metadata: Dict[str, Any] = {
        "generator": "evigeo.data.pilot_split_generator",
        "sampling_method": "city_stratified_hamilton_sha256",
        "used_unlabeled_ground_truth": False,
        "unlabeled_manifest_stripped_of_mask_paths": True,
        "seed": seed,
        "fraction": fraction,
        "source_labeled_path": official_labeled_path,
        "source_unlabeled_path": official_unlabeled_path,
        "source_labeled_count": len(full_labeled),
        "source_unlabeled_count": len(full_unlabeled),
        "pilot_labeled_count": len(pilot_labeled),
        "pilot_unlabeled_count": len(pilot_unlabeled),
        "pilot_total_count": len(pilot_labeled) + len(pilot_unlabeled),
        "pilot_labeled_ratio": round(len(pilot_labeled) / (len(pilot_labeled) + len(pilot_unlabeled)), 6),
        "source_labeled_ratio": round(len(full_labeled) / (len(full_labeled) + len(full_unlabeled)), 6),
        "labeled_sha256": _sha256_lines(pilot_labeled),
        "unlabeled_sha256": _sha256_lines(pilot_unlabeled),
        "labeled_per_city": labeled_cities,
        "unlabeled_per_city": unlabeled_cities,
    }

    with open(out_meta_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(metadata, f, indent=2)

    return metadata
