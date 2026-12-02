"""Dataset, manifest split counts, zero-leakage firewall, and pilot split determinism tests."""

from __future__ import annotations

import os
import numpy as np
from PIL import Image
import pytest
import torch

from evigeo.data.dataset_auditor import audit_split_manifests
from evigeo.data.pilot_split_generator import generate_pilot_split
from evigeo.data.safe_semi_dataset import SafeSemiDataset
from evigeo.reproducibility import build_worker_init_fn


@pytest.mark.parametrize(
    "split_name,exp_l,exp_u",
    [
        ("1_16", 186, 2789),
        ("1_8", 372, 2603),
        ("1_4", 744, 2231),
        ("1_2", 1488, 1487),
    ],
)
def test_official_cityscapes_split_counts_and_zero_overlap(split_name: str, exp_l: int, exp_u: int) -> None:
    report = audit_split_manifests(
        labeled_path=f"splits/cityscapes/{split_name}/labeled.txt",
        unlabeled_path=f"splits/cityscapes/{split_name}/unlabeled.txt",
        val_path="splits/cityscapes/val.txt",
        expected_counts=(exp_l, exp_u, 500),
    )
    assert report["passed"], f"Split audit failed: {report['errors']}"
    assert report["labeled_count"] == exp_l
    assert report["unlabeled_count"] == exp_u
    assert report["val_count"] == 500


def test_pilot_split_determinism_and_firewall(tmp_path) -> None:
    out1 = tmp_path / "pilot_run1"
    out2 = tmp_path / "pilot_run2"

    m1 = generate_pilot_split(
        "splits/cityscapes/1_16/labeled.txt",
        "splits/cityscapes/1_16/unlabeled.txt",
        str(out1),
        fraction=0.10,
        seed=2026,
    )
    m2 = generate_pilot_split(
        "splits/cityscapes/1_16/labeled.txt",
        "splits/cityscapes/1_16/unlabeled.txt",
        str(out2),
        fraction=0.10,
        seed=2026,
    )

    assert m1["pilot_labeled_count"] == 19
    assert m1["pilot_unlabeled_count"] == 279
    assert m1["used_unlabeled_ground_truth"] is False
    assert m1["labeled_sha256"] == m2["labeled_sha256"]
    assert m1["unlabeled_sha256"] == m2["unlabeled_sha256"]

    # Verify unlabeled.txt has strictly 1 column (no gtFine path leaked!)
    with open(out1 / "unlabeled.txt", "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    assert len(lines) == 279
    assert all(len(ln.split()) == 1 for ln in lines)

    audit = audit_split_manifests(
        str(out1 / "labeled.txt"),
        str(out1 / "unlabeled.txt"),
        "splits/cityscapes/val.txt",
        expected_counts=(19, 279, 500),
    )
    assert audit["passed"], f"Pilot manifest audit failed: {audit['errors']}"
    assert audit["unlabeled_manifest_contains_mask_column"] is False


def test_unlabeled_annotation_firewall_and_dataset_shapes(tmp_path) -> None:
    # Build tiny synthetic Cityscapes tree where unlabeled GT mask does NOT even exist on disk!
    root = tmp_path / "cs_root"
    (root / "leftImg8bit/train/jena").mkdir(parents=True)
    (root / "gtFine/train/jena").mkdir(parents=True)

    img_arr = np.random.randint(0, 255, size=(128, 256, 3), dtype=np.uint8)
    mask_arr = np.random.randint(0, 19, size=(128, 256), dtype=np.uint8)
    mask_arr[0:10, 0:10] = 255

    Image.fromarray(img_arr).save(root / "leftImg8bit/train/jena/l0.png")
    Image.fromarray(mask_arr).save(root / "gtFine/train/jena/l0_mask.png")
    Image.fromarray(img_arr).save(root / "leftImg8bit/train/jena/u0.png")
    # Intentionally DO NOT create gtFine/train/jena/u0_mask.png — train_u must NEVER touch it!

    lab_txt = tmp_path / "labeled.txt"
    unlab_txt = tmp_path / "unlabeled_with_2cols.txt"
    lab_txt.write_text("leftImg8bit/train/jena/l0.png gtFine/train/jena/l0_mask.png\n", encoding="utf-8")
    unlab_txt.write_text("leftImg8bit/train/jena/u0.png gtFine/train/jena/NONEXISTENT_MASK.png\n", encoding="utf-8")

    ds_u = SafeSemiDataset("cityscapes", str(root), "train_u", size=112, id_path=str(unlab_txt))
    assert ds_u.has_mask_access is False
    assert ds_u.mask_paths is None
    with pytest.raises(RuntimeError, match="DATA LEAKAGE FIREWALL"):
        _ = ds_u.get_mask_path(0)

    img_w, img_s1, img_s2, ign, box1, box2 = ds_u[0]
    assert img_w.shape == (3, 112, 112)
    assert img_s1.shape == (3, 112, 112)
    assert img_s2.shape == (3, 112, 112)
    assert ign.shape == (112, 112) and ign.dtype == torch.long
    assert set(torch.unique(ign).tolist()).issubset({0, 255})
    assert box1.shape == (112, 112) and box2.shape == (112, 112)

    ds_l = SafeSemiDataset("cityscapes", str(root), "train_l", size=112, id_path=str(lab_txt), nsample=4)
    assert len(ds_l) == 4
    img_x, mask_x = ds_l[0]
    assert img_x.shape == (3, 112, 112)
    assert mask_x.shape == (112, 112) and mask_x.dtype == torch.long


def test_worker_rng_independence_and_determinism() -> None:
    fn = build_worker_init_fn(2026)
    torch.manual_seed(1000)
    fn(0)
    r0 = np.random.rand(5)

    torch.manual_seed(1001)
    fn(1)
    r1 = np.random.rand(5)
    assert not np.allclose(r0, r1), "Forked DataLoader workers produced identical NumPy streams!"
