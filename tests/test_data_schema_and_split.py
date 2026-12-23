"""Unit tests for label schema validation and leak-free recording-group splitting."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from armor_vision.data.schema import load_manifest, read_label_file
from armor_vision.data.split import recording_group_key, split_by_recording


def _write_synthetic_dataset(root: Path) -> Path:
    img_dir = root / "images"
    lbl_dir = root / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    entries = []
    # Create 5 distinct recordings, each with 4 frames covering all classes & colors
    for rec_idx in range(5):
        for frame_idx in range(4):
            img_name = f"rec{rec_idx}_f{frame_idx:04d}.png"
            lbl_name = f"labels/{img_name}.txt"
            Image.fromarray(np.zeros((120, 160, 3), dtype=np.uint8)).save(img_dir / img_name)
            color_id = frame_idx % 3
            class_id = frame_idx % 2
            (root / lbl_name).write_text(
                f"{color_id} {class_id} 20 20 20 60 60 60 60 20\n",
                encoding="utf-8",
            )
            entries.append({"image": img_name, "label": lbl_name, "reviewed": True})

    manifest = {
        "format": "custom-head-pixels",
        "image_root": str(img_dir),
        "point_names": ["LT", "LB", "RB", "RT"],
        "color_names": ["蓝", "红", "暗"],
        "class_names": ["3 号步兵", "前哨站"],
        "images": entries,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def test_schema_validation_rejects_bad_label(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(img_path)

    bad_lbl = tmp_path / "bad.txt"
    bad_lbl.write_text("5 0 10 10 10 50 50 50 50 10\n", encoding="utf-8")  # color_id=5 invalid
    with pytest.raises(ValueError, match="color_id"):
        read_label_file(img_path, bad_lbl)

    oob_lbl = tmp_path / "oob.txt"
    oob_lbl.write_text("0 1 -5 10 10 50 50 50 50 10\n", encoding="utf-8")
    _, _, cls_ids, col_ids, boxes, kpts, vis = read_label_file(img_path, oob_lbl)
    assert cls_ids.tolist() == [1]
    assert col_ids.tolist() == [0]
    assert vis[0].tolist() == [False, True, True, True]
    assert boxes[0, 0] == 0.0  # clipped to image left boundary


def test_recording_group_split_has_zero_leakage(tmp_path: Path):
    manifest_path = _write_synthetic_dataset(tmp_path)
    catalog = load_manifest(manifest_path)
    split = split_by_recording(catalog, val_fraction=0.2, seed=0)

    assert len(split.train) + len(split.val) == len(catalog.records) == 20
    train_keys = {recording_group_key(r) for r in split.train}
    val_keys = {recording_group_key(r) for r in split.val}
    assert train_keys.isdisjoint(val_keys)


def test_real_dataset_split_matches_legacy_baseline():
    manifest_env = os.environ.get(
        "ARMOR_MANIFEST_PATH",
        "/data/exported_dataset/yolo26n_pose_color/manifest.json",
    )
    manifest_path = Path(manifest_env)
    if not manifest_path.is_file():
        pytest.skip(f"Real dataset manifest not mounted at {manifest_path}")

    catalog = load_manifest(manifest_path)
    split = split_by_recording(catalog, val_fraction=0.2, seed=0)

    # Exact baseline contract from armor_vision_rewrite_guide.md
    assert len(catalog.records) == 6712
    assert len(split.train) == 5389
    assert len(split.val) == 1323
    assert split.train_groups.isdisjoint(split.val_groups)
