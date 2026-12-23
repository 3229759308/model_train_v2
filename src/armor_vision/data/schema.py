"""Single source of truth for armor dataset contracts, schema, and label I/O."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

POINT_NAMES: tuple[str, ...] = ("LT", "LB", "RB", "RT")
CLASS_NAMES: tuple[str, ...] = ("3 号步兵", "前哨站")
COLOR_NAMES: tuple[str, ...] = ("蓝", "红", "暗")

NUM_CORNERS: int = len(POINT_NAMES)
NUM_CLASSES: int = len(CLASS_NAMES)
NUM_COLORS: int = len(COLOR_NAMES)

# Horizontal flip corner permutation: LT <-> RT, LB <-> RB
HFLIP_CORNER_INDICES: tuple[int, ...] = (3, 2, 1, 0)

# Unified 11-column deployment contract (model input pixel coordinates)
OUTPUT_FIELDS: tuple[str, ...] = (
    "xLT",
    "yLT",
    "xLB",
    "yLB",
    "xRB",
    "yRB",
    "xRT",
    "yRT",
    "class_id",
    "color_id",
    "confidence",
)

LETTERBOX_PAD_VALUE: int = 114


@dataclass(frozen=True, slots=True)
class SampleRecord:
    """Validated image sample and its ground-truth armor annotations in original pixels."""

    image_path: Path
    label_path: Path
    relative_image: Path
    width: int
    height: int
    class_ids: np.ndarray  # (N,) int64
    color_ids: np.ndarray  # (N,) int64
    bboxes_xyxy: np.ndarray  # (N, 4) float32 clipped to [0, W] x [0, H]
    keypoints_xy: np.ndarray  # (N, 4, 2) float32 in original pixel coords
    kpt_visible: np.ndarray  # (N, 4) bool (True if within image bounds)
    reviewed: bool = False


@dataclass(frozen=True, slots=True)
class DatasetCatalog:
    """Full parsed manifest catalog before train/val splitting."""

    manifest_path: Path
    image_root: Path
    class_names: tuple[str, ...]
    color_names: tuple[str, ...]
    point_names: tuple[str, ...]
    records: tuple[SampleRecord, ...]


def resolve_image_root(
    manifest_path: Path,
    manifest_image_root: str,
    image_root_override: str | Path | None = None,
) -> Path:
    """Resolve image_root with explicit override, env var, manifest path, and safe fallbacks."""
    candidates: list[Path] = []
    if image_root_override is not None and str(image_root_override).strip():
        candidates.append(Path(image_root_override))

    # Standard manifest-relative or absolute resolution takes precedence over env fallback
    candidates.append(manifest_path.parent / manifest_image_root)

    env_override = os.environ.get("ARMOR_IMAGE_ROOT", "").strip()
    if env_override:
        candidates.append(Path(env_override))

    # Fallback when manifest contains a legacy container path like /workspace/data/needed label
    raw_root = Path(manifest_image_root)
    if raw_root.is_absolute():
        parts = raw_root.parts
        if "data" in parts:
            data_idx = parts.index("data")
            tail = Path(*parts[data_idx:])
            candidates.extend(parent / tail for parent in manifest_path.parents)

    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve(strict=True)

    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Unable to locate dataset image_root for manifest {manifest_path}. Tried: {tried}"
    )


def read_label_file(
    image_path: Path,
    annotation_path: Path,
    image_size: tuple[int, int] | None = None,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse and validate a single 10-column armor label file.

    Format per non-empty line:
        color_id class_id xLT yLT xLB yLB xRB yRB xRT yRT
    Coordinates are in original image pixels. Out-of-bounds corners are marked invisible.
    """
    if image_size is None:
        with Image.open(image_path) as im:
            width, height = im.size
    else:
        width, height = image_size

    size = np.array([width, height], dtype=np.float64)
    classes: list[int] = []
    colors: list[int] = []
    boxes: list[np.ndarray] = []
    keypoints: list[np.ndarray] = []
    visibilities: list[np.ndarray] = []

    text = annotation_path.read_text(encoding="utf-8")
    for line_num, raw_line in enumerate(text.splitlines(), 1):
        fields = raw_line.split()
        if not fields:
            continue
        try:
            if len(fields) != 10:
                raise ValueError("expected color_id, class_id and four x/y pairs (10 fields)")
            color_id, class_id = int(fields[0]), int(fields[1])
            points = np.array([float(v) for v in fields[2:]], dtype=np.float64).reshape(4, 2)
            if not (0 <= class_id < NUM_CLASSES):
                raise ValueError(f"class_id {class_id} out of range [0, {NUM_CLASSES})")
            if not (0 <= color_id < NUM_COLORS):
                raise ValueError(f"color_id {color_id} out of range [0, {NUM_COLORS})")
            if not np.isfinite(points).all():
                raise ValueError("nonfinite keypoint coordinate")
            lower = points.min(axis=0).clip(0.0, size)
            upper = points.max(axis=0).clip(0.0, size)
            if np.any(upper <= lower):
                raise ValueError("empty bounding box after clipping to image bounds")
        except ValueError as exc:
            raise ValueError(f"{annotation_path}:{line_num}: {exc}") from exc

        visible = ((points >= 0.0) & (points <= size)).all(axis=1)
        classes.append(class_id)
        colors.append(color_id)
        boxes.append(np.concatenate([lower, upper]).astype(np.float32))
        keypoints.append(points.astype(np.float32))
        visibilities.append(visible.astype(bool))

    if not classes:
        return (
            width,
            height,
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, NUM_CORNERS, 2), dtype=np.float32),
            np.zeros((0, NUM_CORNERS), dtype=bool),
        )

    return (
        width,
        height,
        np.asarray(classes, dtype=np.int64),
        np.asarray(colors, dtype=np.int64),
        np.stack(boxes, axis=0).astype(np.float32),
        np.stack(keypoints, axis=0).astype(np.float32),
        np.stack(visibilities, axis=0).astype(bool),
    )


def load_manifest(
    manifest_path: str | Path,
    image_root_override: str | Path | None = None,
) -> DatasetCatalog:
    """Load and validate the dataset manifest and every sample annotation."""
    manifest_file = Path(manifest_path).expanduser().resolve(strict=True)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    class_names = tuple(manifest["class_names"])
    color_names = tuple(manifest["color_names"])
    point_names = tuple(manifest["point_names"])

    if len(class_names) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes, got {class_names}")
    if len(color_names) != NUM_COLORS:
        raise ValueError(f"Expected {NUM_COLORS} colors, got {color_names}")
    if point_names != POINT_NAMES:
        raise ValueError(f"Expected point_names={POINT_NAMES}, got {point_names}")

    image_root = resolve_image_root(manifest_file, manifest["image_root"], image_root_override)

    seen_images: set[Path] = set()
    records: list[SampleRecord] = []
    for entry in manifest["images"]:
        image_path = (image_root / entry["image"]).resolve(strict=True)
        label_path = (manifest_file.parent / entry["label"]).resolve(strict=True)
        if not image_path.is_relative_to(image_root):
            raise ValueError(f"Image escapes image_root: {entry}")
        if not label_path.is_relative_to(manifest_file.parent):
            raise ValueError(f"Label escapes manifest dir: {entry}")
        if image_path in seen_images:
            raise ValueError(f"Duplicate image entry in manifest: {image_path}")
        seen_images.add(image_path)

        width, height, cls_ids, col_ids, boxes, kpts, vis = read_label_file(image_path, label_path)
        records.append(
            SampleRecord(
                image_path=image_path,
                label_path=label_path,
                relative_image=image_path.relative_to(image_root),
                width=width,
                height=height,
                class_ids=cls_ids,
                color_ids=col_ids,
                bboxes_xyxy=boxes,
                keypoints_xy=kpts,
                kpt_visible=vis,
                reviewed=bool(entry.get("reviewed", False)),
            )
        )

    return DatasetCatalog(
        manifest_path=manifest_file,
        image_root=image_root,
        class_names=class_names,
        color_names=color_names,
        point_names=point_names,
        records=tuple(records),
    )
