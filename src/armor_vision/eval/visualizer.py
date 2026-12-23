"""Top-K failure & worst-corner-error visual gallery generator for qualitative inspection."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from ..data.schema import POINT_NAMES
from .metrics import ErrorSample

_COLOR_BGR = {
    0: (255, 160, 40),  # Blue
    1: (40, 60, 255),  # Red
    2: (160, 160, 160),  # Dark
}


def _draw_quad(
    canvas: np.ndarray,
    pts: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
    label: str = "",
    draw_corner_tags: bool = False,
) -> None:
    poly = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(
        canvas, [poly], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA
    )
    for idx, (x, y) in enumerate(pts):
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(canvas, (cx, cy), 3, color, -1, lineType=cv2.LINE_AA)
        if draw_corner_tags:
            cv2.putText(
                canvas,
                POINT_NAMES[idx],
                (cx + 3, cy - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )
    if label:
        x0, y0 = int(round(pts[:, 0].min())), max(16, int(round(pts[:, 1].min())) - 6)
        cv2.putText(canvas, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def _annotate_sample(sample: ErrorSample, banner: str) -> np.ndarray | None:
    img = cv2.imread(sample.image_path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    canvas = img.copy()

    # Draw ground truth in bright green
    for idx in range(len(sample.gt_pts_orig)):
        _draw_quad(
            canvas,
            sample.gt_pts_orig[idx],
            color=(0, 230, 0),
            thickness=2,
            label=f"GT c{sample.gt_cls[idx]}/k{sample.gt_color[idx]}",
        )

    # Draw predictions in color-coded palette with corner labels
    for idx in range(len(sample.pred_pts_orig)):
        col = _COLOR_BGR.get(int(sample.pred_color[idx]), (0, 255, 255))
        _draw_quad(
            canvas,
            sample.pred_pts_orig[idx],
            color=col,
            thickness=2,
            label=f"P c{sample.pred_cls[idx]}/k{sample.pred_color[idx]} {sample.pred_conf[idx]:.2f}",
            draw_corner_tags=True,
        )

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 32), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        banner,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_error_gallery(
    error_samples: Sequence[ErrorSample],
    output_dir: str | Path,
    top_k: int = 12,
) -> dict[str, list[str]]:
    """Save Top-K worst corner error, false negative, and false positive annotated images."""
    out_root = Path(output_dir)
    saved: dict[str, list[str]] = {"worst_corner": [], "false_negatives": [], "false_positives": []}

    categories = {
        "worst_corner": sorted(
            [s for s in error_samples if s.worst_corner_err_orig_px > 0.0],
            key=lambda s: -s.worst_corner_err_orig_px,
        )[:top_k],
        "false_negatives": sorted(
            [s for s in error_samples if s.fn_count > 0],
            key=lambda s: (-s.fn_count, -s.worst_corner_err_orig_px),
        )[:top_k],
        "false_positives": sorted(
            [s for s in error_samples if s.fp_count > 0],
            key=lambda s: (-s.fp_count, -s.worst_corner_err_orig_px),
        )[:top_k],
    }

    for category, items in categories.items():
        if not items:
            continue
        cat_dir = out_root / category
        cat_dir.mkdir(parents=True, exist_ok=True)
        for rank, sample in enumerate(items, 1):
            stem = Path(sample.image_path).stem
            banner = (
                f"[{category} #{rank}] {stem} | "
                f"max_err={sample.worst_corner_err_orig_px:.2f}px | "
                f"FN={sample.fn_count} FP={sample.fp_count} (GT=green)"
            )
            annotated = _annotate_sample(sample, banner)
            if annotated is None:
                continue
            out_path = cat_dir / f"{rank:02d}_{stem}.jpg"
            cv2.imwrite(str(out_path), annotated)
            saved[category].append(str(out_path))

    return saved
