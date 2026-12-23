"""First-class business metrics for armor detection (aligned with legacy baseline evaluation).

Computes per-threshold (e.g. conf=0.25, 0.50, 0.70):
- Precision / Recall / F1 / TP / FP / FN
- Class accuracy and color accuracy on matched detections
- 4-corner Euclidean pixel error (Mean / Median / P90 / P95 / Max-per-object Mean)
  in both original image pixel space and model input (640px) space.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..data.schema import NUM_CLASSES, NUM_COLORS


def corners_to_xyxy(pts: np.ndarray) -> np.ndarray:
    """Convert (N, 4, 2) corner coordinates into tight (N, 4) xyxy bounding boxes."""
    if len(pts) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return np.concatenate([pts.min(axis=1), pts.max(axis=1)], axis=-1)


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute (M, N) pairwise IoU matrix for xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0.0, None) * np.clip(
        boxes_a[:, 3] - boxes_a[:, 1], 0.0, None
    )
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0.0, None) * np.clip(
        boxes_b[:, 3] - boxes_b[:, 1], 0.0, None
    )
    return inter / np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-6, None)


@dataclass(slots=True)
class ErrorSample:
    """Per-image error summary for Top-K failure visualization."""

    image_path: str
    fp_count: int
    fn_count: int
    worst_corner_err_orig_px: float
    pred_pts_orig: np.ndarray  # (M, 4, 2)
    pred_cls: np.ndarray  # (M,)
    pred_color: np.ndarray  # (M,)
    pred_conf: np.ndarray  # (M,)
    gt_pts_orig: np.ndarray  # (G, 4, 2)
    gt_vis: np.ndarray  # (G, 4)
    gt_cls: np.ndarray  # (G,)
    gt_color: np.ndarray  # (G,)


@dataclass(slots=True)
class _ThresholdState:
    conf_thres: float
    tp: int = 0
    fp: int = 0
    fn: int = 0
    cls_correct: int = 0
    color_correct: int = 0
    matched_count: int = 0
    corner_err_orig: list[float] = field(default_factory=list)
    corner_err_input: list[float] = field(default_factory=list)
    max_corner_err_orig: list[float] = field(default_factory=list)
    max_corner_err_input: list[float] = field(default_factory=list)
    error_samples: list[ErrorSample] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ThresholdMetrics:
    """Immutable computed metrics snapshot for one confidence threshold."""

    conf_thres: float
    num_images: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    cls_acc: float
    color_acc: float
    corner_mean_orig_px: float
    corner_median_orig_px: float
    corner_p90_orig_px: float
    corner_p95_orig_px: float
    max_corner_mean_orig_px: float
    corner_mean_640_px: float
    corner_median_640_px: float
    corner_p95_640_px: float
    max_corner_mean_640_px: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "conf_thres": self.conf_thres,
            "num_images": self.num_images,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "cls_acc": self.cls_acc,
            "color_acc": self.color_acc,
            "corner_mean_orig_px": self.corner_mean_orig_px,
            "corner_median_orig_px": self.corner_median_orig_px,
            "corner_p90_orig_px": self.corner_p90_orig_px,
            "corner_p95_orig_px": self.corner_p95_orig_px,
            "max_corner_mean_orig_px": self.max_corner_mean_orig_px,
            "corner_mean_640_px": self.corner_mean_640_px,
            "corner_median_640_px": self.corner_median_640_px,
            "corner_p95_640_px": self.corner_p95_640_px,
            "max_corner_mean_640_px": self.max_corner_mean_640_px,
        }


class ArmorMetricsAccumulator:
    """Streaming accumulator computing exact armor metrics across multiple confidence thresholds."""

    def __init__(
        self,
        conf_thresholds: Sequence[float] = (0.25, 0.50, 0.70),
        iou_thres: float = 0.5,
        record_errors_at: float | None = None,
    ):
        self.conf_thresholds = tuple(float(t) for t in conf_thresholds)
        self.iou_thres = float(iou_thres)
        self.record_errors_at = float(record_errors_at) if record_errors_at is not None else None
        self.reset()

    def reset(self) -> None:
        self.num_images = 0
        self._states: dict[float, _ThresholdState] = {
            t: _ThresholdState(conf_thres=t) for t in self.conf_thresholds
        }

    def update(
        self,
        pred_rows_input: np.ndarray,  # (M, 11) in model input pixel coords
        gt_pts_orig: np.ndarray,  # (G, 4, 2) in original image pixels
        gt_vis: np.ndarray,  # (G, 4) bool
        gt_cls: np.ndarray,  # (G,) int64
        gt_color: np.ndarray,  # (G,) int64
        scale: float,
        pad_xy: tuple[float, float],
        image_path: str = "",
    ) -> None:
        self.num_images += 1
        rows = np.asarray(pred_rows_input, dtype=np.float32)
        if rows.ndim == 1:
            rows = rows.reshape(-1, 11)
        gt_pts_orig = np.asarray(gt_pts_orig, dtype=np.float32).reshape(-1, 4, 2)
        gt_vis = np.asarray(gt_vis, dtype=bool).reshape(-1, 4)
        gt_cls = np.asarray(gt_cls, dtype=np.int64).reshape(-1)
        gt_color = np.asarray(gt_color, dtype=np.int64).reshape(-1)
        pad = np.asarray(pad_xy, dtype=np.float32)
        gt_boxes = corners_to_xyxy(gt_pts_orig)

        base_valid = (
            np.isfinite(rows).all(axis=1)
            & (rows[:, 8] >= 0)
            & (rows[:, 8] < NUM_CLASSES)
            & (rows[:, 9] >= 0)
            & (rows[:, 9] < NUM_COLORS)
        )
        rows = rows[base_valid]

        for conf_thres, state in self._states.items():
            sub = rows[rows[:, 10] >= conf_thres]
            if len(sub) > 1:
                sub = sub[np.argsort(-sub[:, 10])]

            pred_pts_input = sub[:, :8].reshape(-1, 4, 2)
            pred_pts_orig = (pred_pts_input - pad) / float(scale)
            pred_cls = np.rint(sub[:, 8]).astype(np.int64)
            pred_color = np.rint(sub[:, 9]).astype(np.int64)
            pred_conf = sub[:, 10].astype(np.float32)

            img_fp = 0
            img_fn = 0
            img_worst_err = 0.0

            if len(sub) == 0:
                img_fn = len(gt_cls)
                state.fn += img_fn
            elif len(gt_cls) == 0:
                img_fp = len(sub)
                state.fp += img_fp
            else:
                pred_boxes = corners_to_xyxy(pred_pts_orig)
                ious = box_iou_matrix(pred_boxes, gt_boxes)
                used_gt: set[int] = set()

                for pi in range(len(sub)):
                    best_gi = int(np.argmax(ious[pi]))
                    if ious[pi, best_gi] >= self.iou_thres and best_gi not in used_gt:
                        used_gt.add(best_gi)
                        state.tp += 1
                        state.matched_count += 1
                        if pred_cls[pi] == gt_cls[best_gi]:
                            state.cls_correct += 1
                        if pred_color[pi] == gt_color[best_gi]:
                            state.color_correct += 1
                        vis_mask = gt_vis[best_gi]
                        if vis_mask.any():
                            diff_orig = np.linalg.norm(
                                pred_pts_orig[pi, vis_mask] - gt_pts_orig[best_gi, vis_mask],
                                axis=-1,
                            )
                            diff_input = diff_orig * float(scale)
                            state.corner_err_orig.extend(diff_orig.tolist())
                            state.corner_err_input.extend(diff_input.tolist())
                            max_err = float(diff_orig.max())
                            state.max_corner_err_orig.append(max_err)
                            state.max_corner_err_input.append(float(diff_input.max()))
                            img_worst_err = max(img_worst_err, max_err)
                    else:
                        img_fp += 1
                        state.fp += 1

                img_fn = len(gt_cls) - len(used_gt)
                state.fn += img_fn

            if (
                self.record_errors_at is not None
                and abs(conf_thres - self.record_errors_at) < 1e-6
                and (img_fp > 0 or img_fn > 0 or img_worst_err > 0.0)
            ):
                state.error_samples.append(
                    ErrorSample(
                        image_path=image_path,
                        fp_count=img_fp,
                        fn_count=img_fn,
                        worst_corner_err_orig_px=img_worst_err,
                        pred_pts_orig=pred_pts_orig.copy(),
                        pred_cls=pred_cls.copy(),
                        pred_color=pred_color.copy(),
                        pred_conf=pred_conf.copy(),
                        gt_pts_orig=gt_pts_orig.copy(),
                        gt_vis=gt_vis.copy(),
                        gt_cls=gt_cls.copy(),
                        gt_color=gt_color.copy(),
                    )
                )

    def compute(self) -> dict[float, ThresholdMetrics]:
        out: dict[float, ThresholdMetrics] = {}
        for conf_thres, st in self._states.items():
            precision = st.tp / max(1, st.tp + st.fp)
            recall = st.tp / max(1, st.tp + st.fn)
            f1 = 2.0 * precision * recall / max(1e-9, precision + recall)

            ce_orig = np.asarray(st.corner_err_orig, dtype=np.float64)
            ce_in = np.asarray(st.corner_err_input, dtype=np.float64)
            mce_orig = np.asarray(st.max_corner_err_orig, dtype=np.float64)
            mce_in = np.asarray(st.max_corner_err_input, dtype=np.float64)

            out[conf_thres] = ThresholdMetrics(
                conf_thres=conf_thres,
                num_images=self.num_images,
                tp=st.tp,
                fp=st.fp,
                fn=st.fn,
                precision=precision,
                recall=recall,
                f1=f1,
                cls_acc=st.cls_correct / max(1, st.matched_count),
                color_acc=st.color_correct / max(1, st.matched_count),
                corner_mean_orig_px=float(ce_orig.mean()) if len(ce_orig) else float("nan"),
                corner_median_orig_px=float(np.median(ce_orig)) if len(ce_orig) else float("nan"),
                corner_p90_orig_px=float(np.percentile(ce_orig, 90))
                if len(ce_orig)
                else float("nan"),
                corner_p95_orig_px=float(np.percentile(ce_orig, 95))
                if len(ce_orig)
                else float("nan"),
                max_corner_mean_orig_px=float(mce_orig.mean()) if len(mce_orig) else float("nan"),
                corner_mean_640_px=float(ce_in.mean()) if len(ce_in) else float("nan"),
                corner_median_640_px=float(np.median(ce_in)) if len(ce_in) else float("nan"),
                corner_p95_640_px=float(np.percentile(ce_in, 95)) if len(ce_in) else float("nan"),
                max_corner_mean_640_px=float(mce_in.mean()) if len(mce_in) else float("nan"),
            )
        return out

    def get_error_samples(self, conf_thres: float | None = None) -> list[ErrorSample]:
        key = self.record_errors_at if conf_thres is None else float(conf_thres)
        if key is None or key not in self._states:
            return []
        return list(self._states[key].error_samples)
