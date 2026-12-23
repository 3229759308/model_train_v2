"""Pure PyTorch Dataset and variable-instance collate function for armor pose+color."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .schema import SampleRecord


class ArmorPoseColorDataset(Dataset):
    """Dataset returning RGB input tensor + clean structured per-image targets."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        transform: Callable[..., Any],
    ):
        self.records = tuple(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        image_bgr = cv2.imread(str(rec.image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"Failed to read image: {rec.image_path}")

        tensor, boxes, kpts, vis, cls_ids, col_ids, meta = self.transform(
            image_bgr,
            rec.bboxes_xyxy,
            rec.keypoints_xy,
            rec.kpt_visible,
            rec.class_ids,
            rec.color_ids,
        )

        return {
            "image": tensor,
            "bboxes": torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)),
            "keypoints": torch.from_numpy(np.ascontiguousarray(kpts, dtype=np.float32)),
            "kpt_visible": torch.from_numpy(np.ascontiguousarray(vis, dtype=bool)),
            "class_ids": torch.from_numpy(np.ascontiguousarray(cls_ids, dtype=np.int64)),
            "color_ids": torch.from_numpy(np.ascontiguousarray(col_ids, dtype=np.int64)),
            # Ground truth in original image space for exact business-metric validation
            "orig_keypoints": torch.from_numpy(
                np.ascontiguousarray(rec.keypoints_xy, dtype=np.float32)
            ),
            "orig_kpt_visible": torch.from_numpy(np.ascontiguousarray(rec.kpt_visible, dtype=bool)),
            "orig_class_ids": torch.from_numpy(np.ascontiguousarray(rec.class_ids, dtype=np.int64)),
            "orig_color_ids": torch.from_numpy(np.ascontiguousarray(rec.color_ids, dtype=np.int64)),
            "meta": {
                "image_path": str(rec.image_path),
                "orig_h": meta.orig_h,
                "orig_w": meta.orig_w,
                "input_h": meta.input_h,
                "input_w": meta.input_w,
                "scale": meta.scale,
                "pad_left": meta.pad_left,
                "pad_top": meta.pad_top,
            },
        }


def collate_armor_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack image tensors while keeping variable-count instance targets as a clean list."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    targets = [
        {
            "bboxes": item["bboxes"],
            "keypoints": item["keypoints"],
            "kpt_visible": item["kpt_visible"],
            "class_ids": item["class_ids"],
            "color_ids": item["color_ids"],
            "orig_keypoints": item["orig_keypoints"],
            "orig_kpt_visible": item["orig_kpt_visible"],
            "orig_class_ids": item["orig_class_ids"],
            "orig_color_ids": item["orig_color_ids"],
            "meta": item["meta"],
        }
        for item in batch
    ]
    return {"images": images, "targets": targets}
