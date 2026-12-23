"""Unified decoding and NMS shared across training validation, offline eval, and ONNX/OV export.

Key deployment guarantee:
- `decode_single_fast_nms` operates on static batch=1 using `topk` + 1D `index_select` (ONNX `Gather`
  on axis=0) and vectorized KxK Fast-NMS. It emits ZERO `GatherElements` or `ScatterND` ops and
  produces the exact `[1, max_det, 11]` contract expected by `video_player` and RMCS:
      xLT, yLT, xLB, yLB, xRB, yRB, xRT, yRT, class_id, color_id, confidence
"""

from __future__ import annotations

import torch
from torch import Tensor
from torchvision.ops import nms as tv_nms

from .interfaces import HeadOutputs


def _pairwise_iou_static(boxes: Tensor, eps: float = 1e-6) -> Tensor:
    """Pairwise IoU for static (K, 4) xyxy boxes using pure OpenVINO-friendly elementwise ops."""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    inter_x1 = torch.maximum(x1.unsqueeze(1), x1.unsqueeze(0))
    inter_y1 = torch.maximum(y1.unsqueeze(1), y1.unsqueeze(0))
    inter_x2 = torch.minimum(x2.unsqueeze(1), x2.unsqueeze(0))
    inter_y2 = torch.minimum(y2.unsqueeze(1), y2.unsqueeze(0))

    inter_w = torch.clamp(inter_x2 - inter_x1, min=0.0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0.0)
    inter = inter_w * inter_h

    areas = torch.clamp(x2 - x1, min=0.0) * torch.clamp(y2 - y1, min=0.0)
    union = areas.unsqueeze(1) + areas.unsqueeze(0) - inter
    return inter / torch.clamp(union, min=eps)


def decode_single_fast_nms(
    outputs: HeadOutputs,
    max_det: int = 100,
    nms_iou: float = 0.45,
) -> Tensor:
    """Export-safe static batch=1 decoder producing [1, max_det, 11] with zero GatherElements.

    Candidates suppressed by Fast-NMS have their confidence set to 0.0 so downstream consumers
    filtering on `conf >= threshold` drop them automatically while preserving static tensor shape.
    """
    # Squeeze static batch=1 so indexing uses 1D Gather (axis=0), never GatherElements
    cls_probs = torch.sigmoid(outputs.cls_logits[0])  # (A, C)
    scores, cls_ids = cls_probs.max(dim=-1)  # (A,), (A,)
    color_ids = outputs.color_logits[0].argmax(dim=-1)  # (A,)
    boxes = outputs.decoded_boxes[0]  # (A, 4)
    kpts = outputs.decoded_kpts[0].reshape(-1, 8)  # (A, 8)

    # Top-K sorted descending by confidence
    top_scores, top_idx = torch.topk(scores, k=max_det, dim=0, largest=True, sorted=True)
    top_boxes = torch.index_select(boxes, 0, top_idx)  # (K, 4)
    top_kpts = torch.index_select(kpts, 0, top_idx)  # (K, 8)
    top_cls = torch.index_select(cls_ids, 0, top_idx).to(top_scores.dtype)  # (K,)
    top_color = torch.index_select(color_ids, 0, top_idx).to(top_scores.dtype)  # (K,)

    # Vectorized Fast-NMS: suppress candidate i if any higher-scoring j < i has IoU(j, i) > nms_iou
    iou_mat = _pairwise_iou_static(top_boxes)  # (K, K)
    # Upper triangular excluding diagonal: entry (j, i) with j < i compares higher-score j vs i
    upper_mask = torch.triu(
        torch.ones((max_det, max_det), dtype=top_scores.dtype, device=top_scores.device),
        diagonal=1,
    )
    iou_upper = iou_mat * upper_mask
    max_iou_with_higher, _ = iou_upper.max(dim=0)  # (K,)
    keep = (max_iou_with_higher <= float(nms_iou)).to(top_scores.dtype)
    suppressed_scores = top_scores * keep

    # Pack exact 11-column contract: [xLT, yLT, xLB, yLB, xRB, yRB, xRT, yRT, cls, color, conf]
    rows = torch.cat(
        [
            top_kpts,
            top_cls.unsqueeze(1),
            top_color.unsqueeze(1),
            suppressed_scores.unsqueeze(1),
        ],
        dim=1,
    )  # (K, 11)
    return rows.unsqueeze(0)


@torch.no_grad()
def decode_batch(
    outputs: HeadOutputs,
    conf_thres: float = 0.05,
    nms_iou: float = 0.45,
    max_det: int = 100,
    use_fast_nms: bool = False,
) -> list[Tensor]:
    """Decode a batch of HeadOutputs into a list of (N_i, 11) float32 tensors in input pixel space."""
    bsz = outputs.cls_logits.shape[0]
    results: list[Tensor] = []

    if use_fast_nms:
        for b in range(bsz):
            single = HeadOutputs(
                cls_logits=outputs.cls_logits[b : b + 1],
                color_logits=outputs.color_logits[b : b + 1],
                box_ltrb=outputs.box_ltrb[b : b + 1],
                kpts_offset=outputs.kpts_offset[b : b + 1],
                anchor_points=outputs.anchor_points,
                stride_tensor=outputs.stride_tensor,
                decoded_boxes=outputs.decoded_boxes[b : b + 1],
                decoded_kpts=outputs.decoded_kpts[b : b + 1],
            )
            rows = decode_single_fast_nms(single, max_det=max_det, nms_iou=nms_iou)[0]
            rows = rows[rows[:, 10] >= conf_thres]
            results.append(rows)
        return results

    cls_probs = torch.sigmoid(outputs.cls_logits)  # (B, A, C)
    scores_all, cls_all = cls_probs.max(dim=-1)  # (B, A)
    color_all = outputs.color_logits.argmax(dim=-1)  # (B, A)
    boxes_all = outputs.decoded_boxes  # (B, A, 4)
    kpts_all = outputs.decoded_kpts.reshape(bsz, -1, 8)  # (B, A, 8)

    for b in range(bsz):
        scores = scores_all[b]
        keep_mask = scores >= conf_thres
        if not keep_mask.any():
            results.append(scores.new_zeros((0, 11)))
            continue

        scores = scores[keep_mask]
        boxes = boxes_all[b, keep_mask]
        kpts = kpts_all[b, keep_mask]
        cls_ids = cls_all[b, keep_mask]
        color_ids = color_all[b, keep_mask]

        # Pre-filter to top candidates before NMS for speed
        pre_k = min(1000, scores.shape[0])
        if scores.shape[0] > pre_k:
            top_scores, top_idx = torch.topk(scores, k=pre_k)
            scores = top_scores
            boxes = boxes[top_idx]
            kpts = kpts[top_idx]
            cls_ids = cls_ids[top_idx]
            color_ids = color_ids[top_idx]

        kept = tv_nms(boxes.float(), scores.float(), iou_threshold=float(nms_iou))
        kept = kept[:max_det]

        rows = torch.cat(
            [
                kpts[kept],
                cls_ids[kept].to(kpts.dtype).unsqueeze(1),
                color_ids[kept].to(kpts.dtype).unsqueeze(1),
                scores[kept].to(kpts.dtype).unsqueeze(1),
            ],
            dim=1,
        )
        results.append(rows)

    return results
