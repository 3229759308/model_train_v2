"""Geometry primitives: pairwise IoU, elementwise CIoU, and Wing Loss for corner localization."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def pairwise_box_iou(boxes1: Tensor, boxes2: Tensor, eps: float = 1e-7) -> Tensor:
    """Compute pairwise IoU between boxes1 (M, 4) and boxes2 (N, 4) in xyxy format."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp_(min=0.0)
    inter = wh[..., 0] * wh[..., 1]

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp_(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp_(
        min=0.0
    )
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp_(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp_(
        min=0.0
    )
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp_(min=eps)


def bbox_ciou(pred_boxes: Tensor, target_boxes: Tensor, eps: float = 1e-7) -> Tensor:
    """Compute elementwise Complete IoU (CIoU) between aligned (N, 4) xyxy boxes."""
    px1, py1, px2, py2 = pred_boxes.unbind(dim=-1)
    tx1, ty1, tx2, ty2 = target_boxes.unbind(dim=-1)

    inter_x1 = torch.maximum(px1, tx1)
    inter_y1 = torch.maximum(py1, ty1)
    inter_x2 = torch.minimum(px2, tx2)
    inter_y2 = torch.minimum(py2, ty2)
    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter = inter_w * inter_h

    pw = (px2 - px1).clamp(min=eps)
    ph = (py2 - py1).clamp(min=eps)
    tw = (tx2 - tx1).clamp(min=eps)
    th = (ty2 - ty1).clamp(min=eps)
    union = pw * ph + tw * th - inter
    iou = inter / union.clamp(min=eps)

    # Enclosing box diagonal squared
    cw = torch.maximum(px2, tx2) - torch.minimum(px1, tx1)
    ch = torch.maximum(py2, ty2) - torch.minimum(py1, ty1)
    c2 = (cw * cw + ch * ch).clamp(min=eps)

    # Center distance squared
    pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
    tcx, tcy = (tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5
    rho2 = (pcx - tcx) ** 2 + (pcy - tcy) ** 2

    # Aspect ratio consistency penalty
    v = (4.0 / (math.pi**2)) * torch.pow(torch.atan(tw / th) - torch.atan(pw / ph), 2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)

    return iou - (rho2 / c2 + alpha * v)


def wing_loss(
    pred: Tensor,
    target: Tensor,
    width: float = 10.0,
    curvature: float = 2.0,
) -> Tensor:
    """Elementwise Wing Loss emphasizing small sub-pixel localization errors."""
    diff = (pred - target).abs()
    c = width - width * math.log(1.0 + width / curvature)
    return torch.where(
        diff < width,
        width * torch.log1p(diff / curvature),
        diff - c,
    )


def pairwise_kpt_oks(
    gt_kpts: Tensor,  # (G, K, 2)
    gt_vis: Tensor,  # (G, K) bool
    gt_boxes: Tensor,  # (G, 4) xyxy
    pred_kpts: Tensor,  # (A, K, 2)
    sigma: float = 0.08,
    eps: float = 1e-7,
) -> Tensor:
    """Compute pairwise visibility-masked OKS in [0, 1] between GT (G, K, 2) and pred (A, K, 2)."""
    num_gt = gt_kpts.shape[0]
    num_anchors = pred_kpts.shape[0]
    if num_gt == 0 or num_anchors == 0:
        return gt_kpts.new_zeros((num_gt, num_anchors))

    bw = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=4.0)
    bh = (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=4.0)
    area = (bw * bh).view(num_gt, 1, 1)  # (G, 1, 1)

    diff = pred_kpts[None, :, :, :] - gt_kpts[:, None, :, :]  # (G, A, K, 2)
    dist2 = (diff * diff).sum(dim=-1)  # (G, A, K)
    denom = (2.0 * area * (float(sigma) ** 2)).clamp(min=eps)
    per_kpt = torch.exp(-dist2 / denom)  # (G, A, K)

    vis = gt_vis.to(dtype=per_kpt.dtype)[:, None, :]  # (G, 1, K)
    vis_sum = vis.sum(dim=-1)  # (G, 1)
    oks = (per_kpt * vis).sum(dim=-1) / vis_sum.clamp(min=1.0)  # (G, A)
    # If an instance has zero visible corners, return neutral 1.0 so box IoU still guides TAL
    return torch.where(vis_sum > 0.0, oks, torch.ones_like(oks))


def kpts_to_enclosing_boxes(kpts: Tensor) -> Tensor:
    """Compute tight xyxy bounding boxes (..., 4) enclosing corner coordinates (..., K, 2)."""
    x_min = kpts[..., 0].amin(dim=-1)
    y_min = kpts[..., 1].amin(dim=-1)
    x_max = kpts[..., 0].amax(dim=-1)
    y_max = kpts[..., 1].amax(dim=-1)
    return torch.stack([x_min, y_min, x_max, y_max], dim=-1)
