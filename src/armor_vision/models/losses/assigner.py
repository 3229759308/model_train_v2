"""Pure PyTorch Task-Aligned Assigner (TAL) for anchor-free multi-scale detection."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .bbox_ops import pairwise_box_iou, pairwise_kpt_oks


@dataclass(slots=True)
class AssignmentResult:
    """Per-image TAL assignment outputs over all A anchors."""

    fg_mask: Tensor  # (A,) bool
    assigned_gt_idx: Tensor  # (A,) int64 index into image GTs (valid where fg_mask=True)
    target_scores: Tensor  # (A, num_classes) float32 soft IoU/OKS-aligned class targets


class TaskAlignedAssigner:
    """Assigns ground-truth instances to anchor points using cls-IoU-OKS alignment."""

    def __init__(
        self,
        topk: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        gamma: float = 0.0,
        oks_sigma: float = 0.08,
        eps: float = 1e-9,
    ):
        self.topk = int(topk)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.oks_sigma = float(oks_sigma)
        self.eps = float(eps)

    @torch.no_grad()
    def assign_single(
        self,
        pred_scores: Tensor,  # (A, C) probabilities in [0, 1]
        pred_boxes: Tensor,  # (A, 4) xyxy in input pixels
        anchor_points: Tensor,  # (A, 2) xy in input pixels
        gt_boxes: Tensor,  # (G, 4) xyxy in input pixels
        gt_labels: Tensor,  # (G,) int64
        pred_kpts: Tensor | None = None,  # (A, 4, 2) xy in input pixels
        gt_kpts: Tensor | None = None,  # (G, 4, 2) xy in input pixels
        gt_vis: Tensor | None = None,  # (G, 4) bool
    ) -> AssignmentResult:
        num_anchors, num_classes = pred_scores.shape
        device = pred_scores.device

        num_gt = gt_boxes.shape[0]
        if num_gt == 0:
            return AssignmentResult(
                fg_mask=torch.zeros(num_anchors, dtype=torch.bool, device=device),
                assigned_gt_idx=torch.zeros(num_anchors, dtype=torch.long, device=device),
                target_scores=torch.zeros(
                    (num_anchors, num_classes), dtype=pred_scores.dtype, device=device
                ),
            )

        # 1. Check which anchors fall inside each GT bounding box: (G, A)
        lt = anchor_points[None, :, :] - gt_boxes[:, None, :2]
        rb = gt_boxes[:, None, 2:] - anchor_points[None, :, :]
        in_gts = torch.cat([lt, rb], dim=-1).amin(dim=-1) > 0.0

        # Fallback: if a tiny GT box has zero anchors strictly inside, assign its nearest anchor
        empty_gt = ~in_gts.any(dim=1)
        if empty_gt.any():
            gt_centers = (gt_boxes[empty_gt, :2] + gt_boxes[empty_gt, 2:]) * 0.5
            dists = torch.cdist(gt_centers, anchor_points)  # (G_empty, A)
            nearest_idx = dists.argmin(dim=1)
            in_gts[empty_gt, nearest_idx] = True

        # 2. Pairwise IoU (G, A), optional 4-corner OKS (G, A), and alignment metric
        overlaps = pairwise_box_iou(gt_boxes, pred_boxes).clamp(min=0.0)  # (G, A)
        cls_scores = pred_scores[:, gt_labels].transpose(0, 1)  # (G, A)

        use_oks = (
            self.gamma > 0.0
            and pred_kpts is not None
            and gt_kpts is not None
            and gt_vis is not None
        )
        if use_oks:
            assert pred_kpts is not None and gt_kpts is not None and gt_vis is not None
            oks = pairwise_kpt_oks(
                gt_kpts=gt_kpts,
                gt_vis=gt_vis,
                gt_boxes=gt_boxes,
                pred_kpts=pred_kpts,
                sigma=self.oks_sigma,
            ).clamp(min=0.0)
            align_metric = (
                cls_scores.pow(self.alpha) * overlaps.pow(self.beta) * oks.pow(self.gamma)
            )
            geo_denom = max(self.eps, self.beta + self.gamma)
            quality = overlaps.pow(self.beta / geo_denom) * oks.pow(self.gamma / geo_denom)
        else:
            align_metric = cls_scores.pow(self.alpha) * overlaps.pow(self.beta)
            quality = overlaps

        align_metric = align_metric * in_gts.to(align_metric.dtype)

        # 3. Select top-k anchors per GT
        k = min(self.topk, num_anchors)
        topk_vals, topk_idxs = torch.topk(align_metric, k=k, dim=1, largest=True)
        topk_valid = topk_vals > 0.0
        # Ensure each GT gets at least its single best in-box candidate even if IoU is initially 0
        no_pos_gt = ~topk_valid.any(dim=1)
        if no_pos_gt.any():
            fallback_metric = in_gts[no_pos_gt].to(align_metric.dtype)
            fallback_idx = fallback_metric.argmax(dim=1)
            topk_idxs[no_pos_gt, 0] = fallback_idx
            topk_valid[no_pos_gt, 0] = True

        mask_pos = torch.zeros((num_gt, num_anchors), dtype=torch.bool, device=device)
        mask_pos.scatter_(1, topk_idxs, topk_valid)
        mask_pos = mask_pos & in_gts

        # 4. Resolve anchors assigned to multiple GTs by highest geometric quality (IoU / IoU-OKS)
        fg_counts = mask_pos.sum(dim=0)  # (A,)
        if (fg_counts > 1).any():
            multi_mask = fg_counts > 1
            best_gt_for_multi = (quality * mask_pos.to(quality.dtype)).argmax(dim=0)
            resolved = torch.zeros_like(mask_pos)
            resolved[best_gt_for_multi, torch.arange(num_anchors, device=device)] = True
            mask_pos[:, multi_mask] = resolved[:, multi_mask]

        fg_mask = mask_pos.any(dim=0)  # (A,)
        assigned_gt_idx = mask_pos.to(torch.long).argmax(dim=0)  # (A,)

        # 5. Soft quality-normalized target scores
        align_pos = align_metric * mask_pos.to(align_metric.dtype)
        max_align_per_gt = align_pos.amax(dim=1, keepdim=True).clamp(min=self.eps)
        max_quality_per_gt = (quality * mask_pos.to(quality.dtype)).amax(dim=1, keepdim=True)
        norm_align = (align_pos / max_align_per_gt) * max_quality_per_gt  # (G, A)
        pos_norm_scores = norm_align.amax(dim=0)  # (A,)

        target_scores = torch.zeros(
            (num_anchors, num_classes), dtype=pred_scores.dtype, device=device
        )
        if fg_mask.any():
            pos_idx = torch.nonzero(fg_mask, as_tuple=False).squeeze(1)
            pos_cls = gt_labels[assigned_gt_idx[pos_idx]]
            target_scores[pos_idx, pos_cls] = pos_norm_scores[pos_idx].to(pred_scores.dtype)

        return AssignmentResult(
            fg_mask=fg_mask,
            assigned_gt_idx=assigned_gt_idx,
            target_scores=target_scores,
        )
