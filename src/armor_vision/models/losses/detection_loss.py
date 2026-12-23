"""Composite loss for armor detection: TAL soft BCE + CIoU + Wing/SmoothL1 4-corner + Color CE."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ..interfaces import BaseLoss, HeadOutputs, LossBreakdown
from .assigner import TaskAlignedAssigner
from .bbox_ops import bbox_ciou, wing_loss


class ArmorDetectionLoss(BaseLoss):
    """Multi-task detection loss with visibility-masked 4-corner regression and independent color."""

    def __init__(
        self,
        cls_weight: float = 1.0,
        box_weight: float = 7.5,
        kpt_weight: float = 12.0,
        color_weight: float = 1.0,
        kpt_loss_type: str = "wing",
        wing_width: float = 10.0,
        wing_curvature: float = 2.0,
        tal_topk: int = 10,
        tal_alpha: float = 0.5,
        tal_beta: float = 6.0,
        color_label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.cls_weight = float(cls_weight)
        self.box_weight = float(box_weight)
        self.kpt_weight = float(kpt_weight)
        self.color_weight = float(color_weight)
        self.kpt_loss_type = kpt_loss_type.lower()
        if self.kpt_loss_type not in ("wing", "smooth_l1", "l1"):
            raise ValueError(f"Unsupported kpt_loss_type: {kpt_loss_type}")
        self.wing_width = float(wing_width)
        self.wing_curvature = float(wing_curvature)
        self.color_label_smoothing = float(color_label_smoothing)
        self.assigner = TaskAlignedAssigner(topk=tal_topk, alpha=tal_alpha, beta=tal_beta)

    def _compute_kpt_loss(
        self,
        pred_kpts: Tensor,  # (P, 4, 2)
        target_kpts: Tensor,  # (P, 4, 2)
        target_vis: Tensor,  # (P, 4) bool
        target_boxes: Tensor,  # (P, 4) xyxy for scale normalization
        pos_weights: Tensor,  # (P,)
    ) -> Tensor:
        vis_float = target_vis.to(pred_kpts.dtype)  # (P, 4)
        if vis_float.sum() < 1.0:
            return pred_kpts.sum() * 0.0

        # Scale-normalize errors by GT box scale so small & large armors get balanced gradients
        box_w = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=4.0)
        box_h = (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=4.0)
        box_scale = torch.sqrt(box_w * box_h).view(-1, 1, 1)  # (P, 1, 1)

        if self.kpt_loss_type == "wing":
            # Wing loss in pixel-like units normalized softly by reference scale (64 px)
            norm_pred = pred_kpts * (64.0 / box_scale)
            norm_tgt = target_kpts * (64.0 / box_scale)
            elem = wing_loss(
                norm_pred, norm_tgt, width=self.wing_width, curvature=self.wing_curvature
            )
            per_corner = elem.sum(dim=-1) / 64.0  # (P, 4)
        elif self.kpt_loss_type == "smooth_l1":
            elem = F.smooth_l1_loss(
                pred_kpts / box_scale, target_kpts / box_scale, beta=0.05, reduction="none"
            )
            per_corner = elem.sum(dim=-1)
        else:
            elem = (pred_kpts - target_kpts).abs() / box_scale
            per_corner = elem.sum(dim=-1)

        per_inst_denom = vis_float.sum(dim=-1).clamp(min=1.0)
        per_inst_loss = (per_corner * vis_float).sum(dim=-1) / per_inst_denom
        return (per_inst_loss * pos_weights).sum()

    def forward(self, outputs: HeadOutputs, targets: list[dict[str, Any]]) -> LossBreakdown:
        device = outputs.cls_logits.device
        dtype = outputs.cls_logits.dtype
        bsz = outputs.cls_logits.shape[0]

        pred_scores = outputs.cls_logits.detach().sigmoid()
        pred_boxes_det = outputs.decoded_boxes.detach()

        all_target_scores: list[Tensor] = []
        box_loss_sum = outputs.cls_logits.new_zeros(())
        kpt_loss_sum = outputs.cls_logits.new_zeros(())
        color_loss_sum = outputs.cls_logits.new_zeros(())
        total_pos = 0

        for b in range(bsz):
            tgt = targets[b]
            gt_boxes = tgt["bboxes"].to(device=device, dtype=dtype)
            gt_kpts = tgt["keypoints"].to(device=device, dtype=dtype)
            gt_vis = tgt["kpt_visible"].to(device=device, dtype=torch.bool)
            gt_cls = tgt["class_ids"].to(device=device, dtype=torch.long)
            gt_color = tgt["color_ids"].to(device=device, dtype=torch.long)

            assign = self.assigner.assign_single(
                pred_scores=pred_scores[b],
                pred_boxes=pred_boxes_det[b],
                anchor_points=outputs.anchor_points,
                gt_boxes=gt_boxes,
                gt_labels=gt_cls,
            )
            all_target_scores.append(assign.target_scores)

            if assign.fg_mask.any():
                fg = assign.fg_mask
                gt_idx = assign.assigned_gt_idx[fg]
                pos_weights = assign.target_scores[fg].sum(dim=-1).clamp(min=1e-3)
                total_pos += int(fg.sum().item())

                # CIoU box regression loss
                matched_boxes = gt_boxes[gt_idx]
                ciou = bbox_ciou(outputs.decoded_boxes[b, fg], matched_boxes)
                box_loss_sum = box_loss_sum + ((1.0 - ciou) * pos_weights).sum()

                # Visibility-masked 4-corner regression loss
                kpt_loss_sum = kpt_loss_sum + self._compute_kpt_loss(
                    pred_kpts=outputs.decoded_kpts[b, fg],
                    target_kpts=gt_kpts[gt_idx],
                    target_vis=gt_vis[gt_idx],
                    target_boxes=matched_boxes,
                    pos_weights=pos_weights,
                )

                # Independent 3-class color cross-entropy on positive anchors
                color_ce = F.cross_entropy(
                    outputs.color_logits[b, fg],
                    gt_color[gt_idx],
                    reduction="none",
                    label_smoothing=self.color_label_smoothing,
                )
                color_loss_sum = color_loss_sum + (color_ce * pos_weights).sum()

        target_scores_batch = torch.stack(all_target_scores, dim=0)  # (B, A, C)
        normalizer = target_scores_batch.sum().clamp(min=1.0)

        cls_loss = (
            F.binary_cross_entropy_with_logits(
                outputs.cls_logits, target_scores_batch, reduction="sum"
            )
            / normalizer
        )
        box_loss = box_loss_sum / normalizer
        kpt_loss = kpt_loss_sum / normalizer
        color_loss = color_loss_sum / normalizer

        total = (
            self.cls_weight * cls_loss
            + self.box_weight * box_loss
            + self.kpt_weight * kpt_loss
            + self.color_weight * color_loss
        )

        return LossBreakdown(
            total=total,
            cls_loss=cls_loss.detach(),
            box_loss=box_loss.detach(),
            kpt_loss=kpt_loss.detach(),
            color_loss=color_loss.detach(),
            num_pos=torch.tensor(float(total_pos), device=device),
        )
