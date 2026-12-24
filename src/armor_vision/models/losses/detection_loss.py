"""Composite loss for armor detection: TAL(IoU+OKS) + BCE/VFL + CIoU + Wing + Edge Geom + Color."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ..interfaces import BaseLoss, HeadOutputs, LossBreakdown
from .assigner import TaskAlignedAssigner
from .bbox_ops import bbox_ciou, kpts_to_enclosing_boxes, wing_loss

# 4 quadrilateral edges (LT->LB, LB->RB, RB->RT, RT->LT) + 2 diagonals (LT->RB, LB->RT)
_QUAD_EDGE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (0, 2),
    (1, 3),
)


class ArmorDetectionLoss(BaseLoss):
    """Multi-task detection loss with visibility-masked 4-corner, edge-vector, and color losses."""

    color_weight_buf: Tensor | None

    def __init__(
        self,
        cls_weight: float = 1.0,
        box_weight: float = 7.5,
        kpt_weight: float = 12.0,
        edge_weight: float = 0.0,
        kpt_box_weight: float = 0.0,
        color_weight: float = 1.0,
        cls_loss_type: str = "bce",
        vfl_alpha: float = 0.75,
        vfl_gamma: float = 2.0,
        kpt_loss_type: str = "wing",
        wing_width: float = 10.0,
        wing_curvature: float = 2.0,
        tal_topk: int = 10,
        tal_alpha: float = 0.5,
        tal_beta: float = 6.0,
        tal_gamma: float = 0.0,
        tal_oks_sigma: float = 0.08,
        color_label_smoothing: float = 0.0,
        color_class_weights: Sequence[float] | None = None,
        color_focal_gamma: float = 0.0,
    ):
        super().__init__()
        self.cls_weight = float(cls_weight)
        self.box_weight = float(box_weight)
        self.kpt_weight = float(kpt_weight)
        self.edge_weight = float(edge_weight)
        self.kpt_box_weight = float(kpt_box_weight)
        self.color_weight = float(color_weight)

        self.cls_loss_type = cls_loss_type.lower()
        if self.cls_loss_type not in ("bce", "vfl"):
            raise ValueError(f"Unsupported cls_loss_type: {cls_loss_type}; choose 'bce' or 'vfl'")
        self.vfl_alpha = float(vfl_alpha)
        self.vfl_gamma = float(vfl_gamma)

        self.kpt_loss_type = kpt_loss_type.lower()
        if self.kpt_loss_type not in ("wing", "smooth_l1", "l1"):
            raise ValueError(f"Unsupported kpt_loss_type: {kpt_loss_type}")
        self.wing_width = float(wing_width)
        self.wing_curvature = float(wing_curvature)
        self.color_label_smoothing = float(color_label_smoothing)
        self.color_focal_gamma = float(color_focal_gamma)

        if color_class_weights is not None:
            self.register_buffer(
                "color_weight_buf",
                torch.tensor([float(w) for w in color_class_weights], dtype=torch.float32),
            )
        else:
            self.color_weight_buf = None

        self.assigner = TaskAlignedAssigner(
            topk=tal_topk,
            alpha=tal_alpha,
            beta=tal_beta,
            gamma=tal_gamma,
            oks_sigma=tal_oks_sigma,
        )

    def _compute_cls_loss(
        self,
        cls_logits: Tensor,  # (B, A, C)
        target_scores: Tensor,  # (B, A, C)
        normalizer: Tensor,
    ) -> Tensor:
        if self.cls_loss_type == "vfl":
            # Varifocal Loss (Zhang et al., CVPR 2021):
            # pos (q > 0): weight = q; neg (q == 0): weight = alpha * p^gamma
            pred_prob = cls_logits.detach().sigmoid()
            pos_mask = target_scores > 0.0
            weight = torch.where(
                pos_mask,
                target_scores,
                self.vfl_alpha * pred_prob.pow(self.vfl_gamma),
            )
            bce = F.binary_cross_entropy_with_logits(cls_logits, target_scores, reduction="none")
            return (bce * weight).sum() / normalizer

        return (
            F.binary_cross_entropy_with_logits(cls_logits, target_scores, reduction="sum")
            / normalizer
        )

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

    def _compute_edge_loss(
        self,
        pred_kpts: Tensor,  # (P, 4, 2)
        target_kpts: Tensor,  # (P, 4, 2)
        target_vis: Tensor,  # (P, 4) bool
        target_boxes: Tensor,  # (P, 4) xyxy
        pos_weights: Tensor,  # (P,)
    ) -> Tensor:
        """Visibility-masked quadrilateral edge-vector & diagonal consistency loss for PnP."""
        idx_a = [pair[0] for pair in _QUAD_EDGE_PAIRS]
        idx_b = [pair[1] for pair in _QUAD_EDGE_PAIRS]

        edge_vis = (target_vis[:, idx_a] & target_vis[:, idx_b]).to(pred_kpts.dtype)  # (P, 6)
        if edge_vis.sum() < 1.0:
            return pred_kpts.sum() * 0.0

        pred_vecs = pred_kpts[:, idx_b, :] - pred_kpts[:, idx_a, :]  # (P, 6, 2)
        tgt_vecs = target_kpts[:, idx_b, :] - target_kpts[:, idx_a, :]  # (P, 6, 2)

        box_w = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=4.0)
        box_h = (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=4.0)
        box_scale = torch.sqrt(box_w * box_h).view(-1, 1, 1)  # (P, 1, 1)

        norm_pred = pred_vecs * (64.0 / box_scale)
        norm_tgt = tgt_vecs * (64.0 / box_scale)
        elem = wing_loss(norm_pred, norm_tgt, width=self.wing_width, curvature=self.wing_curvature)
        per_edge = elem.sum(dim=-1) / 64.0  # (P, 6)

        per_inst_denom = edge_vis.sum(dim=-1).clamp(min=1.0)
        per_inst_loss = (per_edge * edge_vis).sum(dim=-1) / per_inst_denom
        return (per_inst_loss * pos_weights).sum()

    def _compute_color_loss(
        self,
        color_logits: Tensor,  # (P, num_colors)
        target_colors: Tensor,  # (P,) int64
        pos_weights: Tensor,  # (P,)
    ) -> Tensor:
        cls_w = (
            self.color_weight_buf.to(device=color_logits.device, dtype=color_logits.dtype)
            if self.color_weight_buf is not None
            else None
        )
        ce = F.cross_entropy(
            color_logits,
            target_colors,
            weight=cls_w,
            reduction="none",
            label_smoothing=self.color_label_smoothing,
        )
        if self.color_focal_gamma > 0.0:
            with torch.no_grad():
                probs = F.softmax(color_logits, dim=-1)
                pt = probs.gather(1, target_colors.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
                focal = (1.0 - pt).pow(self.color_focal_gamma)
            ce = ce * focal
        return (ce * pos_weights).sum()

    def forward(self, outputs: HeadOutputs, targets: list[dict[str, Any]]) -> LossBreakdown:
        device = outputs.cls_logits.device
        dtype = outputs.cls_logits.dtype
        bsz = outputs.cls_logits.shape[0]

        pred_scores = outputs.cls_logits.detach().sigmoid()
        pred_boxes_det = outputs.decoded_boxes.detach()
        pred_kpts_det = outputs.decoded_kpts.detach()

        all_target_scores: list[Tensor] = []
        box_loss_sum = outputs.cls_logits.new_zeros(())
        kpt_loss_sum = outputs.cls_logits.new_zeros(())
        edge_loss_sum = outputs.cls_logits.new_zeros(())
        kpt_box_loss_sum = outputs.cls_logits.new_zeros(())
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
                pred_kpts=pred_kpts_det[b],
                gt_kpts=gt_kpts,
                gt_vis=gt_vis,
            )
            all_target_scores.append(assign.target_scores)

            if assign.fg_mask.any():
                fg = assign.fg_mask
                gt_idx = assign.assigned_gt_idx[fg]
                pos_weights = assign.target_scores[fg].sum(dim=-1).clamp(min=1e-3)
                total_pos += int(fg.sum().item())

                matched_boxes = gt_boxes[gt_idx]
                matched_kpts = gt_kpts[gt_idx]
                matched_vis = gt_vis[gt_idx]
                pred_kpts_fg = outputs.decoded_kpts[b, fg]

                # CIoU box regression loss
                ciou = bbox_ciou(outputs.decoded_boxes[b, fg], matched_boxes)
                box_loss_sum = box_loss_sum + ((1.0 - ciou) * pos_weights).sum()

                # Visibility-masked 4-corner regression loss
                kpt_loss_sum = kpt_loss_sum + self._compute_kpt_loss(
                    pred_kpts=pred_kpts_fg,
                    target_kpts=matched_kpts,
                    target_vis=matched_vis,
                    target_boxes=matched_boxes,
                    pos_weights=pos_weights,
                )

                # Optional quadrilateral edge-vector & diagonal geometry loss
                if self.edge_weight > 0.0:
                    edge_loss_sum = edge_loss_sum + self._compute_edge_loss(
                        pred_kpts=pred_kpts_fg,
                        target_kpts=matched_kpts,
                        target_vis=matched_vis,
                        target_boxes=matched_boxes,
                        pos_weights=pos_weights,
                    )

                # Optional enclosing-box CIoU consistency on fully visible quads
                if self.kpt_box_weight > 0.0:
                    full_vis = matched_vis.all(dim=-1)
                    if full_vis.any():
                        kpt_boxes = kpts_to_enclosing_boxes(pred_kpts_fg[full_vis])
                        kpt_ciou = bbox_ciou(kpt_boxes, matched_boxes[full_vis])
                        kpt_box_loss_sum = (
                            kpt_box_loss_sum + ((1.0 - kpt_ciou) * pos_weights[full_vis]).sum()
                        )

                # Independent 3-class color classification loss (optional class weights & focal)
                color_loss_sum = color_loss_sum + self._compute_color_loss(
                    color_logits=outputs.color_logits[b, fg],
                    target_colors=gt_color[gt_idx],
                    pos_weights=pos_weights,
                )

        target_scores_batch = torch.stack(all_target_scores, dim=0)  # (B, A, C)
        normalizer = target_scores_batch.sum().clamp(min=1.0)

        cls_loss = self._compute_cls_loss(outputs.cls_logits, target_scores_batch, normalizer)
        box_loss = box_loss_sum / normalizer
        kpt_loss = kpt_loss_sum / normalizer
        edge_loss = edge_loss_sum / normalizer
        kpt_box_loss = kpt_box_loss_sum / normalizer
        color_loss = color_loss_sum / normalizer

        total = (
            self.cls_weight * cls_loss
            + self.box_weight * box_loss
            + self.kpt_weight * kpt_loss
            + self.edge_weight * edge_loss
            + self.kpt_box_weight * kpt_box_loss
            + self.color_weight * color_loss
        )

        # Combine geometric corner sub-losses into logged kpt_loss when enabled for clean monitoring
        logged_kpt = (
            kpt_loss
            + (self.edge_weight / max(self.kpt_weight, 1e-6)) * edge_loss
            + (self.kpt_box_weight / max(self.kpt_weight, 1e-6)) * kpt_box_loss
        )

        return LossBreakdown(
            total=total,
            cls_loss=cls_loss.detach(),
            box_loss=box_loss.detach(),
            kpt_loss=logged_kpt.detach(),
            color_loss=color_loss.detach(),
            num_pos=torch.tensor(float(total_pos), device=device),
        )
