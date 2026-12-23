"""Unit tests for TaskAlignedAssigner and visibility-masked corner loss invariance."""

from __future__ import annotations

import torch

from armor_vision.models.interfaces import HeadOutputs
from armor_vision.models.losses import ArmorDetectionLoss, TaskAlignedAssigner


def _make_dummy_head_outputs(num_anchors: int = 64) -> HeadOutputs:
    gy, gx = torch.meshgrid(
        torch.arange(8, dtype=torch.float32) * 16.0 + 8.0,
        torch.arange(8, dtype=torch.float32) * 16.0 + 8.0,
        indexing="ij",
    )
    anchors = torch.stack([gx, gy], dim=-1).reshape(-1, 2)
    strides = torch.full((num_anchors, 1), 16.0)
    cls_logits = torch.zeros((1, num_anchors, 2), requires_grad=True)
    color_logits = torch.zeros((1, num_anchors, 3), requires_grad=True)
    box_ltrb = torch.ones((1, num_anchors, 4), requires_grad=True)
    kpts_offset = torch.zeros((1, num_anchors, 8), requires_grad=True)
    decoded_boxes = torch.cat(
        [
            anchors.unsqueeze(0) - box_ltrb[..., :2] * 16.0,
            anchors.unsqueeze(0) + box_ltrb[..., 2:] * 16.0,
        ],
        dim=-1,
    )
    decoded_kpts = (
        anchors.view(1, num_anchors, 1, 2) + kpts_offset.view(1, num_anchors, 4, 2) * 16.0
    )
    return HeadOutputs(
        cls_logits=cls_logits,
        color_logits=color_logits,
        box_ltrb=box_ltrb,
        kpts_offset=kpts_offset,
        anchor_points=anchors,
        stride_tensor=strides,
        decoded_boxes=decoded_boxes,
        decoded_kpts=decoded_kpts,
    )


def test_invisible_corners_contribute_zero_loss():
    outputs = _make_dummy_head_outputs()
    loss_fn = ArmorDetectionLoss(kpt_loss_type="wing")

    kpts_a = torch.tensor([[[20.0, 20.0], [20.0, 80.0], [80.0, 80.0], [80.0, 20.0]]])
    kpts_b = kpts_a.clone()
    kpts_b[0, 0] = torch.tensor([-999.0, -999.0])  # Corrupted invisible corner

    vis = torch.tensor([[False, True, True, True]], dtype=torch.bool)
    base_tgt = {
        "bboxes": torch.tensor([[20.0, 20.0, 80.0, 80.0]]),
        "kpt_visible": vis,
        "class_ids": torch.tensor([0], dtype=torch.long),
        "color_ids": torch.tensor([2], dtype=torch.long),
    }

    loss_a = loss_fn(outputs, [{**base_tgt, "keypoints": kpts_a}])
    loss_b = loss_fn(outputs, [{**base_tgt, "keypoints": kpts_b}])
    assert torch.allclose(loss_a.kpt_loss, loss_b.kpt_loss, atol=1e-6)


def test_assigner_handles_empty_and_multi_gt():
    assigner = TaskAlignedAssigner(topk=4)
    outputs = _make_dummy_head_outputs()
    pred_scores = torch.full((64, 2), 0.5)

    empty = assigner.assign_single(
        pred_scores=pred_scores,
        pred_boxes=outputs.decoded_boxes[0].detach(),
        anchor_points=outputs.anchor_points,
        gt_boxes=torch.zeros((0, 4)),
        gt_labels=torch.zeros((0,), dtype=torch.long),
    )
    assert not empty.fg_mask.any()
    assert empty.target_scores.sum().item() == 0.0

    multi = assigner.assign_single(
        pred_scores=pred_scores,
        pred_boxes=outputs.decoded_boxes[0].detach(),
        anchor_points=outputs.anchor_points,
        gt_boxes=torch.tensor([[10.0, 10.0, 50.0, 50.0], [70.0, 70.0, 120.0, 120.0]]),
        gt_labels=torch.tensor([0, 1], dtype=torch.long),
    )
    assert multi.fg_mask.sum().item() >= 2
