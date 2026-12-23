"""Unit tests asserting any timm backbone plugs cleanly into PAFPN + Decoupled4PtColorHead."""

from __future__ import annotations

import pytest
import torch

from armor_vision.models import (
    PAFPN,
    ArmorDetectionLoss,
    ArmorDetector,
    Decoupled4PtColorHead,
    TimmBackbone,
)


@pytest.mark.parametrize(
    "backbone_name",
    ["hgnetv2_b0", "mobilenetv3_large_100", "resnet18d", "convnext_atto"],
)
def test_arbitrary_timm_backbone_forward_and_backward(backbone_name: str):
    backbone = TimmBackbone(model_name=backbone_name, pretrained=False)
    neck = PAFPN(in_channels=backbone.out_channels, out_channels=(64, 96, 128), num_blocks=1)
    head = Decoupled4PtColorHead(
        in_channels=neck.out_channels,
        strides=backbone.out_strides,
        feat_channels=64,
    )
    detector = ArmorDetector(backbone=backbone, neck=neck, head=head)
    criterion = ArmorDetectionLoss()

    images = torch.randn(2, 3, 320, 320)
    outputs = detector(images)

    # For 320x320 with strides (8, 16, 32): 40*40 + 20*20 + 10*10 = 2100 anchors
    expected_anchors = (320 // 8) ** 2 + (320 // 16) ** 2 + (320 // 32) ** 2
    assert outputs.cls_logits.shape == (2, expected_anchors, 2)
    assert outputs.color_logits.shape == (2, expected_anchors, 3)
    assert outputs.decoded_boxes.shape == (2, expected_anchors, 4)
    assert outputs.decoded_kpts.shape == (2, expected_anchors, 4, 2)

    targets = [
        {
            "bboxes": torch.tensor([[60.0, 80.0, 140.0, 150.0]], dtype=torch.float32),
            "keypoints": torch.tensor(
                [[[60.0, 80.0], [62.0, 150.0], [138.0, 148.0], [140.0, 82.0]]],
                dtype=torch.float32,
            ),
            "kpt_visible": torch.tensor([[True, True, True, True]], dtype=torch.bool),
            "class_ids": torch.tensor([0], dtype=torch.long),
            "color_ids": torch.tensor([1], dtype=torch.long),
        },
        {
            # Second image intentionally empty (background-only) to test robustness
            "bboxes": torch.zeros((0, 4), dtype=torch.float32),
            "keypoints": torch.zeros((0, 4, 2), dtype=torch.float32),
            "kpt_visible": torch.zeros((0, 4), dtype=torch.bool),
            "class_ids": torch.zeros((0,), dtype=torch.long),
            "color_ids": torch.zeros((0,), dtype=torch.long),
        },
    ]

    loss_info = criterion(outputs, targets)
    assert torch.isfinite(loss_info.total)
    assert loss_info.total.item() > 0.0
    assert loss_info.num_pos.item() >= 1.0

    loss_info.total.backward()
    has_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in detector.parameters()
    )
    assert has_grad
