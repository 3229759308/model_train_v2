"""Unit tests verifying Phase 2 accuracy & long-range recall upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openvino as ov
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from armor_vision.deploy.export_ov import (
    FORBIDDEN_ONNX_OPS,
    ExportableArmorDetector,
    export_detector,
)
from armor_vision.models import (
    P2P3P4PAFPN,
    PAFPN,
    ArmorDetectionLoss,
    ArmorDetector,
    Decoupled4PtColorHead,
    TimmBackbone,
)
from armor_vision.models.heads.decoupled_head import ScaleHeadBranch
from armor_vision.models.interfaces import HeadOutputs
from armor_vision.models.losses.assigner import TaskAlignedAssigner
from armor_vision.models.losses.bbox_ops import pairwise_kpt_oks
from tests.parity_utils import assert_detections_allclose

_CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def test_pairwise_kpt_oks_and_tal_ranks_sharper_corners_higher():
    gt_boxes = torch.tensor([[20.0, 20.0, 60.0, 50.0]], dtype=torch.float32)
    gt_kpts = torch.tensor(
        [[[20.0, 20.0], [20.0, 50.0], [60.0, 50.0], [60.0, 20.0]]],
        dtype=torch.float32,
    )
    gt_vis = torch.tensor([[True, True, True, False]], dtype=torch.bool)

    # Anchor 0: exact corners on visible points (huge error on invisible point 3 -> must be ignored)
    # Anchor 1: shifted by 4 px on all visible corners
    pred_kpts = torch.tensor(
        [
            [[20.0, 20.0], [20.0, 50.0], [60.0, 50.0], [-999.0, 999.0]],
            [[24.0, 20.0], [24.0, 50.0], [64.0, 50.0], [60.0, 20.0]],
        ],
        dtype=torch.float32,
    )
    oks = pairwise_kpt_oks(gt_kpts, gt_vis, gt_boxes, pred_kpts, sigma=0.08)
    assert oks[0, 0].item() == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < oks[0, 1].item() < 0.8

    # Both anchors fall inside GT with identical pred_scores and identical pred_boxes
    anchors = torch.tensor([[35.0, 35.0], [45.0, 35.0]], dtype=torch.float32)
    pred_scores = torch.tensor([[0.6, 0.1], [0.6, 0.1]], dtype=torch.float32)
    pred_boxes = torch.tensor([[20.0, 20.0, 60.0, 50.0], [20.0, 20.0, 60.0, 50.0]])
    gt_labels = torch.tensor([0], dtype=torch.long)

    assigner = TaskAlignedAssigner(topk=2, alpha=0.5, beta=6.0, gamma=2.0, oks_sigma=0.08)
    res = assigner.assign_single(
        pred_scores=pred_scores,
        pred_boxes=pred_boxes,
        anchor_points=anchors,
        gt_boxes=gt_boxes,
        gt_labels=gt_labels,
        pred_kpts=pred_kpts,
        gt_kpts=gt_kpts,
        gt_vis=gt_vis,
    )
    assert res.fg_mask.all()
    assert res.target_scores[0, 0].item() > res.target_scores[1, 0].item()


def test_phase2_vfl_edge_geometry_and_color_weighting_loss():
    loss_vfl = ArmorDetectionLoss(
        cls_weight=2.0,
        cls_loss_type="vfl",
        vfl_alpha=0.75,
        vfl_gamma=2.0,
        edge_weight=4.0,
        kpt_box_weight=2.0,
        tal_gamma=2.0,
        color_class_weights=(1.0, 1.0, 2.0),
        color_focal_gamma=1.5,
    )

    # 1. VFL suppresses easy negatives far more than hard false positives
    easy_neg_logits = torch.full((1, 10, 2), -4.5)
    hard_fp_logits = torch.full((1, 10, 2), 2.0)
    zero_targets = torch.zeros((1, 10, 2))
    norm = torch.tensor(1.0)
    l_easy = loss_vfl._compute_cls_loss(easy_neg_logits, zero_targets, norm)
    l_hard = loss_vfl._compute_cls_loss(hard_fp_logits, zero_targets, norm)
    assert l_hard.item() > l_easy.item() * 100.0

    # 2. Edge-vector geometry loss: zero on exact match, positive on skew, ignores invisible corner
    gt_kpts = torch.tensor([[[20.0, 20.0], [20.0, 60.0], [60.0, 60.0], [60.0, 20.0]]])
    gt_boxes = torch.tensor([[20.0, 20.0, 60.0, 60.0]])
    vis_all = torch.ones((1, 4), dtype=torch.bool)
    pos_w = torch.ones((1,))

    e_exact = loss_vfl._compute_edge_loss(gt_kpts, gt_kpts, vis_all, gt_boxes, pos_w)
    assert e_exact.item() == pytest.approx(0.0, abs=1e-6)

    skewed = gt_kpts.clone()
    skewed[0, 1, 0] += 6.0  # skew left light bar
    e_skew = loss_vfl._compute_edge_loss(skewed, gt_kpts, vis_all, gt_boxes, pos_w)
    assert e_skew.item() > 0.0

    vis_partial = torch.tensor([[False, True, True, True]], dtype=torch.bool)
    corrupted_gt = gt_kpts.clone()
    corrupted_gt[0, 0] = torch.tensor([-999.0, 999.0])
    e_p1 = loss_vfl._compute_edge_loss(skewed, gt_kpts, vis_partial, gt_boxes, pos_w)
    e_p2 = loss_vfl._compute_edge_loss(skewed, corrupted_gt, vis_partial, gt_boxes, pos_w)
    assert torch.allclose(e_p1, e_p2, atol=1e-6)

    # 3. Color class weighting boosts minority dark class (id=2) over blue (id=0)
    equal_logits = torch.zeros((1, 3))
    c_blue = loss_vfl._compute_color_loss(equal_logits, torch.tensor([0]), pos_w)
    c_dark = loss_vfl._compute_color_loss(equal_logits, torch.tensor([2]), pos_w)
    assert c_dark.item() == pytest.approx(2.0 * c_blue.item(), rel=1e-5)

    # 4. End-to-end forward + backward with HeadOutputs
    gy, gx = torch.meshgrid(
        torch.arange(8, dtype=torch.float32) * 16.0 + 8.0,
        torch.arange(8, dtype=torch.float32) * 16.0 + 8.0,
        indexing="ij",
    )
    anchors = torch.stack([gx, gy], dim=-1).reshape(-1, 2)
    strides = torch.full((64, 1), 16.0)
    cls_logits = torch.zeros((1, 64, 2), requires_grad=True)
    color_logits = torch.zeros((1, 64, 3), requires_grad=True)
    box_ltrb = torch.ones((1, 64, 4), requires_grad=True)
    kpts_offset = torch.zeros((1, 64, 8), requires_grad=True)
    decoded_boxes = torch.cat(
        [
            anchors.unsqueeze(0) - box_ltrb[..., :2] * 16.0,
            anchors.unsqueeze(0) + box_ltrb[..., 2:] * 16.0,
        ],
        dim=-1,
    )
    decoded_kpts = anchors.view(1, 64, 1, 2) + kpts_offset.view(1, 64, 4, 2) * 16.0
    out = HeadOutputs(
        cls_logits=cls_logits,
        color_logits=color_logits,
        box_ltrb=box_ltrb,
        kpts_offset=kpts_offset,
        anchor_points=anchors,
        stride_tensor=strides,
        decoded_boxes=decoded_boxes,
        decoded_kpts=decoded_kpts,
    )
    tgt = [
        {
            "bboxes": gt_boxes,
            "keypoints": gt_kpts,
            "kpt_visible": vis_all,
            "class_ids": torch.tensor([0], dtype=torch.long),
            "color_ids": torch.tensor([2], dtype=torch.long),
        }
    ]
    breakdown = loss_vfl(out, tgt)
    assert torch.isfinite(breakdown.total)
    breakdown.total.backward()
    for t in (cls_logits, color_logits, box_ltrb, kpts_offset):
        assert t.grad is not None and torch.isfinite(t.grad).all()


@pytest.mark.parametrize("use_p2", [False, True])
def test_p3p4_and_p2p3p4_necks_color_skip_and_openvino_parity(tmp_path: Path, use_p2: bool):
    torch.manual_seed(0)
    if use_p2:
        bb = TimmBackbone("hgnetv2_b0", pretrained=False, out_indices=(-4, -3, -2, -1))
        neck = P2P3P4PAFPN(
            in_channels=bb.out_channels, out_channels=(32, 64, 96), act="relu", depthwise=True
        )
        head_fn = lambda in_channels, strides: Decoupled4PtColorHead(  # noqa: E731
            in_channels=in_channels,
            strides=strides,
            feat_channels=(32, 64, 64),
            act="relu",
            depthwise_sem=True,
            depthwise_geo=True,
            color_skip=True,
        )
    else:
        bb = TimmBackbone("hgnetv2_b0", pretrained=False, out_indices=(-3, -2, -1))
        neck = PAFPN(
            in_channels=bb.out_channels, out_channels=(64, 96, 128), act="relu", drop_p5_out=True
        )
        head_fn = lambda in_channels, strides: Decoupled4PtColorHead(  # noqa: E731
            in_channels=in_channels,
            strides=strides,
            feat_channels=64,
            act="relu",
            depthwise_sem=True,
            depthwise_geo=True,
            color_skip=True,
        )

    det = ArmorDetector(backbone=bb, neck=neck, head=head_fn)
    assert det.head.strides == ((4, 8, 16) if use_p2 else (8, 16))
    assert det.strides == ((4, 8, 16, 32) if use_p2 else (8, 16, 32))
    assert isinstance(det.head, Decoupled4PtColorHead)
    for branch in det.head.branches:
        assert isinstance(branch, ScaleHeadBranch)
        assert branch.color_skip_proj is not None

    input_size = (288, 384)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, input_size[0], dtype=np.float32),
        np.linspace(0.0, 1.0, input_size[1], dtype=np.float32),
        indexing="ij",
    )
    sample = np.stack([xx, yy, 0.5 * (xx + yy)], axis=0)[None, ...].copy()
    sample[0, :, 40:90, 50:110] = 1.0
    sample[0, 0, 140:200, 180:250] = 0.9

    det.train()
    with torch.no_grad():
        for m in det.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 1.0
        outputs = det(torch.from_numpy(sample))
        for branch in det.head.branches:
            assert isinstance(branch, ScaleHeadBranch)
            assert branch.cls_out.bias is not None
            torch.nn.init.normal_(branch.cls_out.weight, std=0.08)
            torch.nn.init.constant_(branch.cls_out.bias, -2.0)
            torch.nn.init.normal_(branch.color_out.weight, std=0.1)
            torch.nn.init.normal_(branch.kpt_out.weight, std=0.1)

    expected_anchors = sum((288 // s) * (384 // s) for s in det.head.strides)
    assert outputs.cls_logits.shape == (1, expected_anchors, 2)

    det.eval()
    art = export_detector(det, tmp_path, stem=f"p2_{use_p2}", input_size=input_size, max_det=32)
    assert not art.forbidden_ops_found
    assert FORBIDDEN_ONNX_OPS.isdisjoint(art.onnx_op_types)

    wrapper = ExportableArmorDetector(det, max_det=32, nms_iou=0.45).eval()
    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(sample)).numpy()

    core = ov.Core()
    compiled = core.compile_model(
        core.read_model(str(art.ov_xml_path)),
        "CPU",
        {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"},
    )
    ov_out = compiled.create_infer_request().infer([sample])[compiled.output(0)]
    assert_detections_allclose(ov_out, pt_out, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(
    ("experiment_name", "expected_run_name", "expected_strides", "expected_anchors"),
    [
        ("phase2_hgnetv2_b0_p3p4", "phase2_hgnetv2_b0_p3p4_480x640", (8, 16), 6000),
        ("phase2_hgnetv2_b1_acc", "phase2_hgnetv2_b1_acc_480x640", (8, 16), 6000),
        ("phase2_hgnetv2_b0_p2", "phase2_hgnetv2_b0_p2_480x640", (4, 8, 16), 25200),
        ("phase2_mnv4_small_p2", "phase2_mnv4_small_p2_480x640", (4, 8, 16), 25200),
    ],
)
def test_phase2_hydra_experiment_configs_compose_and_forward(
    experiment_name: str,
    expected_run_name: str,
    expected_strides: tuple[int, ...],
    expected_anchors: int,
):
    with initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg = compose(
            config_name="train",
            overrides=[
                f"experiment={experiment_name}",
                "model.backbone.pretrained=false",
            ],
        )

    assert cfg.experiment_name == expected_run_name
    assert tuple(cfg.data.input_size) == (480, 640)
    assert cfg.model.loss.cls_loss_type == "vfl"
    assert float(cfg.model.loss.tal_gamma) > 0.0
    assert float(cfg.model.loss.edge_weight) > 0.0

    detector = instantiate(cfg.model.detector).eval()
    criterion = instantiate(cfg.model.loss)
    instantiate(cfg.model.module, detector=detector, criterion=criterion)

    assert detector.head.strides == expected_strides
    with torch.no_grad():
        outputs = detector(torch.zeros(1, 3, 480, 640))
    assert outputs.cls_logits.shape == (1, expected_anchors, 2)
    assert outputs.decoded_kpts.shape == (1, expected_anchors, 4, 2)
