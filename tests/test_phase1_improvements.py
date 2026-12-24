"""Unit tests verifying Phase 1 speed & accuracy improvements and Hydra experiment configs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import openvino as ov
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from armor_vision.data.transforms import (
    TrainAugmentConfig,
    TrainAugmentPipeline,
    apply_mild_blur,
    apply_safe_photometric,
    letterbox_image,
)
from armor_vision.deploy.export_ov import (
    FORBIDDEN_ONNX_OPS,
    ExportableArmorDetector,
    export_detector,
    read_checkpoint_input_size,
)
from armor_vision.models import (
    PAFPN,
    ArmorDetectionLoss,
    ArmorDetector,
    ArmorLitModule,
    Decoupled4PtColorHead,
    TimmBackbone,
)
from armor_vision.models.heads.decoupled_head import ScaleHeadBranch
from armor_vision.models.necks.pafpn import DWConvBNAct
from tests.parity_utils import assert_detections_allclose

_CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def test_timm_backbone_builtin_imagenet_normalization_matches_manual():
    torch.manual_seed(0)
    bb_norm = TimmBackbone("hgnetv2_b0", pretrained=False, normalize_input=True).eval()
    bb_raw = TimmBackbone("hgnetv2_b0", pretrained=False, normalize_input=False).eval()
    bb_raw.load_state_dict(bb_norm.state_dict(), strict=True)

    x = torch.rand(1, 3, 240, 320, dtype=torch.float32)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    with torch.no_grad():
        feats_builtin = bb_norm(x)
        feats_manual = bb_raw((x - mean) / std)

    for f_a, f_b in zip(feats_builtin, feats_manual, strict=True):
        torch.testing.assert_close(f_a, f_b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("backbone_name", "dw_sem", "dw_geo"),
    [
        ("hgnetv2_b0", True, True),
        ("hgnetv2_b0", True, False),
        ("mobilenetv4_conv_small", True, True),
    ],
)
def test_dw_head_rectangular_4_3_forward_and_openvino_parity(
    tmp_path: Path,
    backbone_name: str,
    dw_sem: bool,
    dw_geo: bool,
):
    torch.manual_seed(0)
    bb = TimmBackbone(backbone_name, pretrained=False, normalize_input=True)
    neck = PAFPN(in_channels=bb.out_channels, out_channels=(64, 96, 128), num_blocks=1, act="relu")
    head = Decoupled4PtColorHead(
        in_channels=neck.out_channels,
        strides=bb.out_strides,
        feat_channels=64,
        act="relu",
        depthwise_sem=dw_sem,
        depthwise_geo=dw_geo,
    )
    det = ArmorDetector(backbone=bb, neck=neck, head=head)

    # Confirm expected DWConvBNAct wiring in semantic vs geometry towers
    for branch in head.branches:
        assert isinstance(branch, ScaleHeadBranch)
        assert isinstance(branch.sem_tower[0], DWConvBNAct) is dw_sem
        assert isinstance(branch.geo_tower[0], DWConvBNAct) is dw_geo

    # 4:3 rectangular input divisible by 32: 256x320? 224x320 -> 4:3 exact is 288x384 (9*32 x 12*32)
    input_size = (288, 384)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, input_size[0], dtype=np.float32),
        np.linspace(0.0, 1.0, input_size[1], dtype=np.float32),
        indexing="ij",
    )
    sample = np.stack([xx, yy, 0.5 * (xx + yy)], axis=0)[None, ...].copy()
    sample[0, :, 40:90, 50:110] = 1.0
    sample[0, 0, 140:200, 180:250] = 0.9
    sample[0, 2, 100:150, 260:320] = 0.95

    # Populate BN stats and non-degenerate score spread so Top-K order has no FP32 ties
    det.train()
    with torch.no_grad():
        for m in det.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 1.0
        outputs = det(torch.from_numpy(sample))
        for branch in head.branches:
            assert isinstance(branch, ScaleHeadBranch)
            assert branch.cls_out.bias is not None
            torch.nn.init.normal_(branch.cls_out.weight, std=0.08)
            torch.nn.init.constant_(branch.cls_out.bias, -2.0)
            torch.nn.init.normal_(branch.color_out.weight, std=0.1)
            torch.nn.init.normal_(branch.kpt_out.weight, std=0.1)

    expected_anchors = (
        (288 // 8) * (384 // 8) + (288 // 16) * (384 // 16) + (288 // 32) * (384 // 32)
    )
    assert outputs.cls_logits.shape == (1, expected_anchors, 2)
    assert outputs.decoded_kpts.shape == (1, expected_anchors, 4, 2)

    det.eval()
    artifacts = export_detector(
        detector=det,
        output_dir=tmp_path,
        stem=f"{backbone_name}_rect",
        input_size=input_size,
        max_det=32,
        nms_iou=0.45,
    )
    assert not artifacts.forbidden_ops_found
    assert FORBIDDEN_ONNX_OPS.isdisjoint(artifacts.onnx_op_types)

    graph = onnx.load(str(artifacts.onnx_path))
    props = {p.key: p.value for p in graph.metadata_props}
    assert props["input_size_hw"] == "288,384"

    wrapper = ExportableArmorDetector(det, max_det=32, nms_iou=0.45).eval()
    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(sample)).numpy()

    core = ov.Core()
    compiled = core.compile_model(
        core.read_model(str(artifacts.ov_xml_path)),
        "CPU",
        {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"},
    )
    ov_out = compiled.create_infer_request().infer([sample])[compiled.output(0)]
    assert_detections_allclose(ov_out, pt_out, atol=2e-3, rtol=2e-3)


def test_safe_photometric_preserves_channel_ordering_and_close_augment_disables_warps():
    # Pure red-dominant and blue-dominant patches (BGR layout)
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:60, :, :] = (20, 40, 210)  # Red patch: R > G > B
    img[60:, :, :] = (210, 40, 20)  # Blue patch: B > G > R

    rng = np.random.default_rng(7)
    for _ in range(10):
        aug = apply_safe_photometric(img, rng=rng)
        assert aug.shape == img.shape and aug.dtype == np.uint8
        # Monotonic identical LUT across channels must preserve R >= G >= B and B >= G >= R
        assert np.all(aug[:60, :, 2] >= aug[:60, :, 1])
        assert np.all(aug[:60, :, 1] >= aug[:60, :, 0])
        assert np.all(aug[60:, :, 0] >= aug[60:, :, 1])
        assert np.all(aug[60:, :, 1] >= aug[60:, :, 2])

    blurred = apply_mild_blur(img, rng=rng)
    assert blurred.shape == img.shape and blurred.dtype == np.uint8

    # Verify Stage-2 close-augment disables affine, photometric, and blur cleanly
    cfg = TrainAugmentConfig(
        input_size=(120, 160),
        hflip_prob=0.0,
        affine_prob=1.0,
        degrees=15.0,
        photometric_prob=1.0,
        blur_prob=1.0,
    )
    pipe = TrainAugmentPipeline(cfg)
    boxes = np.array([[20.0, 20.0, 80.0, 70.0]], dtype=np.float32)
    kpts = np.array([[[20.0, 20.0], [20.0, 70.0], [80.0, 70.0], [80.0, 20.0]]], dtype=np.float32)
    vis = np.ones((1, 4), dtype=bool)
    cls_ids = np.array([0], dtype=np.int64)
    col_ids = np.array([1], dtype=np.int64)

    pipe.set_close_augment(True)
    assert pipe.close_augment_enabled
    tensor_clean, out_boxes, out_kpts, _, _, _, _ = pipe(
        img, boxes, kpts, vis, cls_ids, col_ids, rng=np.random.default_rng(1)
    )
    expected_canvas, _ = letterbox_image(img, input_size=(120, 160))
    expected_rgb = expected_canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    np.testing.assert_allclose(tensor_clean.numpy(), expected_rgb, atol=1e-6)
    np.testing.assert_allclose(out_boxes, boxes, atol=1e-5)
    np.testing.assert_allclose(out_kpts, kpts, atol=1e-5)


def test_differential_backbone_lr_step_warmup_and_checkpoint_input_size(tmp_path: Path):
    bb = TimmBackbone("hgnetv2_b0", pretrained=False)
    neck = PAFPN(in_channels=bb.out_channels, out_channels=(64, 96, 128), num_blocks=1, act="relu")
    head = Decoupled4PtColorHead(
        in_channels=neck.out_channels, strides=bb.out_strides, feat_channels=64, act="relu"
    )
    det = ArmorDetector(bb, neck, head)
    lit = ArmorLitModule(
        detector=det,
        criterion=ArmorDetectionLoss(),
        lr=1.0e-3,
        backbone_lr_mult=0.2,
        warmup_epochs=2,
        min_lr_ratio=0.01,
        lr_scheduler_interval="step",
        close_aug_epochs=10,
    )
    # Attach minimal mock trainer metadata to exercise step-wise warmup calculation
    lit._trainer = SimpleNamespace(max_epochs=10, estimated_stepping_batches=100)  # type: ignore[assignment]
    cfg = lit.configure_optimizers()
    opt = cfg["optimizer"]
    sched_cfg = cfg["lr_scheduler"]
    assert isinstance(sched_cfg, dict)
    sched = sched_cfg["scheduler"]
    assert isinstance(sched, torch.optim.lr_scheduler.LambdaLR)
    assert sched_cfg.get("interval") == "step"

    # Backbone groups should have initial_lr = 0.2 * 1e-3, neck/head groups = 1e-3
    init_lrs = sorted({round(g["initial_lr"], 7) for g in opt.param_groups})
    assert init_lrs == [0.0002, 0.001]

    # Step 0 starts at 1/20 of base lr, peaks at step 19, decays by step 99
    lr_step0 = opt.param_groups[-1]["lr"]
    assert lr_step0 == pytest.approx(1e-3 / 20.0, rel=1e-4)
    for _ in range(19):
        opt.step()
        sched.step()
    lr_peak = opt.param_groups[-1]["lr"]
    assert lr_peak == pytest.approx(1e-3, rel=1e-4)
    for _ in range(81):
        opt.step()
        sched.step()
    lr_end = opt.param_groups[-1]["lr"]
    assert lr_end == pytest.approx(1e-5, rel=1e-4)

    # Checkpoint input_size persistence & fallback
    ckpt_with_size = tmp_path / "with_size.ckpt"
    ckpt_legacy = tmp_path / "legacy.ckpt"
    lit.input_size = (480, 640)
    payload: dict = {}
    lit.on_save_checkpoint(payload)
    torch.save(payload, ckpt_with_size)
    torch.save({}, ckpt_legacy)

    assert read_checkpoint_input_size(ckpt_with_size) == (480, 640)
    assert read_checkpoint_input_size(ckpt_legacy, default=(640, 640)) == (640, 640)


@pytest.mark.parametrize(
    ("experiment_name", "expected_run_name"),
    [
        ("phase1_hgnetv2_b0", "phase1_hgnetv2_b0_480x640"),
        ("phase1_hgnetv2_b0_acc", "phase1_hgnetv2_b0_acc_480x640"),
        ("phase1_mnv4_small", "phase1_mnv4_small_480x640"),
    ],
)
def test_phase1_hydra_experiment_configs_compose_and_forward(
    experiment_name: str,
    expected_run_name: str,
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
    detector = instantiate(cfg.model.detector).eval()
    criterion = instantiate(cfg.model.loss)
    lit_module = instantiate(cfg.model.module, detector=detector, criterion=criterion)
    assert lit_module.close_aug_epochs == 15
    assert lit_module.backbone_lr_mult < 1.0

    with torch.no_grad():
        outputs = detector(torch.zeros(1, 3, 480, 640))
    # 480x640 -> P3(60x80=4800) + P4(30x40=1200) + P5(15x20=300) = 6300 anchors
    assert outputs.cls_logits.shape == (1, 6300, 2)
    assert outputs.decoded_kpts.shape == (1, 6300, 4, 2)
