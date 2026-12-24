"""Unit tests asserting ONNX & OpenVINO 2025.2 export parity and zero GatherElements ops."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import openvino as ov
import pytest
import torch

from armor_vision.data.schema import OUTPUT_FIELDS, SampleRecord
from armor_vision.deploy.export_ov import (
    FORBIDDEN_ONNX_OPS,
    ExportableArmorDetector,
    export_detector,
)
from armor_vision.deploy.quantize import run_nncf_ptq
from armor_vision.models import PAFPN, ArmorDetector, Decoupled4PtColorHead, TimmBackbone
from armor_vision.models.heads.decoupled_head import ScaleHeadBranch
from tests.parity_utils import assert_detections_allclose


def _build_tiny_detector(sample: np.ndarray) -> ArmorDetector:
    torch.manual_seed(0)
    backbone = TimmBackbone(model_name="hgnetv2_b0", pretrained=False)
    neck = PAFPN(in_channels=backbone.out_channels, out_channels=(64, 96, 128), num_blocks=1)
    head = Decoupled4PtColorHead(
        in_channels=neck.out_channels,
        strides=backbone.out_strides,
        feat_channels=64,
    )
    detector = ArmorDetector(backbone=backbone, neck=neck, head=head)
    # Populate realistic BatchNorm running stats and score spread so Top-K is non-degenerate
    detector.train()
    with torch.no_grad():
        for m in detector.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 1.0
        detector(torch.from_numpy(sample))
        for branch in head.branches:
            assert isinstance(branch, ScaleHeadBranch)
            assert branch.cls_out.bias is not None
            torch.nn.init.normal_(branch.cls_out.weight, std=0.08)
            torch.nn.init.constant_(branch.cls_out.bias, -2.0)
            torch.nn.init.normal_(branch.color_out.weight, std=0.1)
            torch.nn.init.normal_(branch.kpt_out.weight, std=0.1)
    return detector.eval()


def test_onnx_and_openvino_export_parity_and_clean_ops(tmp_path: Path):
    input_size = (320, 320)
    max_det = 32
    nms_iou = 0.45
    # Spatially structured synthetic frame (avoids degenerate white-noise Top-K ties)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, input_size[0], dtype=np.float32),
        np.linspace(0.0, 1.0, input_size[1], dtype=np.float32),
        indexing="ij",
    )
    sample = np.stack([xx, yy, 0.5 * (xx + yy)], axis=0)[None, ...].copy()
    sample[0, :, 60:110, 70:130] = 1.0
    sample[0, 0, 180:240, 190:260] = 0.9
    sample[0, 2, 120:170, 220:280] = 0.95
    rng = np.random.default_rng(123)

    detector = _build_tiny_detector(sample)

    artifacts = export_detector(
        detector=detector,
        output_dir=tmp_path,
        stem="test_armor",
        input_size=input_size,
        max_det=max_det,
        nms_iou=nms_iou,
    )

    assert artifacts.onnx_path.is_file()
    assert artifacts.ov_xml_path.is_file()
    assert artifacts.ov_bin_path.is_file()

    # 1. Verify NO GatherElements / ScatterND ops exist in exported ONNX
    assert not artifacts.forbidden_ops_found
    assert FORBIDDEN_ONNX_OPS.isdisjoint(artifacts.onnx_op_types)

    # 2. Verify deployment contract metadata embedded in ONNX
    graph = onnx.load(str(artifacts.onnx_path))
    props = {p.key: p.value for p in graph.metadata_props}
    assert props["output_fields"] == ",".join(OUTPUT_FIELDS)
    assert props["coordinate_space"] == "model_input_pixels"

    # 3. Verify exact numerical parity across PyTorch, ONNX Runtime, and OpenVINO 2025.2 CPU
    wrapper = ExportableArmorDetector(detector, max_det=max_det, nms_iou=nms_iou).eval()
    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(sample)).numpy()

    ort_sess = ort.InferenceSession(str(artifacts.onnx_path), providers=["CPUExecutionProvider"])
    ort_out = ort_sess.run(None, {"images": sample})[0]

    core = ov.Core()
    ov_compiled = core.compile_model(
        core.read_model(str(artifacts.ov_xml_path)),
        "CPU",
        {
            "PERFORMANCE_HINT": "LATENCY",
            # Enforce FP32 on BF16-capable CPUs (e.g. GitHub Actions runners) for exact FP32 parity
            "INFERENCE_PRECISION_HINT": "f32",
        },
    )
    ov_out = ov_compiled.create_infer_request().infer([sample])[ov_compiled.output(0)]

    assert pt_out.shape == (1, max_det, 11)
    assert ort_out.shape == (1, max_det, 11)
    assert ov_out.shape == (1, max_det, 11)

    assert_detections_allclose(ort_out, pt_out, atol=1e-3, rtol=1e-3)
    assert_detections_allclose(ov_out, pt_out, atol=2e-3, rtol=2e-3)

    # 4. Smoke-test NNCF PTQ INT8 quantization on synthetic calibration frames
    calib_records = []
    for idx in range(4):
        img_path = tmp_path / f"calib_{idx}.png"
        frame = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
        cv2.imwrite(str(img_path), frame)
        calib_records.append(
            SampleRecord(
                image_path=img_path,
                label_path=img_path,
                relative_image=Path(img_path.name),
                width=320,
                height=240,
                class_ids=np.zeros((0,), dtype=np.int64),
                color_ids=np.zeros((0,), dtype=np.int64),
                bboxes_xyxy=np.zeros((0, 4), dtype=np.float32),
                keypoints_xy=np.zeros((0, 4, 2), dtype=np.float32),
                kpt_visible=np.zeros((0, 4), dtype=bool),
            )
        )

    int8_xml = tmp_path / "test_armor_int8.xml"
    run_nncf_ptq(
        fp32_xml_path=artifacts.ov_xml_path,
        out_xml_path=int8_xml,
        calibration_records=calib_records,
        input_size=input_size,
        subset_size=4,
    )
    assert int8_xml.is_file()
    int8_compiled = core.compile_model(
        core.read_model(str(int8_xml)), "CPU", {"PERFORMANCE_HINT": "LATENCY"}
    )
    int8_out = int8_compiled.create_infer_request().infer([sample])[int8_compiled.output(0)]
    assert int8_out.shape == (1, max_det, 11)
    assert np.isfinite(int8_out).all()


def test_assert_detections_allclose_permits_near_tie_and_rejects_mismatch():
    base = np.array(
        [
            [
                [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 1.0, 0.0, 0.41702],
                [50.0, 60.0, 61.0, 65.0, 41.0, 57.0, 63.0, 59.0, 1.0, 0.0, 0.41701],
                [90.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0, 97.0, 0.0, 2.0, 0.30000],
            ]
        ],
        dtype=np.float32,
    )
    # Swapping two near-tied rows with tiny FP32 drift must pass
    swapped = base[:, [1, 0, 2], :].copy()
    swapped[0, 0, :8] += 1e-4
    swapped[0, 0, 10] = 0.417018
    swapped[0, 1, 10] = 0.417015
    assert_detections_allclose(swapped, base, atol=1e-3, rtol=1e-3)

    # Real coordinate error exceeding atol + rtol * |x| must still fail
    bad_coord = swapped.copy()
    bad_coord[0, 0, 0] += 0.2
    with pytest.raises(AssertionError):
        assert_detections_allclose(bad_coord, base, atol=1e-3, rtol=1e-3)

    # Swapping rows with non-tied scores must still fail
    bad_rank = base[:, [0, 2, 1], :].copy()
    with pytest.raises(AssertionError):
        assert_detections_allclose(bad_rank, base, atol=1e-3, rtol=1e-3)
