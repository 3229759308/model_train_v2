"""Unit tests for Phase 3 QAT pipeline, stratified calibration, and OpenVINO INT8 export."""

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
from omegaconf import OmegaConf

from armor_vision.data.schema import SampleRecord
from armor_vision.deploy.export_ov import (
    FORBIDDEN_ONNX_OPS,
    export_detector,
    load_detector_from_checkpoint,
)
from armor_vision.deploy.quantize import (
    get_qat_quantizer_param_ids,
    is_nncf_qat_model,
    prepare_pytorch_qat,
    select_stratified_calibration_records,
    set_qat_quantizers_frozen,
)
from armor_vision.eval.benchmark_ov import benchmark_openvino_model
from armor_vision.models import (
    PAFPN,
    ArmorDetectionLoss,
    ArmorDetector,
    ArmorLitModule,
    Decoupled4PtColorHead,
    TimmBackbone,
)
from armor_vision.models.heads.decoupled_head import ScaleHeadBranch

_CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def _dummy_record(idx: int, cls_id: int | None, col_id: int | None, size_px: float) -> SampleRecord:
    p = Path(f"img_{idx}.jpg")
    if cls_id is None or col_id is None:
        return SampleRecord(
            image_path=p,
            label_path=p,
            relative_image=p,
            width=640,
            height=480,
            class_ids=np.zeros((0,), dtype=np.int64),
            color_ids=np.zeros((0,), dtype=np.int64),
            bboxes_xyxy=np.zeros((0, 4), dtype=np.float32),
            keypoints_xy=np.zeros((0, 4, 2), dtype=np.float32),
            kpt_visible=np.zeros((0, 4), dtype=bool),
        )
    box = np.array([[100.0, 100.0, 100.0 + size_px, 100.0 + size_px]], dtype=np.float32)
    kpts = np.array(
        [
            [
                [100.0, 100.0],
                [100.0, 100.0 + size_px],
                [100.0 + size_px, 100.0 + size_px],
                [100.0 + size_px, 100.0],
            ]
        ],
        dtype=np.float32,
    )
    return SampleRecord(
        image_path=p,
        label_path=p,
        relative_image=p,
        width=640,
        height=480,
        class_ids=np.array([cls_id], dtype=np.int64),
        color_ids=np.array([col_id], dtype=np.int64),
        bboxes_xyxy=box,
        keypoints_xy=kpts,
        kpt_visible=np.ones((1, 4), dtype=bool),
    )


def test_stratified_calibration_covers_minority_dark_outpost_and_small_strata():
    records: list[SampleRecord] = []
    idx = 0
    # Majority class: 100 blue infantry medium
    for _ in range(100):
        records.append(_dummy_record(idx, cls_id=0, col_id=0, size_px=24.0))
        idx += 1
    # Minority strata: 4 dark outpost small, 4 red infantry small, 4 empty backgrounds
    for _ in range(4):
        records.append(_dummy_record(idx, cls_id=1, col_id=2, size_px=10.0))
        idx += 1
    for _ in range(4):
        records.append(_dummy_record(idx, cls_id=0, col_id=1, size_px=12.0))
        idx += 1
    for _ in range(4):
        records.append(_dummy_record(idx, cls_id=None, col_id=None, size_px=0.0))
        idx += 1

    chosen = select_stratified_calibration_records(records, subset_size=16, seed=0)
    assert len(chosen) == 16

    n_dark_outpost = sum(
        1 for r in chosen if len(r.class_ids) > 0 and r.class_ids[0] == 1 and r.color_ids[0] == 2
    )
    n_red_small = sum(
        1 for r in chosen if len(r.class_ids) > 0 and r.class_ids[0] == 0 and r.color_ids[0] == 1
    )
    n_bg = sum(1 for r in chosen if len(r.class_ids) == 0)
    # Round-robin across 4 strata guarantees 4 samples from each minority bucket
    assert n_dark_outpost == 4
    assert n_red_small == 4
    assert n_bg == 4


def test_pytorch_qat_optimizer_freeze_ckpt_roundtrip_and_openvino_int8_export(tmp_path: Path):
    torch.manual_seed(0)
    input_size = (288, 384)
    bb = TimmBackbone("hgnetv2_b0", pretrained=False, normalize_input=True)
    neck = PAFPN(
        in_channels=bb.out_channels,
        out_channels=(64, 96, 128),
        num_blocks=1,
        act="relu",
        drop_p5_out=True,
    )
    head = Decoupled4PtColorHead(
        in_channels=neck.out_channels,
        strides=bb.out_strides[:2],
        feat_channels=64,
        act="relu",
        depthwise_sem=True,
        depthwise_geo=True,
        color_skip=True,
    )
    det = ArmorDetector(backbone=bb, neck=neck, head=head)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, input_size[0], dtype=np.float32),
        np.linspace(0.0, 1.0, input_size[1], dtype=np.float32),
        indexing="ij",
    )
    sample = np.stack([xx, yy, 0.5 * (xx + yy)], axis=0)[None, ...].copy()
    sample[0, :, 40:90, 50:110] = 1.0
    sample_t = torch.from_numpy(sample)

    det.train()
    with torch.no_grad():
        for m in det.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 1.0
        det(sample_t)
        for branch in head.branches:
            assert isinstance(branch, ScaleHeadBranch)
            assert branch.cls_out.bias is not None
            torch.nn.init.normal_(branch.cls_out.weight, std=0.08)
            torch.nn.init.constant_(branch.cls_out.bias, -2.0)

    qdet = prepare_pytorch_qat(
        detector=det,
        calibration_source=[sample_t, sample_t * 0.5],
        input_size=input_size,
        subset_size=2,
        preset="mixed",
        device="cpu",
    )
    assert is_nncf_qat_model(qdet)
    # Final 4-corner & box output projections must stay strictly FP32 (never output-quantized)
    for mod_name, _ in qdet.named_modules():
        if "external_quantizers" in mod_name:
            assert "kpt_out" not in mod_name
            assert "box_out" not in mod_name
            assert "cls_out" not in mod_name
            assert "color_out" not in mod_name
    quant_param_ids = get_qat_quantizer_param_ids(qdet)
    assert len(quant_param_ids) > 0

    # Verify ArmorLitModule puts all quantizer params into weight_decay=0.0 with qat_quantizer_lr_mult
    lit = ArmorLitModule(
        detector=qdet,
        criterion=ArmorDetectionLoss(),
        lr=1.0e-3,
        backbone_lr_mult=0.25,
        qat_quantizer_lr_mult=0.1,
        qat_freeze_quantizers_last_epochs=2,
        warmup_epochs=1,
        ema_decay=0.99,
        ema_tau=10.0,
    )
    lit.setup("fit")
    lit._trainer = SimpleNamespace(max_epochs=10, estimated_stepping_batches=100)  # type: ignore[assignment]
    opt_cfg = lit.configure_optimizers()
    opt = opt_cfg["optimizer"]

    qat_groups = [g for g in opt.param_groups if any(id(p) in quant_param_ids for p in g["params"])]
    assert len(qat_groups) == 1
    assert qat_groups[0]["weight_decay"] == 0.0
    assert qat_groups[0]["initial_lr"] == pytest.approx(1.0e-4, rel=1e-5)
    assert all(id(p) in quant_param_ids for p in qat_groups[0]["params"])

    # Verify one QAT training step updates weights with finite gradients
    qdet.train()
    out = qdet(sample_t)
    loss = (
        out.cls_logits.pow(2).mean()
        + out.kpts_offset.pow(2).mean()
        + out.color_logits.pow(2).mean()
        + out.box_ltrb.pow(2).mean()
    )
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in qdet.parameters())
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert lit.ema is not None
    lit.ema.update(qdet)

    # Verify freezing & unfreezing quantizer range params
    frozen_cnt = set_qat_quantizers_frozen(qdet, frozen=True)
    assert frozen_cnt == len(quant_param_ids)
    assert all(not p.requires_grad for p in qdet.parameters() if id(p) in quant_param_ids)
    set_qat_quantizers_frozen(qdet, frozen=False)
    assert all(p.requires_grad for p in qdet.parameters() if id(p) in quant_param_ids)

    # Persist checkpoint and verify standalone load_detector_from_checkpoint restores QAT graph + EMA
    with initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg = compose(
            config_name="train",
            overrides=[
                "experiment=phase3_hgnetv2_b0_p3p4_qat",
                "model.backbone.pretrained=false",
            ],
        )
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    assert isinstance(model_cfg, dict)
    lit.model_config = {str(k): v for k, v in model_cfg.items()}
    lit.input_size = input_size

    ckpt_path = tmp_path / "qat_best.ckpt"
    payload: dict = {"state_dict": lit.state_dict()}
    lit.on_save_checkpoint(payload)
    assert payload.get("is_qat") is True
    assert "nncf_config" in payload
    torch.save(payload, ckpt_path)

    reloaded = load_detector_from_checkpoint(ckpt_path, prefer_ema=True)
    assert is_nncf_qat_model(reloaded)

    # Export QAT detector -> clean QDQ ONNX -> OpenVINO 2025.2 INT8 IR
    artifacts = export_detector(
        detector=reloaded,
        output_dir=tmp_path,
        stem="qat_test",
        input_size=input_size,
        max_det=32,
        nms_iou=0.45,
    )
    assert not artifacts.forbidden_ops_found
    assert FORBIDDEN_ONNX_OPS.isdisjoint(artifacts.onnx_op_types)
    assert "QuantizeLinear" in artifacts.onnx_op_types
    assert "DequantizeLinear" in artifacts.onnx_op_types

    graph = onnx.load(str(artifacts.onnx_path))
    props = {p.key: p.value for p in graph.metadata_props}
    assert props["quantization_mode"] == "qat_int8"
    assert props["input_size_hw"] == "288,384"

    # Confirm OpenVINO executes the exported QAT IR with native INT8 convolutions
    bench = benchmark_openvino_model(artifacts.ov_xml_path, warmup_iters=2, bench_iters=5)
    assert bench.int8_conv_ratio > 0.70

    core = ov.Core()
    compiled = core.compile_model(
        core.read_model(str(artifacts.ov_xml_path)), "CPU", {"PERFORMANCE_HINT": "LATENCY"}
    )
    ov_out = compiled.create_infer_request().infer([sample])[compiled.output(0)]
    assert ov_out.shape == (1, 32, 11)
    assert np.isfinite(ov_out).all()


@pytest.mark.parametrize(
    ("experiment_name", "expected_run_name"),
    [
        ("phase3_hgnetv2_b1_acc_qat", "phase3_hgnetv2_b1_acc_qat_480x640"),
        ("phase3_hgnetv2_b0_p3p4_qat", "phase3_hgnetv2_b0_p3p4_qat_480x640"),
    ],
)
def test_phase3_qat_hydra_configs_compose_cleanly(experiment_name: str, expected_run_name: str):
    with initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg = compose(config_name="train", overrides=[f"experiment={experiment_name}"])

    assert cfg.experiment_name == expected_run_name
    assert bool(cfg.qat.enable) is True
    assert bool(cfg.qat.stratified) is True
    assert str(cfg.trainer.precision) == "32-true"
    assert int(cfg.trainer.accumulate_grad_batches) == 2

    detector = instantiate(cfg.model.detector).eval()
    criterion = instantiate(cfg.model.loss)
    lit_module = instantiate(cfg.model.module, detector=detector, criterion=criterion)
    assert lit_module.qat_quantizer_lr_mult == pytest.approx(0.1)
    assert lit_module.qat_freeze_quantizers_last_epochs == 3
    assert lit_module.close_aug_epochs == 5
    assert detector.head.strides == (8, 16)
