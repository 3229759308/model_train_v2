"""Hydra deployment export & optional NNCF INT8 PTQ entrypoint (`armor-export`)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from .data.schema import load_manifest
from .data.split import split_by_recording
from .deploy.export_ov import (
    export_detector,
    load_detector_from_checkpoint,
    read_checkpoint_input_size,
)
from .deploy.quantize import is_nncf_qat_model, run_nncf_ptq
from .eval.benchmark_ov import benchmark_openvino_model

log = logging.getLogger(__name__)


_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs")


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="export")
def main(cfg: DictConfig) -> None:
    if not cfg.get("checkpoint"):
        raise ValueError("Provide checkpoint=path/to/best.ckpt")

    output_dir = Path(cfg.get("output_dir") or HydraConfig.get().runtime.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(cfg.checkpoint).expanduser().resolve(strict=True)
    stem = str(cfg.get("stem") or ckpt_path.stem)
    if cfg.get("input_size") is not None:
        input_size = (int(cfg.input_size[0]), int(cfg.input_size[1]))
    else:
        input_size = read_checkpoint_input_size(ckpt_path, default=(640, 640))
    log.info("Export input_size (H, W): %s", input_size)

    detector = load_detector_from_checkpoint(
        ckpt_path,
        prefer_ema=bool(cfg.prefer_ema),
    )
    is_qat = is_nncf_qat_model(detector)
    if is_qat and not cfg.get("stem") and not stem.endswith("_qat_int8"):
        stem = f"{stem}_qat_int8"

    artifacts = export_detector(
        detector=detector,
        output_dir=output_dir,
        stem=stem,
        input_size=input_size,
        max_det=int(cfg.max_det),
        nms_iou=float(cfg.nms_iou),
        opset_version=int(cfg.opset_version),
        compress_to_fp16=bool(cfg.compress_to_fp16) and not is_qat,
    )
    log.info("Exported ONNX: %s", artifacts.onnx_path)
    if is_qat:
        log.info("Exported OpenVINO QAT INT8 IR: %s", artifacts.ov_xml_path)
        summary: dict[str, object] = {
            "quantization_mode": "qat_int8",
            "onnx": str(artifacts.onnx_path),
            "ov_int8_xml": str(artifacts.ov_xml_path),
            "ov_int8_bench": benchmark_openvino_model(
                artifacts.ov_xml_path, bench_iters=int(cfg.bench_iters)
            ).to_dict()
            if int(cfg.bench_iters) > 0
            else None,
        }
        if bool(cfg.quantize.enable):
            log.info("Checkpoint is already an NNCF QAT INT8 model; skipping redundant NNCF PTQ.")
    else:
        log.info("Exported OpenVINO FP32 IR: %s", artifacts.ov_xml_path)
        summary = {
            "quantization_mode": "fp32",
            "onnx": str(artifacts.onnx_path),
            "ov_fp32_xml": str(artifacts.ov_xml_path),
            "ov_fp32_bench": benchmark_openvino_model(
                artifacts.ov_xml_path, bench_iters=int(cfg.bench_iters)
            ).to_dict()
            if int(cfg.bench_iters) > 0
            else None,
        }

        if bool(cfg.quantize.enable):
            catalog = load_manifest(
                cfg.data.manifest_path, image_root_override=cfg.data.get("image_root")
            )
            split = split_by_recording(
                catalog,
                val_fraction=float(cfg.data.val_fraction),
                seed=int(cfg.data.split_seed),
            )
            int8_xml = output_dir / f"{stem}_ptq_int8.xml"
            run_nncf_ptq(
                fp32_xml_path=artifacts.ov_xml_path,
                out_xml_path=int8_xml,
                calibration_records=split.train,
                input_size=input_size,
                subset_size=int(cfg.quantize.subset_size),
                seed=int(cfg.quantize.seed),
                preset=str(cfg.quantize.preset),
                fast_bias_correction=bool(cfg.quantize.fast_bias_correction),
                stratified=bool(cfg.quantize.get("stratified", True)),
            )
            log.info("Exported OpenVINO PTQ INT8 IR: %s", int8_xml)
            summary["ov_int8_xml"] = str(int8_xml)
            if int(cfg.bench_iters) > 0:
                summary["ov_int8_bench"] = benchmark_openvino_model(
                    int8_xml, bench_iters=int(cfg.bench_iters)
                ).to_dict()

    (output_dir / "export_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
