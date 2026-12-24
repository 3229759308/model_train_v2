"""Deployment pipelines: static ONNX / OpenVINO 2025.2 IR export and NNCF PTQ / QAT."""

from .export_ov import (
    FORBIDDEN_ONNX_OPS,
    ExportableArmorDetector,
    ExportArtifacts,
    export_detector,
    load_detector_from_checkpoint,
    read_checkpoint_input_size,
)
from .quantize import build_head_ignored_scope, prepare_pytorch_qat, run_nncf_ptq

__all__ = [
    "ExportArtifacts",
    "ExportableArmorDetector",
    "FORBIDDEN_ONNX_OPS",
    "build_head_ignored_scope",
    "export_detector",
    "load_detector_from_checkpoint",
    "prepare_pytorch_qat",
    "read_checkpoint_input_size",
    "run_nncf_ptq",
]
