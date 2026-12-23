"""Evaluation metrics, OpenVINO benchmarking, unified model runners, and error visualizer."""

from .benchmark_ov import OpenVINOBenchmarkResult, benchmark_openvino_model
from .metrics import (
    ArmorMetricsAccumulator,
    ErrorSample,
    ThresholdMetrics,
    box_iou_matrix,
    corners_to_xyxy,
)
from .runners import (
    BaseInferenceRunner,
    DetectionRunnerFactory,
    OnnxRunner,
    OpenVINORunner,
    PyTorchCheckpointRunner,
)
from .visualizer import render_error_gallery

__all__ = [
    "ArmorMetricsAccumulator",
    "BaseInferenceRunner",
    "DetectionRunnerFactory",
    "ErrorSample",
    "OnnxRunner",
    "OpenVINOBenchmarkResult",
    "OpenVINORunner",
    "PyTorchCheckpointRunner",
    "ThresholdMetrics",
    "benchmark_openvino_model",
    "box_iou_matrix",
    "corners_to_xyxy",
    "render_error_gallery",
]
