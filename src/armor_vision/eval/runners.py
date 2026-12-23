"""Unified inference runners so offline evaluation compares PyTorch, ONNX, and OpenVINO IR fairly."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..data.schema import OUTPUT_FIELDS
from ..data.transforms import LetterboxMeta, preprocess_bgr_to_tensor
from ..models.detector import ArmorDetector
from ..models.postprocess import decode_single_fast_nms


class BaseInferenceRunner(ABC):
    """Uniform single-frame inference interface returning [N, 11] input-space detections."""

    name: str
    input_size: tuple[int, int]

    @abstractmethod
    def predict_bgr(self, image_bgr: np.ndarray) -> tuple[np.ndarray, LetterboxMeta]:
        """Run inference on an HxWx3 BGR frame and return (rows[N, 11], LetterboxMeta)."""


class OpenVINORunner(BaseInferenceRunner):
    """Runs any OpenVINO IR (.xml) or ONNX (.onnx) through OpenVINO CPU."""

    def __init__(
        self,
        model_path: str | Path,
        name: str | None = None,
        device: str = "CPU",
        performance_hint: str = "LATENCY",
    ):
        import openvino as ov

        self.model_path = Path(model_path).expanduser().resolve(strict=True)
        self.name = name or self.model_path.stem

        core = ov.Core()
        ov_model = core.read_model(str(self.model_path))
        self.compiled = core.compile_model(ov_model, device, {"PERFORMANCE_HINT": performance_hint})
        self.infer_req = self.compiled.create_infer_request()
        self.output_port = self.compiled.output(0)

        pshape = self.compiled.input(0).get_partial_shape()
        h = pshape[2].get_length() if pshape[2].is_static else 640
        w = pshape[3].get_length() if pshape[3].is_static else 640
        self.input_size = (int(h), int(w))
        self.input_dtype = (
            np.float16 if self.compiled.input(0).get_element_type() == ov.Type.f16 else np.float32
        )

        out_shape = self.compiled.output(0).get_partial_shape()
        if len(out_shape) != 3 or (
            out_shape[2].is_static and out_shape[2].get_length() != len(OUTPUT_FIELDS)
        ):
            raise ValueError(
                f"Expected [1, N, {len(OUTPUT_FIELDS)}] output for {self.model_path}, got {out_shape}"
            )

    def predict_bgr(self, image_bgr: np.ndarray) -> tuple[np.ndarray, LetterboxMeta]:
        blob, meta = preprocess_bgr_to_tensor(image_bgr, input_size=self.input_size)
        if self.input_dtype != np.float32:
            blob = blob.astype(self.input_dtype, copy=False)
        out = self.infer_req.infer([blob])[self.output_port]
        rows = np.asarray(out[0], dtype=np.float32)
        return rows, meta


class OnnxRunner(BaseInferenceRunner):
    """Runs an 11-column ONNX model via ONNX Runtime."""

    def __init__(self, model_path: str | Path, name: str | None = None):
        import onnxruntime as ort

        self.model_path = Path(model_path).expanduser().resolve(strict=True)
        self.name = name or self.model_path.stem
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name
        self.output_name = out.name
        self.input_size = (int(inp.shape[2]), int(inp.shape[3]))
        self.input_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32

    def predict_bgr(self, image_bgr: np.ndarray) -> tuple[np.ndarray, LetterboxMeta]:
        blob, meta = preprocess_bgr_to_tensor(image_bgr, input_size=self.input_size)
        if self.input_dtype != np.float32:
            blob = blob.astype(self.input_dtype, copy=False)
        out = self.session.run([self.output_name], {self.input_name: blob})[0]
        return np.asarray(out[0], dtype=np.float32), meta


class PyTorchCheckpointRunner(BaseInferenceRunner):
    """Runs an in-memory ArmorDetector directly in PyTorch using the exact export decoder."""

    def __init__(
        self,
        detector: ArmorDetector,
        name: str = "pytorch",
        input_size: tuple[int, int] = (640, 640),
        max_det: int = 100,
        nms_iou: float = 0.45,
        device: str | torch.device = "cpu",
    ):
        self.name = name
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.max_det = int(max_det)
        self.nms_iou = float(nms_iou)
        self.device = torch.device(device)
        self.detector = detector.to(self.device).eval()

    @torch.no_grad()
    def predict_bgr(self, image_bgr: np.ndarray) -> tuple[np.ndarray, LetterboxMeta]:
        blob, meta = preprocess_bgr_to_tensor(image_bgr, input_size=self.input_size)
        tensor = torch.from_numpy(blob).to(self.device)
        outputs = self.detector(tensor)
        rows = decode_single_fast_nms(outputs, max_det=self.max_det, nms_iou=self.nms_iou)[0]
        return rows.detach().cpu().numpy(), meta


class DetectionRunnerFactory:
    """Factory creating the appropriate runner from a model artifact path."""

    @staticmethod
    def from_path(
        model_path: str | Path,
        backend: str = "openvino",
        name: str | None = None,
        **kwargs: Any,
    ) -> BaseInferenceRunner:
        path = Path(model_path).expanduser().resolve(strict=True)
        suffix = path.suffix.lower()
        if suffix == ".xml":
            return OpenVINORunner(path, name=name, **kwargs)
        if suffix == ".onnx":
            if backend.lower() == "onnxruntime":
                return OnnxRunner(path, name=name)
            return OpenVINORunner(path, name=name, **kwargs)
        raise ValueError(
            f"Unsupported model extension '{suffix}' for {path}. "
            "Export .ckpt to .onnx/.xml first or pass an .xml/.onnx model."
        )
