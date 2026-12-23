"""INT8 quantization utilities: OpenVINO NNCF PTQ (with head protection) and PyTorch QAT prep."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..data.schema import SampleRecord
from ..data.transforms import preprocess_bgr_to_tensor

# Final 1x1 head output projections & post-processing ops sensitive to INT8 quantization
_SENSITIVE_HEAD_TOKENS = (
    "cls_out",
    "color_out",
    "box_out",
    "kpt_out",
    "TopK",
    "Gather",
    "Sigmoid",
    "ArgMax",
)


def build_head_ignored_scope(ov_model: Any) -> Any:
    """Protect final 1x1 head output convolutions and decode/NMS ops from INT8 degradation."""
    import nncf

    ignored_names: list[str] = []
    for op in ov_model.get_ordered_ops():
        name = op.get_friendly_name()
        op_type = op.get_type_name()
        if any(token in name for token in _SENSITIVE_HEAD_TOKENS) or op_type in (
            "TopK",
            "Gather",
            "NonMaxSuppression",
        ):
            ignored_names.append(name)
    return nncf.IgnoredScope(names=sorted(set(ignored_names)))


def run_nncf_ptq(
    fp32_xml_path: str | Path,
    out_xml_path: str | Path,
    calibration_records: Sequence[SampleRecord],
    input_size: tuple[int, int] = (640, 640),
    subset_size: int = 300,
    seed: int = 0,
    preset: str = "mixed",
    fast_bias_correction: bool = True,
) -> Path:
    """Run NNCF Post-Training Quantization on an FP32 OpenVINO IR using training samples only."""
    import nncf
    import openvino as ov

    if len(calibration_records) == 0:
        raise ValueError("calibration_records must be non-empty for NNCF PTQ")

    rng = np.random.default_rng(seed)
    count = min(int(subset_size), len(calibration_records))
    chosen_idx = rng.choice(len(calibration_records), size=count, replace=False)
    chosen_paths = [str(calibration_records[int(i)].image_path) for i in chosen_idx]

    def transform_fn(img_path: str) -> np.ndarray:
        frame = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Failed to read calibration image: {img_path}")
        blob, _ = preprocess_bgr_to_tensor(frame, input_size=input_size)
        return blob

    calib_dataset = nncf.Dataset(chosen_paths, transform_fn)
    core = ov.Core()
    ov_model = core.read_model(str(Path(fp32_xml_path).expanduser().resolve(strict=True)))
    ignored_scope = build_head_ignored_scope(ov_model)

    nncf_preset = (
        nncf.QuantizationPreset.MIXED
        if preset.lower() == "mixed"
        else nncf.QuantizationPreset.PERFORMANCE
    )

    quantized = nncf.quantize(
        model=ov_model,
        calibration_dataset=calib_dataset,
        preset=nncf_preset,
        subset_size=count,
        ignored_scope=ignored_scope,
        fast_bias_correction=bool(fast_bias_correction),
    )

    out_path = Path(out_xml_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(quantized, str(out_path), compress_to_fp16=False)
    return out_path


def prepare_pytorch_qat(
    detector: Any,
    calibration_loader: Any,
    subset_size: int = 128,
    preset: str = "mixed",
) -> Any:
    """Insert NNCF fake-quantization nodes into a PyTorch ArmorDetector for QAT fine-tuning."""
    import nncf

    def transform_fn(batch: dict[str, Any]):
        return batch["images"]

    calib_dataset = nncf.Dataset(calibration_loader, transform_fn)
    nncf_preset = (
        nncf.QuantizationPreset.MIXED
        if preset.lower() == "mixed"
        else nncf.QuantizationPreset.PERFORMANCE
    )
    ignored = nncf.IgnoredScope(
        patterns=[r".*cls_out.*", r".*color_out.*", r".*box_out.*", r".*kpt_out.*"]
    )
    return nncf.quantize(
        model=detector,
        calibration_dataset=calib_dataset,
        preset=nncf_preset,
        subset_size=int(subset_size),
        ignored_scope=ignored,
    )
