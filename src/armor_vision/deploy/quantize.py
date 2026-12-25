"""INT8 quantization utilities: stratified calibration, OpenVINO NNCF PTQ, and PyTorch QAT."""

from __future__ import annotations

import logging
import math
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from ..data.schema import SampleRecord
from ..data.transforms import preprocess_bgr_to_tensor

log = logging.getLogger(__name__)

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

QAT_HEAD_IGNORED_PATTERNS: tuple[str, ...] = (
    r".*cls_out.*",
    r".*color_out.*",
    r".*box_out.*",
    r".*kpt_out.*",
    r".*ScaleHeadBranch\[\d+\]/relu_.*",
    r".*Decoupled4PtColorHead\[head\]/(?!ModuleList).*",
)


def install_nncf_torch_fallback() -> None:
    """Install pure-PyTorch quantization fallback when C++/CUDA compilers are absent.

    Avoids NNCF JIT-compilation failures in runtime-only containers without `g++` or `nvcc`
    while keeping full CUDA and CPU autograd support via NNCF's own `ReferenceQuantizedFunctions`.
    """
    from nncf.torch.quantization import extensions as nncf_ext
    from nncf.torch.quantization.reference import ReferenceQuantizedFunctions as rq

    class _TorchQuantFallback:
        @staticmethod
        def Quantize_forward(input_: Any, input_low: Any, input_range: Any, levels: int) -> Any:
            return rq.Quantize_forward(input_, input_low, input_range, levels)

        @staticmethod
        def Quantize_backward(
            grad_output: Any,
            input_: Any,
            input_low: Any,
            input_range: Any,
            levels: int,
            level_low: int,
            level_high: int,
            *args: Any,
        ) -> Any:
            del args
            output = rq.Quantize_forward(input_, input_low, input_range, levels)
            return rq.Quantize_backward(
                grad_output, input_, input_low, input_range, output, level_low, level_high
            )

    if shutil.which("g++") is None and shutil.which("c++") is None:
        cpu_ns: Any = nncf_ext.QuantizedFunctionsCPU
        if getattr(cpu_ns, "_loaded_namespace", None) is None:
            cpu_ns._loaded_namespace = _TorchQuantFallback

    if torch.cuda.is_available() and shutil.which("nvcc") is None:
        cuda_ns: Any = nncf_ext.QuantizedFunctionsCUDA
        if getattr(cuda_ns, "_loaded_namespace", None) is None:
            cuda_ns._loaded_namespace = _TorchQuantFallback


def _record_stratum_key(record: SampleRecord, ref_width: float = 640.0) -> tuple[int, int, str]:
    """Assign a calibration stratum `(class_id, color_id, size_bucket)` prioritizing rare cases."""
    n = int(len(record.class_ids))
    if n == 0:
        return (-1, -1, "bg")

    scale = float(ref_width) / float(max(record.width, 1))
    best_priority = (-1, -1, float("inf"))
    best_key = (0, 0, "medium")

    for i in range(n):
        cls_id = int(record.class_ids[i])
        col_id = int(record.color_ids[i])
        x1, y1, x2, y2 = (float(v) for v in record.bboxes_xyxy[i])
        area_px = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        size_640 = math.sqrt(area_px) * scale
        if size_640 < 16.0:
            bucket = "small"
        elif size_640 < 32.0:
            bucket = "medium"
        else:
            bucket = "large"

        # Prioritize dark color (2) > outpost class (1) > smallest object size so rare slices
        # always receive balanced calibration coverage.
        priority = (1 if col_id == 2 else 0, 1 if cls_id == 1 else 0, -size_640)
        if priority > best_priority:
            best_priority = priority
            best_key = (cls_id, col_id, bucket)

    return best_key


def select_stratified_calibration_records(
    records: Sequence[SampleRecord],
    subset_size: int = 300,
    seed: int = 0,
    ref_width: float = 640.0,
) -> list[SampleRecord]:
    """Select a stratified calibration subset balanced across class, color, and size buckets."""
    if len(records) == 0:
        raise ValueError("calibration_records must be non-empty")

    count = min(int(subset_size), len(records))
    rng = np.random.default_rng(int(seed))

    buckets: dict[tuple[int, int, str], list[int]] = {}
    for idx, rec in enumerate(records):
        key = _record_stratum_key(rec, ref_width=ref_width)
        buckets.setdefault(key, []).append(idx)

    # Shuffle indices within each stratum deterministically
    ordered_keys = sorted(buckets.keys())
    queues: list[list[int]] = []
    for key in ordered_keys:
        idxs = buckets[key]
        perm = rng.permutation(len(idxs))
        queues.append([idxs[int(p)] for p in perm])

    # Round-robin across strata guarantees minority dark/outpost/small targets are covered evenly
    selected_indices: list[int] = []
    cursor = [0] * len(queues)
    while len(selected_indices) < count:
        progressed = False
        for q_idx, q in enumerate(queues):
            pos = cursor[q_idx]
            if pos < len(q):
                selected_indices.append(q[pos])
                cursor[q_idx] = pos + 1
                progressed = True
                if len(selected_indices) >= count:
                    break
        if not progressed:
            break

    return [records[i] for i in selected_indices]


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
    stratified: bool = True,
) -> Path:
    """Run NNCF Post-Training Quantization on an FP32 OpenVINO IR using training samples only."""
    import nncf
    import openvino as ov

    if len(calibration_records) == 0:
        raise ValueError("calibration_records must be non-empty for NNCF PTQ")

    if stratified:
        chosen_records = select_stratified_calibration_records(
            calibration_records,
            subset_size=subset_size,
            seed=seed,
            ref_width=float(input_size[1]),
        )
    else:
        rng = np.random.default_rng(seed)
        count = min(int(subset_size), len(calibration_records))
        chosen_idx = rng.choice(len(calibration_records), size=count, replace=False)
        chosen_records = [calibration_records[int(i)] for i in chosen_idx]

    chosen_paths = [str(rec.image_path) for rec in chosen_records]
    count = len(chosen_paths)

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


def is_nncf_qat_model(model: nn.Module) -> bool:
    """Return True if `model` is wrapped by NNCF PyTorch quantization."""
    if not hasattr(model, "nncf"):
        return False
    import nncf.torch

    return bool(nncf.torch.is_wrapped_model(model))


def get_nncf_qat_config(model: nn.Module) -> dict[str, Any]:
    """Extract serializable NNCF graph/quantizer configuration for checkpoint persistence."""
    import nncf.torch

    return dict(nncf.torch.get_config(model))


def restore_nncf_qat_model(
    detector: nn.Module,
    nncf_config: dict[str, Any],
    input_size: tuple[int, int] = (480, 640),
) -> Any:
    """Rebuild an NNCF-wrapped QAT detector structure from saved `nncf_config` before loading weights."""
    import nncf.torch

    install_nncf_torch_fallback()
    in_h, in_w = int(input_size[0]), int(input_size[1])
    example_input = torch.zeros((1, 3, in_h, in_w), dtype=torch.float32)
    return nncf.torch.load_from_config(detector.cpu().eval(), nncf_config, example_input)


def set_qat_export_mode(model: nn.Module, use_qdq: bool = True) -> int:
    """Configure all NNCF fake-quantizer modules for ONNX QDQ or FakeQuantize export."""
    from nncf.torch.quantization.layers import BaseQuantizer, QuantizerExportMode

    mode = (
        QuantizerExportMode.ONNX_QUANTIZE_DEQUANTIZE_PAIRS
        if use_qdq
        else QuantizerExportMode.FAKE_QUANTIZE
    )
    count = 0
    for module in model.modules():
        if isinstance(module, BaseQuantizer):
            module.set_export_mode(mode)
            count += 1
    return count


def get_qat_quantizer_param_ids(model: nn.Module) -> set[int]:
    """Return `id(param)` for all floating-point learnable params owned by NNCF `BaseQuantizer`s."""
    if not is_nncf_qat_model(model):
        return set()
    from nncf.torch.quantization.layers import BaseQuantizer

    ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, BaseQuantizer):
            for param in module.parameters():
                if param.is_floating_point():
                    ids.add(id(param))
    return ids


def set_qat_quantizers_frozen(model: nn.Module, frozen: bool = True) -> int:
    """Freeze or unfreeze floating-point NNCF quantizer range params (`scale`/`input_low`/`range`)."""
    if not is_nncf_qat_model(model):
        return 0
    from nncf.torch.quantization.layers import BaseQuantizer

    count = 0
    for module in model.modules():
        if isinstance(module, BaseQuantizer):
            for param in module.parameters():
                if param.is_floating_point():
                    param.requires_grad_(not frozen)
                    count += 1
    return count


def prepare_pytorch_qat(
    detector: nn.Module,
    calibration_source: Sequence[SampleRecord] | Iterable[Any],
    input_size: tuple[int, int] = (480, 640),
    subset_size: int = 300,
    seed: int = 0,
    preset: str = "mixed",
    stratified: bool = True,
    device: str | torch.device | None = None,
) -> Any:
    """Insert NNCF fake-quantization nodes into a PyTorch ArmorDetector for QAT fine-tuning.

    Accepts either a sequence of `SampleRecord` (using stratified calibration + exact deployment
    preprocessing) or an iterable/DataLoader yielding image tensors or `{"images": tensor}` dicts.
    """
    import nncf

    install_nncf_torch_fallback()

    target_device = (
        torch.device(device)
        if device is not None
        else next(detector.parameters()).device
        if any(True for _ in detector.parameters())
        else torch.device("cpu")
    )
    detector = detector.to(target_device).eval()

    is_record_seq = (
        isinstance(calibration_source, Sequence)
        and len(calibration_source) > 0
        and isinstance(calibration_source[0], SampleRecord)
    )

    if is_record_seq:
        records = list(calibration_source)  # type: ignore[arg-type]
        if stratified:
            chosen = select_stratified_calibration_records(
                records,
                subset_size=subset_size,
                seed=seed,
                ref_width=float(input_size[1]),
            )
        else:
            rng = np.random.default_rng(int(seed))
            n_pick = min(int(subset_size), len(records))
            idxs = rng.choice(len(records), size=n_pick, replace=False)
            chosen = [records[int(i)] for i in idxs]

        paths = [str(rec.image_path) for rec in chosen]
        effective_subset = len(paths)

        def _transform_path(img_path: str) -> torch.Tensor:
            frame = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Failed to read QAT calibration image: {img_path}")
            blob, _ = preprocess_bgr_to_tensor(frame, input_size=input_size)
            return torch.from_numpy(blob).to(device=target_device, dtype=torch.float32)

        calib_dataset = nncf.Dataset(paths, _transform_path)
    else:
        effective_subset = int(subset_size)

        def _transform_batch(item: Any) -> torch.Tensor:
            tensor = item["images"] if isinstance(item, dict) else item
            return tensor.to(device=target_device, dtype=torch.float32)

        calib_dataset = nncf.Dataset(calibration_source, _transform_batch)

    nncf_preset = (
        nncf.QuantizationPreset.MIXED
        if preset.lower() == "mixed"
        else nncf.QuantizationPreset.PERFORMANCE
    )
    ignored = nncf.IgnoredScope(patterns=list(QAT_HEAD_IGNORED_PATTERNS))
    log.info(
        "Preparing NNCF PyTorch QAT (preset=%s, subset_size=%d, stratified=%s, device=%s)...",
        preset,
        effective_subset,
        stratified if is_record_seq else False,
        target_device,
    )
    qdet = nncf.quantize(
        model=detector,
        calibration_dataset=calib_dataset,
        preset=nncf_preset,
        subset_size=effective_subset,
        ignored_scope=ignored,
    )
    return qdet
