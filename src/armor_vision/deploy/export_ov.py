"""Export pure-PyTorch ArmorDetector to static batch=1 ONNX and OpenVINO 2025.2 IR.

Guarantees:
- Exact `[1, max_det, 11]` output contract (`xLT..yRT, class_id, color_id, confidence`).
- ONNX metadata matches `video_player` and RMCS consumers (`output_fields`, `class_names`, etc.).
- Automatically asserts zero OpenVINO-unfriendly ops (`GatherElements`, `ScatterND`).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import OmegaConf
from torch import Tensor, nn

from ..data.schema import CLASS_NAMES, COLOR_NAMES, OUTPUT_FIELDS
from ..models.detector import ArmorDetector
from ..models.postprocess import decode_single_fast_nms
from .quantize import (
    install_nncf_torch_fallback,
    is_nncf_qat_model,
    restore_nncf_qat_model,
    set_qat_export_mode,
)

FORBIDDEN_ONNX_OPS: frozenset[str] = frozenset({"GatherElements", "ScatterND"})


@dataclass(frozen=True, slots=True)
class ExportArtifacts:
    """Paths produced by an export run."""

    onnx_path: Path
    ov_xml_path: Path
    ov_bin_path: Path
    forbidden_ops_found: tuple[str, ...]
    onnx_op_types: tuple[str, ...]


class ExportableArmorDetector(nn.Module):
    """Wraps ArmorDetector + static Fast-NMS decoder for clean ONNX/OpenVINO export."""

    def __init__(
        self,
        detector: ArmorDetector,
        max_det: int = 100,
        nms_iou: float = 0.45,
    ):
        super().__init__()
        self.detector = detector
        self.max_det = int(max_det)
        self.nms_iou = float(nms_iou)

    def forward(self, images: Tensor) -> Tensor:
        outputs = self.detector(images)
        return decode_single_fast_nms(
            outputs,
            max_det=self.max_det,
            nms_iou=self.nms_iou,
        )


def read_checkpoint_input_size(
    checkpoint_path: str | Path,
    default: tuple[int, int] = (640, 640),
) -> tuple[int, int]:
    """Read persisted training input_size (H, W) from a Lightning checkpoint if present."""
    ckpt_file = Path(checkpoint_path).expanduser().resolve(strict=True)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    raw_size = ckpt.get("input_size")
    if isinstance(raw_size, list | tuple) and len(raw_size) == 2:
        return (int(raw_size[0]), int(raw_size[1]))
    return (int(default[0]), int(default[1]))


def load_weights_from_checkpoint(
    detector: nn.Module,
    checkpoint_path: str | Path,
    prefer_ema: bool = True,
) -> None:
    """Load detector weights (EMA preferred) from a Lightning `.ckpt` into an existing module."""
    ckpt_file = Path(checkpoint_path).expanduser().resolve(strict=True)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    if prefer_ema and "ema_state_dict" in ckpt:
        detector.load_state_dict(ckpt["ema_state_dict"], strict=True)
    else:
        state = {
            k[len("detector.") :]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("detector.")
        }
        detector.load_state_dict(state, strict=True)


def load_detector_from_checkpoint(
    checkpoint_path: str | Path,
    model_cfg: Any | None = None,
    prefer_ema: bool = True,
) -> ArmorDetector:
    """Reconstruct an ArmorDetector (FP32 or NNCF QAT) from a Lightning .ckpt file."""
    ckpt_file = Path(checkpoint_path).expanduser().resolve(strict=True)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)

    if model_cfg is None:
        if "model_config" not in ckpt:
            raise ValueError(
                f"Checkpoint {ckpt_file} does not embed 'model_config'; pass model_cfg explicitly."
            )
        cfg = OmegaConf.create(ckpt["model_config"])
    else:
        cfg = OmegaConf.create(model_cfg) if not OmegaConf.is_config(model_cfg) else model_cfg

    # Avoid downloading pretrained backbone weights when loading a trained checkpoint
    if "backbone" in cfg and "pretrained" in cfg.backbone:
        cfg.backbone.pretrained = False

    detector: ArmorDetector = hydra.utils.instantiate(cfg.detector)

    if "nncf_config" in ckpt:
        raw_size = ckpt.get("input_size")
        input_size = (
            (int(raw_size[0]), int(raw_size[1]))
            if isinstance(raw_size, list | tuple) and len(raw_size) == 2
            else (640, 640)
        )
        detector = restore_nncf_qat_model(
            detector=detector,
            nncf_config=ckpt["nncf_config"],
            input_size=input_size,
        )

    if prefer_ema and "ema_state_dict" in ckpt:
        detector.load_state_dict(ckpt["ema_state_dict"], strict=True)
    else:
        state = {
            k[len("detector.") :]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("detector.")
        }
        detector.load_state_dict(state, strict=True)

    return detector.eval()


def export_detector(
    detector: ArmorDetector,
    output_dir: str | Path,
    stem: str = "armor_detector",
    input_size: tuple[int, int] = (640, 640),
    max_det: int = 100,
    nms_iou: float = 0.45,
    opset_version: int = 17,
    compress_to_fp16: bool = False,
) -> ExportArtifacts:
    """Export an ArmorDetector to static batch=1 ONNX and OpenVINO 2025.2 IR."""
    import onnx
    import openvino as ov

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{stem}.onnx"
    ov_xml_path = out_dir / f"{stem}.xml"
    ov_bin_path = out_dir / f"{stem}.bin"

    in_h, in_w = int(input_size[0]), int(input_size[1])
    max_stride = max(detector.strides)
    if in_h % max_stride != 0 or in_w % max_stride != 0:
        raise ValueError(f"input_size {(in_h, in_w)} must be divisible by max stride {max_stride}")

    is_qat = is_nncf_qat_model(detector)
    if is_qat:
        install_nncf_torch_fallback()
        export_det = copy.deepcopy(detector).cpu().eval()
        set_qat_export_mode(export_det, use_qdq=True)
    else:
        export_det = detector.cpu().eval()

    wrapper = ExportableArmorDetector(
        detector=export_det,
        max_det=max_det,
        nms_iou=nms_iou,
    ).eval()

    example_input = torch.zeros((1, 3, in_h, in_w), dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (example_input,),
            str(onnx_path),
            input_names=["images"],
            output_names=["detections"],
            opset_version=int(opset_version),
            do_constant_folding=True,
            dynamo=False,
        )

    graph = onnx.load(str(onnx_path))
    # Embed deployment contract metadata expected by video_player & RMCS
    onnx.helper.set_model_props(
        graph,
        {
            "output_fields": ",".join(OUTPUT_FIELDS),
            "coordinate_space": "model_input_pixels",
            "class_names": json.dumps(dict(enumerate(CLASS_NAMES)), ensure_ascii=False),
            "color_names": json.dumps(dict(enumerate(COLOR_NAMES)), ensure_ascii=False),
            "input_size_hw": f"{in_h},{in_w}",
            "quantization_mode": "qat_int8" if is_qat else "fp32",
        },
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, str(onnx_path))

    op_types = sorted({node.op_type for node in graph.graph.node})
    forbidden_found = tuple(sorted(FORBIDDEN_ONNX_OPS.intersection(op_types)))
    if forbidden_found:
        raise RuntimeError(
            f"Exported ONNX graph contains OpenVINO-unfriendly ops: {forbidden_found}"
        )

    # Convert ONNX -> static OpenVINO 2025.2 IR
    ov_model = ov.convert_model(str(onnx_path), input=[("images", [1, 3, in_h, in_w])])
    ov.save_model(ov_model, str(ov_xml_path), compress_to_fp16=bool(compress_to_fp16))

    return ExportArtifacts(
        onnx_path=onnx_path,
        ov_xml_path=ov_xml_path,
        ov_bin_path=ov_bin_path,
        forbidden_ops_found=forbidden_found,
        onnx_op_types=tuple(op_types),
    )
