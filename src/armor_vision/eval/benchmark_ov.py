"""OpenVINO 2025.2 CPU latency benchmarking and runtime INT8 convolution coverage analysis."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class OpenVINOBenchmarkResult:
    """OpenVINO CPU latency and runtime convolution precision summary."""

    model_path: str
    input_shape: tuple[int, ...]
    mean_ms: float
    median_ms: float
    p95_ms: float
    fps: float
    conv_runtime_precisions: dict[str, int]
    int8_conv_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "input_shape": list(self.input_shape),
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
            "fps": self.fps,
            "conv_runtime_precisions": self.conv_runtime_precisions,
            "int8_conv_ratio": self.int8_conv_ratio,
        }


def inspect_runtime_conv_precisions(compiled_model: Any) -> tuple[dict[str, int], float]:
    """Count convolution ops by OpenVINO CPU runtime precision (e.g. i8 / u8 / f32 / bf16)."""
    rt = compiled_model.get_runtime_model()
    conv_prec: Counter[str] = Counter()
    for op in rt.get_ordered_ops():
        rt_info = op.get_rt_info()
        layer_type = (
            str(rt_info["layerType"].value) if "layerType" in rt_info else op.get_type_name()
        )
        if "Conv" in layer_type:
            prec = (
                str(rt_info["runtimePrecision"].value)
                if "runtimePrecision" in rt_info
                else "unknown"
            )
            conv_prec[prec] += 1

    total = sum(conv_prec.values())
    int8_count = sum(v for k, v in conv_prec.items() if "8" in k.lower())
    ratio = float(int8_count) / float(total) if total > 0 else 0.0
    return dict(conv_prec), ratio


def benchmark_openvino_model(
    model_path: str | Path,
    warmup_iters: int = 20,
    bench_iters: int = 150,
    performance_hint: str = "LATENCY",
    sample_blob: np.ndarray | None = None,
) -> OpenVINOBenchmarkResult:
    """Compile a model with OpenVINO CPU LATENCY hint and measure steady-state latency."""
    import openvino as ov

    path = Path(model_path).expanduser().resolve(strict=True)
    core = ov.Core()
    ov_model = core.read_model(str(path))
    compiled = core.compile_model(ov_model, "CPU", {"PERFORMANCE_HINT": performance_hint})
    infer_req = compiled.create_infer_request()
    output_port = compiled.output(0)

    pshape = compiled.input(0).get_partial_shape()
    shape = tuple(
        d.get_length() if d.is_static else fallback
        for d, fallback in zip(pshape, (1, 3, 640, 640), strict=True)
    )
    dtype = np.float16 if compiled.input(0).get_element_type() == ov.Type.f16 else np.float32

    if sample_blob is None:
        rng = np.random.default_rng(0)
        blob = rng.random(shape, dtype=np.float32).astype(dtype)
    else:
        blob = sample_blob.astype(dtype, copy=False)

    conv_prec, int8_ratio = inspect_runtime_conv_precisions(compiled)

    for _ in range(max(0, warmup_iters)):
        infer_req.infer([blob])

    latencies_ms: list[float] = []
    for _ in range(max(1, bench_iters)):
        t0 = time.perf_counter()
        infer_req.infer([blob])[output_port]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return OpenVINOBenchmarkResult(
        model_path=str(path),
        input_shape=shape,
        mean_ms=mean_ms,
        median_ms=float(np.median(arr)),
        p95_ms=float(np.percentile(arr, 95)),
        fps=1000.0 / max(1e-6, mean_ms),
        conv_runtime_precisions=conv_prec,
        int8_conv_ratio=int8_ratio,
    )
