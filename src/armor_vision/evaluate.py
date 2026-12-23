"""Unified multi-model offline evaluation & OpenVINO benchmark entrypoint (`armor-eval`).

Evaluates one or more models (.xml, .onnx, or exported .ckpt) on the exact same
recording-group validation split (1,323 images at seed=0), prints a side-by-side
comparison leaderboard, saves JSON reports, and optionally renders Top-K error galleries.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from rich.console import Console
from rich.table import Table

from .data.schema import load_manifest
from .data.split import split_by_recording
from .deploy.export_ov import export_detector, load_detector_from_checkpoint
from .eval.benchmark_ov import benchmark_openvino_model
from .eval.metrics import ArmorMetricsAccumulator
from .eval.runners import DetectionRunnerFactory
from .eval.visualizer import render_error_gallery

log = logging.getLogger(__name__)


def _resolve_model_for_eval(
    model_spec: str, temp_export_dir: Path, input_size: tuple[int, int]
) -> Path:
    path = Path(model_spec).expanduser().resolve(strict=True)
    if path.suffix.lower() in (".xml", ".onnx"):
        return path
    if path.suffix.lower() == ".ckpt":
        detector = load_detector_from_checkpoint(path)
        artifacts = export_detector(
            detector=detector,
            output_dir=temp_export_dir / path.stem,
            stem=path.stem,
            input_size=input_size,
        )
        return artifacts.ov_xml_path
    raise ValueError(f"Unsupported model file '{path}'; expected .xml, .onnx, or .ckpt")


def evaluate_single_model(
    model_path: Path,
    val_records: tuple,
    conf_thresholds: tuple[float, ...],
    primary_conf: float,
    iou_thres: float,
    backend: str,
    bench_iters: int,
    visualize_top_k: int,
    vis_dir: Path | None,
) -> dict[str, Any]:
    runner = DetectionRunnerFactory.from_path(model_path, backend=backend)
    acc = ArmorMetricsAccumulator(
        conf_thresholds=conf_thresholds,
        iou_thres=iou_thres,
        record_errors_at=primary_conf if visualize_top_k > 0 else None,
    )

    sample_blob = None
    for rec in val_records:
        frame = cv2.imread(str(rec.image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Failed to read validation image: {rec.image_path}")
        rows, meta = runner.predict_bgr(frame)
        if sample_blob is None:
            from .data.transforms import preprocess_bgr_to_tensor

            sample_blob, _ = preprocess_bgr_to_tensor(frame, input_size=runner.input_size)

        acc.update(
            pred_rows_input=rows,
            gt_pts_orig=rec.keypoints_xy,
            gt_vis=rec.kpt_visible,
            gt_cls=rec.class_ids,
            gt_color=rec.color_ids,
            scale=meta.scale,
            pad_xy=(meta.pad_left, meta.pad_top),
            image_path=str(rec.image_path),
        )

    metrics_by_conf = {f"{k:.2f}": v.to_dict() for k, v in acc.compute().items()}

    ov_bench = None
    if bench_iters > 0 and model_path.suffix.lower() in (".xml", ".onnx"):
        ov_bench = benchmark_openvino_model(
            model_path,
            bench_iters=bench_iters,
            sample_blob=sample_blob,
        ).to_dict()

    saved_vis: dict[str, list[str]] = {}
    if visualize_top_k > 0 and vis_dir is not None:
        saved_vis = render_error_gallery(
            acc.get_error_samples(primary_conf),
            output_dir=vis_dir / runner.name,
            top_k=visualize_top_k,
        )

    return {
        "name": runner.name,
        "model_path": str(model_path),
        "input_size_hw": list(runner.input_size),
        "val_images": len(val_records),
        "metrics": metrics_by_conf,
        "openvino_benchmark": ov_bench,
        "visualizations": saved_vis,
    }


def _print_leaderboard(reports: list[dict[str, Any]], primary_conf: float) -> None:
    console = Console()
    key = f"{primary_conf:.2f}"
    table = Table(title=f"Armor Vision Evaluation Leaderboard (conf >= {key})")
    table.add_column("Model", style="bold cyan")
    table.add_column("OV CPU (ms)", justify="right")
    table.add_column("INT8 Conv", justify="right")
    table.add_column("P / R / F1", justify="right")
    table.add_column("FN / FP", justify="right")
    table.add_column("Corner Mean/Med/P95 (orig px)", justify="right")
    table.add_column("Cls / Color Acc", justify="right")

    for rep in reports:
        m = rep["metrics"][key]
        bench = rep.get("openvino_benchmark")
        lat = f"{bench['mean_ms']:.2f}" if bench else "—"
        int8_pct = f"{bench['int8_conv_ratio'] * 100:.0f}%" if bench else "—"
        prf = f"{m['precision'] * 100:.2f}% / {m['recall'] * 100:.2f}% / {m['f1'] * 100:.2f}%"
        fnfp = f"{m['fn']} / {m['fp']}"
        corners = (
            f"{m['corner_mean_orig_px']:.3f} / "
            f"{m['corner_median_orig_px']:.3f} / "
            f"{m['corner_p95_orig_px']:.3f}"
        )
        acc = f"{m['cls_acc'] * 100:.2f}% / {m['color_acc'] * 100:.2f}%"
        table.add_row(rep["name"], lat, int8_pct, prf, fnfp, corners, acc)

    console.print(table)


_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs")


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="eval")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    models = list(cfg.models)
    if not models:
        raise ValueError(
            "Provide at least one model to evaluate, e.g. armor-eval 'models=[path/to/model.xml]'"
        )

    catalog = load_manifest(cfg.data.manifest_path, image_root_override=cfg.data.get("image_root"))
    split = split_by_recording(
        catalog,
        val_fraction=float(cfg.data.val_fraction),
        seed=int(cfg.data.split_seed),
    )
    val_records = split.val[: cfg.limit] if cfg.get("limit") else split.val
    log.info(
        "Loaded validation split: %d images (seed=%d)", len(val_records), int(cfg.data.split_seed)
    )

    conf_thresholds = tuple(float(c) for c in cfg.conf_thresholds)
    primary_conf = float(cfg.primary_conf)
    if primary_conf not in conf_thresholds:
        conf_thresholds = tuple(sorted((*conf_thresholds, primary_conf)))

    input_size = (int(cfg.data.input_size[0]), int(cfg.data.input_size[1]))
    reports: list[dict[str, Any]] = []
    for model_spec in models:
        resolved = _resolve_model_for_eval(
            str(model_spec),
            temp_export_dir=output_dir / "exported_ckpts",
            input_size=input_size,
        )
        rep = evaluate_single_model(
            model_path=resolved,
            val_records=val_records,
            conf_thresholds=conf_thresholds,
            primary_conf=primary_conf,
            iou_thres=float(cfg.iou_thres),
            backend=str(cfg.backend),
            bench_iters=int(cfg.bench_iters),
            visualize_top_k=int(cfg.visualize_top_k),
            vis_dir=output_dir / "visualizations" if int(cfg.visualize_top_k) > 0 else None,
        )
        reports.append(rep)

    _print_leaderboard(reports, primary_conf=primary_conf)
    report_path = output_dir / "eval_report.json"
    report_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Saved evaluation report to %s", report_path)


if __name__ == "__main__":
    main()
