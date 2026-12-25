"""Hydra + PyTorch Lightning training entrypoint (`armor-train`)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, RichProgressBar
from omegaconf import DictConfig, OmegaConf

from .deploy.export_ov import load_weights_from_checkpoint
from .deploy.quantize import prepare_pytorch_qat, restore_nncf_qat_model
from .models.lit_module import ArmorLitModule

log = logging.getLogger(__name__)


def _build_logger(logger_cfg: DictConfig | None) -> Any:
    if logger_cfg is None or logger_cfg.get("_target_") is None:
        return False
    return hydra.utils.instantiate(logger_cfg)


def train(cfg: DictConfig) -> dict[str, Any]:
    """Execute a full reproducible Hydra + Lightning training run."""
    torch.set_float32_matmul_precision("high")
    L.seed_everything(int(cfg.seed), workers=True)

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    log.info("Run output directory: %s", output_dir)

    datamodule = hydra.utils.instantiate(cfg.data)
    detector = hydra.utils.instantiate(cfg.model.detector)
    criterion = hydra.utils.instantiate(cfg.model.loss)
    input_size = (int(cfg.data.input_size[0]), int(cfg.data.input_size[1]))

    log.info("Detector architecture: %s", detector.extra_summary())

    resume_from = cfg.get("resume_from")
    init_from = cfg.get("init_from")
    qat_cfg = cfg.get("qat")
    qat_enabled = bool(qat_cfg is not None and qat_cfg.get("enable", False))

    if resume_from:
        resume_ckpt = torch.load(
            Path(str(resume_from)).expanduser().resolve(strict=True),
            map_location="cpu",
            weights_only=False,
        )
        if "nncf_config" in resume_ckpt:
            log.info("Restoring NNCF QAT graph structure from resume checkpoint: %s", resume_from)
            detector = restore_nncf_qat_model(
                detector=detector,
                nncf_config=resume_ckpt["nncf_config"],
                input_size=input_size,
            )
    else:
        if init_from:
            prefer_ema = bool(qat_cfg.get("prefer_ema", True)) if qat_cfg is not None else True
            load_weights_from_checkpoint(detector, init_from, prefer_ema=prefer_ema)
            log.info("Initialized detector weights from %s (prefer_ema=%s)", init_from, prefer_ema)

        if qat_enabled:
            assert qat_cfg is not None
            datamodule.setup("fit")
            assert datamodule.train_dataset is not None
            calib_records = datamodule.train_dataset.records
            accel = str(cfg.trainer.get("accelerator", "auto")).lower()
            calib_device = "cuda" if torch.cuda.is_available() and accel != "cpu" else "cpu"
            detector = prepare_pytorch_qat(
                detector=detector,
                calibration_source=calib_records,
                input_size=input_size,
                subset_size=int(qat_cfg.get("subset_size", 300)),
                seed=int(qat_cfg.get("seed", 0)),
                preset=str(qat_cfg.get("preset", "mixed")),
                stratified=bool(qat_cfg.get("stratified", True)),
                device=calib_device,
            )

    lit_module: ArmorLitModule = hydra.utils.instantiate(
        cfg.model.module,
        detector=detector,
        criterion=criterion,
    )
    # Persist full model architecture & input_size inside checkpoints for standalone export
    model_cfg_container = OmegaConf.to_container(cfg.model, resolve=True)
    assert isinstance(model_cfg_container, dict)
    lit_module.model_config = {str(k): v for k, v in model_cfg_container.items()}
    lit_module.input_size = input_size

    callbacks = [
        ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="epoch{epoch:03d}-f1_{val/f1_70:.4f}-err_{val/corner_mean_orig_px:.3f}",
            auto_insert_metric_name=False,
            monitor=str(cfg.checkpoint.monitor),
            mode=str(cfg.checkpoint.mode),
            save_top_k=int(cfg.checkpoint.save_top_k),
            save_last=True,
        ),
        LearningRateMonitor(logging_interval=lit_module.lr_scheduler_interval),
    ]
    if cfg.get("use_rich_progress", True):
        callbacks.append(RichProgressBar())

    logger = _build_logger(cfg.get("logger"))

    trainer: L.Trainer = hydra.utils.instantiate(
        cfg.trainer,
        default_root_dir=str(output_dir),
        callbacks=callbacks,
        logger=logger,
    )

    trainer.fit(model=lit_module, datamodule=datamodule, ckpt_path=cfg.get("resume_from"))

    best_ckpt = callbacks[0].best_model_path
    log.info("Training finished. Best checkpoint: %s", best_ckpt)
    return {
        "output_dir": str(output_dir),
        "best_ckpt": str(best_ckpt),
        "metrics": {k: float(v) for k, v in trainer.callback_metrics.items() if torch.is_tensor(v)},
    }


_CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs")


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="train")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
