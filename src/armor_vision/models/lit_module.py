"""PyTorch LightningModule integrating ArmorDetector, EMA, and real business validation KPIs."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any, Generic, Literal, TypeVar

import lightning as L
import torch
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from torch import Tensor, nn

from ..deploy.quantize import (
    get_nncf_qat_config,
    get_qat_quantizer_param_ids,
    is_nncf_qat_model,
    set_qat_quantizers_frozen,
)
from ..eval.metrics import ArmorMetricsAccumulator
from .detector import ArmorDetector
from .interfaces import BaseLoss
from .postprocess import decode_batch

M = TypeVar("M", bound=nn.Module)


class ModelEMA(Generic[M]):
    """Exponential Moving Average of model parameters and buffers."""

    def __init__(self, model: M, decay: float = 0.9998, tau: float = 2000.0):
        self.ema: M = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)
        self.decay = float(decay)
        self.tau = float(tau)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(device=v.device, dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(msd[k].detach().to(device=v.device))


class ArmorLitModule(L.LightningModule):
    """LightningModule orchestrating training, EMA, LR scheduling, and deployment-aligned validation."""

    def __init__(
        self,
        detector: ArmorDetector,
        criterion: BaseLoss,
        lr: float = 1e-3,
        backbone_lr_mult: float = 1.0,
        weight_decay: float = 1e-2,
        warmup_epochs: int = 3,
        min_lr_ratio: float = 0.01,
        lr_scheduler_interval: str = "step",
        close_aug_epochs: int = 0,
        use_ema: bool = True,
        ema_decay: float = 0.9998,
        ema_tau: float = 2000.0,
        qat_quantizer_lr_mult: float = 0.1,
        qat_freeze_quantizers_last_epochs: int = 0,
        val_conf_thresholds: Sequence[float] = (0.25, 0.50, 0.70),
        primary_conf_thres: float = 0.70,
        nms_iou: float = 0.45,
        max_det: int = 100,
        val_use_fast_nms: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["detector", "criterion"])
        self.detector = detector
        self.criterion = criterion
        self.lr = float(lr)
        self.backbone_lr_mult = float(backbone_lr_mult)
        self.weight_decay = float(weight_decay)
        self.warmup_epochs = int(warmup_epochs)
        self.min_lr_ratio = float(min_lr_ratio)
        interval_key = lr_scheduler_interval.lower()
        if interval_key == "step":
            self.lr_scheduler_interval: Literal["step", "epoch"] = "step"
        elif interval_key == "epoch":
            self.lr_scheduler_interval = "epoch"
        else:
            raise ValueError(
                f"lr_scheduler_interval must be 'step' or 'epoch', got '{lr_scheduler_interval}'"
            )
        self.close_aug_epochs = max(0, int(close_aug_epochs))
        self.use_ema = bool(use_ema)
        self.ema_decay = float(ema_decay)
        self.ema_tau = float(ema_tau)
        self.qat_quantizer_lr_mult = float(qat_quantizer_lr_mult)
        self.qat_freeze_quantizers_last_epochs = max(0, int(qat_freeze_quantizers_last_epochs))
        self.val_conf_thresholds = tuple(float(t) for t in val_conf_thresholds)
        self.primary_conf_thres = float(primary_conf_thres)
        self.nms_iou = float(nms_iou)
        self.max_det = int(max_det)
        self.val_use_fast_nms = bool(val_use_fast_nms)

        self.ema: ModelEMA[ArmorDetector] | None = None
        self.model_config: dict[str, Any] | None = None
        self.input_size: tuple[int, int] | None = None
        self._val_metrics = ArmorMetricsAccumulator(
            conf_thresholds=self.val_conf_thresholds,
            iou_thres=0.5,
        )

    def setup(self, stage: str | None = None) -> None:
        if self.use_ema and self.ema is None:
            self.ema = ModelEMA(self.detector, decay=self.ema_decay, tau=self.ema_tau)

    def on_fit_start(self) -> None:
        if self.ema is not None:
            self.ema.ema.to(self.device)

    def on_train_epoch_start(self) -> None:
        if self.trainer is None:
            return
        max_epochs = int(self.trainer.max_epochs or 0)
        if self.close_aug_epochs > 0:
            should_close = (
                max_epochs > 0 and self.current_epoch >= max_epochs - self.close_aug_epochs
            )
            dm = getattr(self.trainer, "datamodule", None)
            setter = getattr(dm, "set_close_augment", None)
            if callable(setter):
                setter(should_close)
                self.log("train/close_augment", float(should_close), on_step=False, on_epoch=True)

        if self.qat_freeze_quantizers_last_epochs > 0 and is_nncf_qat_model(self.detector):
            should_freeze = (
                max_epochs > 0
                and self.current_epoch >= max_epochs - self.qat_freeze_quantizers_last_epochs
            )
            set_qat_quantizers_frozen(self.detector, frozen=should_freeze)
            self.log(
                "train/qat_quantizers_frozen",
                float(should_freeze),
                on_step=False,
                on_epoch=True,
            )

    @property
    def eval_detector(self) -> ArmorDetector:
        if self.ema is not None and self.ema.updates > 0:
            return self.ema.ema
        return self.detector

    def forward(self, images: Tensor):
        return self.eval_detector(images)

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> Tensor:
        del batch_idx
        images: Tensor = batch["images"]
        targets: list[dict[str, Any]] = batch["targets"]

        outputs = self.detector(images)
        loss_info = self.criterion(outputs, targets)

        bsz = images.shape[0]
        self.log(
            "train/loss",
            loss_info.total,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=bsz,
        )
        self.log("train/cls_loss", loss_info.cls_loss, on_step=False, on_epoch=True, batch_size=bsz)
        self.log("train/box_loss", loss_info.box_loss, on_step=False, on_epoch=True, batch_size=bsz)
        self.log("train/kpt_loss", loss_info.kpt_loss, on_step=False, on_epoch=True, batch_size=bsz)
        self.log(
            "train/color_loss", loss_info.color_loss, on_step=False, on_epoch=True, batch_size=bsz
        )
        self.log("train/num_pos", loss_info.num_pos, on_step=False, on_epoch=True, batch_size=bsz)
        return loss_info.total

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        del outputs, batch, batch_idx
        if self.ema is not None:
            self.ema.update(self.detector)

    def on_validation_epoch_start(self) -> None:
        self._val_metrics.reset()
        if self.ema is not None:
            self.ema.ema.to(self.device).eval()

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        del batch_idx
        images: Tensor = batch["images"]
        targets: list[dict[str, Any]] = batch["targets"]

        outputs = self.eval_detector(images)
        loss_info = self.criterion(outputs, targets)
        self.log(
            "val/loss", loss_info.total, on_step=False, on_epoch=True, batch_size=images.shape[0]
        )

        min_conf = min(self.val_conf_thresholds)
        decoded_batch = decode_batch(
            outputs,
            conf_thres=min_conf,
            nms_iou=self.nms_iou,
            max_det=self.max_det,
            use_fast_nms=self.val_use_fast_nms,
        )

        for pred_rows, tgt in zip(decoded_batch, targets, strict=True):
            meta = tgt["meta"]
            self._val_metrics.update(
                pred_rows_input=pred_rows.detach().cpu().numpy(),
                gt_pts_orig=tgt["orig_keypoints"].detach().cpu().numpy(),
                gt_vis=tgt["orig_kpt_visible"].detach().cpu().numpy(),
                gt_cls=tgt["orig_class_ids"].detach().cpu().numpy(),
                gt_color=tgt["orig_color_ids"].detach().cpu().numpy(),
                scale=float(meta["scale"]),
                pad_xy=(float(meta["pad_left"]), float(meta["pad_top"])),
                image_path=str(meta["image_path"]),
            )

    def on_validation_epoch_end(self) -> None:
        results = self._val_metrics.compute()
        for conf_thres, m in results.items():
            tag = int(round(conf_thres * 100))
            self.log(
                f"val/f1_{tag}", m.f1, prog_bar=(abs(conf_thres - self.primary_conf_thres) < 1e-6)
            )
            self.log(f"val/precision_{tag}", m.precision)
            self.log(f"val/recall_{tag}", m.recall)
            self.log(f"val/fp_{tag}", float(m.fp))
            self.log(f"val/fn_{tag}", float(m.fn))
            self.log(f"val/cls_acc_{tag}", m.cls_acc)
            self.log(f"val/color_acc_{tag}", m.color_acc)

        primary = results[self.primary_conf_thres]
        corner_mean = (
            primary.corner_mean_orig_px if math.isfinite(primary.corner_mean_orig_px) else 999.0
        )
        corner_med = (
            primary.corner_median_orig_px if math.isfinite(primary.corner_median_orig_px) else 999.0
        )
        corner_p95 = (
            primary.corner_p95_orig_px if math.isfinite(primary.corner_p95_orig_px) else 999.0
        )
        corner_640 = (
            primary.corner_mean_640_px if math.isfinite(primary.corner_mean_640_px) else 999.0
        )

        self.log("val/corner_mean_orig_px", corner_mean, prog_bar=True)
        self.log("val/corner_median_orig_px", corner_med)
        self.log("val/corner_p95_orig_px", corner_p95)
        self.log("val/corner_mean_640_px", corner_640)
        self.log("val/color_acc", primary.color_acc)
        self.log("val/cls_acc", primary.cls_acc)

        # Composite model-selection score prioritizing F1@0.70 and sub-pixel corner accuracy
        composite = primary.f1 - 0.01 * min(corner_mean, 20.0) if primary.f1 > 0.0 else 0.0
        self.log("val/score", composite, prog_bar=True)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if self.ema is not None:
            checkpoint["ema_state_dict"] = self.ema.ema.state_dict()
            checkpoint["ema_updates"] = self.ema.updates
        if self.model_config is not None:
            checkpoint["model_config"] = self.model_config
        if self.input_size is not None:
            checkpoint["input_size"] = list(self.input_size)
        if is_nncf_qat_model(self.detector):
            checkpoint["is_qat"] = True
            checkpoint["nncf_config"] = get_nncf_qat_config(self.detector)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if "ema_state_dict" in checkpoint and self.use_ema:
            if self.ema is None:
                self.ema = ModelEMA(self.detector, decay=self.ema_decay, tau=self.ema_tau)
            self.ema.ema.load_state_dict(checkpoint["ema_state_dict"])
            self.ema.updates = int(checkpoint.get("ema_updates", 0))
        if "input_size" in checkpoint and self.input_size is None:
            raw_size = checkpoint["input_size"]
            self.input_size = (int(raw_size[0]), int(raw_size[1]))

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        quantizer_param_ids = get_qat_quantizer_param_ids(self.detector)
        qat_no_decay: list[nn.Parameter] = []
        bb_decay: list[nn.Parameter] = []
        bb_no_decay: list[nn.Parameter] = []
        other_decay: list[nn.Parameter] = []
        other_no_decay: list[nn.Parameter] = []

        for name, param in self.detector.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in quantizer_param_ids:
                # Never apply weight decay to NNCF quantizer scale / input_low / input_range params
                qat_no_decay.append(param)
                continue
            is_no_decay = (
                param.ndim <= 1 or name.endswith(".bias") or "bn" in name or "norm" in name
            )
            is_backbone = name.startswith("backbone.")
            if is_backbone:
                (bb_no_decay if is_no_decay else bb_decay).append(param)
            else:
                (other_no_decay if is_no_decay else other_decay).append(param)

        bb_lr = self.lr * self.backbone_lr_mult
        qat_lr = self.lr * self.qat_quantizer_lr_mult
        param_groups: list[dict[str, Any]] = []
        if bb_decay:
            param_groups.append(
                {"params": bb_decay, "lr": bb_lr, "weight_decay": self.weight_decay}
            )
        if bb_no_decay:
            param_groups.append({"params": bb_no_decay, "lr": bb_lr, "weight_decay": 0.0})
        if other_decay:
            param_groups.append(
                {"params": other_decay, "lr": self.lr, "weight_decay": self.weight_decay}
            )
        if other_no_decay:
            param_groups.append({"params": other_no_decay, "lr": self.lr, "weight_decay": 0.0})
        if qat_no_decay:
            param_groups.append({"params": qat_no_decay, "lr": qat_lr, "weight_decay": 0.0})

        optimizer = torch.optim.AdamW(param_groups, lr=self.lr)

        max_epochs = max(1, int(getattr(self.trainer, "max_epochs", 100) or 100))

        if self.lr_scheduler_interval == "step":
            raw_steps = getattr(self.trainer, "estimated_stepping_batches", None)
            if isinstance(raw_steps, int | float) and math.isfinite(raw_steps) and raw_steps > 0:
                total_units = max(1, int(raw_steps))
            else:
                total_units = max_epochs
            warmup_units = min(
                int(round(self.warmup_epochs * total_units / float(max_epochs))),
                max(0, total_units - 1),
            )
        else:
            total_units = max_epochs
            warmup_units = min(self.warmup_epochs, max(0, total_units - 1))

        def lr_lambda(step: int) -> float:
            if warmup_units > 0 and step < warmup_units:
                return float(step + 1) / float(warmup_units)
            progress = float(step - warmup_units) / float(max(1, total_units - warmup_units))
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": self.lr_scheduler_interval},
        }
