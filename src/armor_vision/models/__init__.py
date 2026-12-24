"""Modular detector components, losses, postprocessing, and LightningModule."""

from .backbones import TimmBackbone
from .detector import ArmorDetector
from .heads import Decoupled4PtColorHead
from .interfaces import BaseBackbone, BaseHead, BaseLoss, BaseNeck, HeadOutputs, LossBreakdown
from .lit_module import ArmorLitModule, ModelEMA
from .losses import ArmorDetectionLoss, TaskAlignedAssigner
from .necks import P2P3P4PAFPN, PAFPN
from .postprocess import decode_batch, decode_single_fast_nms

__all__ = [
    "ArmorDetectionLoss",
    "ArmorDetector",
    "ArmorLitModule",
    "BaseBackbone",
    "BaseHead",
    "BaseLoss",
    "BaseNeck",
    "Decoupled4PtColorHead",
    "HeadOutputs",
    "LossBreakdown",
    "ModelEMA",
    "P2P3P4PAFPN",
    "PAFPN",
    "TaskAlignedAssigner",
    "TimmBackbone",
    "decode_batch",
    "decode_single_fast_nms",
]
