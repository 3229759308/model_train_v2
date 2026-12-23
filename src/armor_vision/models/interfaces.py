"""Abstract interfaces and structured data contracts for modular detector components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn


@dataclass(slots=True)
class HeadOutputs:
    """Unified multi-scale anchor-free head output tensor bundle."""

    cls_logits: Tensor  # (B, A, num_classes)
    color_logits: Tensor  # (B, A, num_colors)
    box_ltrb: Tensor  # (B, A, 4) in stride units (non-negative)
    kpts_offset: Tensor  # (B, A, 8) 4x(dx, dy) relative to anchor center in stride units
    anchor_points: Tensor  # (A, 2) anchor centers (x, y) in input pixel coords
    stride_tensor: Tensor  # (A, 1) stride per anchor in pixel units
    decoded_boxes: Tensor  # (B, A, 4) xyxy in input pixel coords
    decoded_kpts: Tensor  # (B, A, 4, 2) xy in input pixel coords


@dataclass(slots=True)
class LossBreakdown:
    """Structured loss output for logging and optimization."""

    total: Tensor
    cls_loss: Tensor
    box_loss: Tensor
    kpt_loss: Tensor
    color_loss: Tensor
    num_pos: Tensor


class BaseBackbone(nn.Module, ABC):
    """Contract for multi-scale feature extractor backbones."""

    @property
    @abstractmethod
    def out_channels(self) -> tuple[int, ...]:
        """Channel counts for each emitted feature scale (e.g. P3, P4, P5)."""

    @property
    @abstractmethod
    def out_strides(self) -> tuple[int, ...]:
        """Spatial downsampling strides for each emitted feature scale (e.g. 8, 16, 32)."""

    @abstractmethod
    def forward(self, x: Tensor) -> list[Tensor]:
        """Extract multi-scale feature maps from input tensor (B, 3, H, W)."""


class BaseNeck(nn.Module, ABC):
    """Contract for multi-scale feature fusion necks (FPN / PAFPN / BiFPN)."""

    @property
    @abstractmethod
    def out_channels(self) -> tuple[int, ...]:
        """Channel counts for each fused output feature scale."""

    @abstractmethod
    def forward(self, features: Sequence[Tensor]) -> list[Tensor]:
        """Fuse multi-scale backbone feature maps."""


class BaseHead(nn.Module, ABC):
    """Contract for 4-corner + class + color detection heads."""

    num_classes: int
    num_colors: int
    strides: tuple[int, ...]

    @abstractmethod
    def forward(self, features: Sequence[Tensor]) -> HeadOutputs:
        """Predict raw logits/offsets and decoded geometry across all scales."""


class BaseLoss(nn.Module, ABC):
    """Contract for detection + 4-corner + color loss modules."""

    @abstractmethod
    def forward(self, outputs: HeadOutputs, targets: list[dict[str, Any]]) -> LossBreakdown:
        """Compute total and component losses from HeadOutputs and per-image target dicts."""
