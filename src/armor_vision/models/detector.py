"""Composable pure-PyTorch ArmorDetector assembling Backbone + Neck + Head."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import Tensor, nn

from .interfaces import BaseBackbone, BaseHead, BaseNeck, HeadOutputs


class ArmorDetector(nn.Module):
    """High-cohesion, low-coupling detector assembly.

    Accepts either instantiated modules or Hydra `_partial_: true` callables for
    `neck` and `head`, automatically wiring `backbone.out_channels` -> `neck`
    and `(neck.out_channels, backbone.out_strides)` -> `head`.
    """

    def __init__(
        self,
        backbone: BaseBackbone,
        neck: BaseNeck | Callable[..., BaseNeck],
        head: BaseHead | Callable[..., BaseHead],
    ):
        super().__init__()
        self.backbone: BaseBackbone = backbone

        if isinstance(neck, BaseNeck):
            self.neck: BaseNeck = neck
        else:
            self.neck = neck(in_channels=self.backbone.out_channels)

        if isinstance(head, BaseHead):
            self.head: BaseHead = head
        else:
            # Support necks that prune the coarsest scale (e.g. P2/P3/P4 or P3/P4 with P5 context)
            head_strides = self.backbone.out_strides[: len(self.neck.out_channels)]
            self.head = head(
                in_channels=self.neck.out_channels,
                strides=head_strides,
            )

    @property
    def strides(self) -> tuple[int, ...]:
        return self.backbone.out_strides

    def forward(self, images: Tensor) -> HeadOutputs:
        feats = self.backbone(images)
        fused = self.neck(feats)
        return self.head(fused)

    def extra_summary(self) -> dict[str, Any]:
        return {
            "backbone": type(self.backbone).__name__,
            "backbone_out_channels": self.backbone.out_channels,
            "strides": self.backbone.out_strides,
            "neck": type(self.neck).__name__,
            "neck_out_channels": self.neck.out_channels,
            "head": type(self.head).__name__,
            "head_strides": self.head.strides,
        }
