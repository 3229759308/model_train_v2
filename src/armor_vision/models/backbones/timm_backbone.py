"""Plug-and-play timm feature pyramid backbone (zero code changes to swap backbones)."""

from __future__ import annotations

from collections.abc import Sequence

import timm
from torch import Tensor

from ..interfaces import BaseBackbone


class TimmBackbone(BaseBackbone):
    """Wraps any timm model with features_only=True and exposes P3/P4/P5 metadata."""

    def __init__(
        self,
        model_name: str = "hgnetv2_b0",
        pretrained: bool = True,
        out_indices: Sequence[int] = (-3, -2, -1),
        in_chans: int = 3,
        drop_path_rate: float = 0.0,
        freeze_stages: int = 0,
    ):
        super().__init__()
        self.model_name = model_name
        self.out_indices = tuple(int(i) for i in out_indices)

        create_kwargs: dict = {
            "pretrained": bool(pretrained),
            "features_only": True,
            "out_indices": self.out_indices,
            "in_chans": int(in_chans),
        }
        if drop_path_rate > 0.0:
            create_kwargs["drop_path_rate"] = float(drop_path_rate)

        self.body = timm.create_model(model_name, **create_kwargs)
        self._out_channels = tuple(int(c) for c in self.body.feature_info.channels())
        self._out_strides = tuple(int(s) for s in self.body.feature_info.reduction())

        if len(self._out_channels) != len(self.out_indices):
            raise RuntimeError(
                f"timm model '{model_name}' emitted {len(self._out_channels)} stages "
                f"for out_indices={self.out_indices}"
            )

        if freeze_stages > 0:
            self._freeze_early_params(freeze_stages)

        # Detect channel-last layout statically so ONNX tracing emits zero data-dependent branches
        self._channel_last = str(getattr(self.body, "output_fmt", "NCHW")).upper() == "NHWC"

    def _freeze_early_params(self, freeze_stages: int) -> None:
        children = list(self.body.children())
        for child in children[:freeze_stages]:
            for param in child.parameters():
                param.requires_grad = False

    @property
    def out_channels(self) -> tuple[int, ...]:
        return self._out_channels

    @property
    def out_strides(self) -> tuple[int, ...]:
        return self._out_strides

    def forward(self, x: Tensor) -> list[Tensor]:
        features = list(self.body(x))
        if self._channel_last:
            return [feat.permute(0, 3, 1, 2).contiguous() for feat in features]
        return features
