"""Plug-and-play timm feature pyramid backbone (zero code changes to swap backbones)."""

from __future__ import annotations

from collections.abc import Sequence

import timm
import torch
from timm.data.config import resolve_model_data_config
from torch import Tensor

from ..interfaces import BaseBackbone


class TimmBackbone(BaseBackbone):
    """Wraps any timm model with features_only=True and exposes P3/P4/P5 metadata."""

    input_mean: Tensor
    input_std: Tensor

    def __init__(
        self,
        model_name: str = "hgnetv2_b0",
        pretrained: bool = True,
        out_indices: Sequence[int] = (-3, -2, -1),
        in_chans: int = 3,
        drop_path_rate: float = 0.0,
        freeze_stages: int = 0,
        normalize_input: bool = True,
    ):
        super().__init__()
        self.model_name = model_name
        self.out_indices = tuple(int(i) for i in out_indices)
        self.normalize_input = bool(normalize_input)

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

        data_cfg = resolve_model_data_config(self.body)
        raw_mean = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
        raw_std = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))
        if len(raw_mean) != in_chans:
            raw_mean = (raw_mean[0],) * int(in_chans)
        if len(raw_std) != in_chans:
            raw_std = (raw_std[0],) * int(in_chans)

        # Registered as buffers so [0, 1] RGB deployment contract stays intact while OpenVINO
        # folds (x - mean) / std directly into the first Conv+BN layer with zero runtime overhead.
        self.register_buffer(
            "input_mean",
            torch.tensor(raw_mean, dtype=torch.float32).view(1, int(in_chans), 1, 1),
        )
        self.register_buffer(
            "input_std",
            torch.tensor(raw_std, dtype=torch.float32).view(1, int(in_chans), 1, 1),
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
        if self.normalize_input:
            x = (x - self.input_mean.to(dtype=x.dtype)) / self.input_std.to(dtype=x.dtype)
        features = list(self.body(x))
        if self._channel_last:
            return [feat.permute(0, 3, 1, 2).contiguous() for feat in features]
        return features
