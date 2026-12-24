"""Lightweight OpenVINO-friendly PAFPN (P3/P4/P5) neck with automatic channel adaptation."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..interfaces import BaseNeck


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "silu":
        return nn.SiLU(inplace=True)
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "hardswish":
        return nn.Hardswish(inplace=True)
    raise ValueError(f"Unsupported activation '{name}'; choose from silu, relu, hardswish")


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + Activation block (fuses cleanly in OpenVINO INT8)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        act: str = "silu",
    ):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = _make_activation(act)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConvBNAct(nn.Module):
    """Depthwise-separable Conv3x3 + Pointwise Conv1x1 block (OpenVINO INT8 friendly)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        act: str = "silu",
    ):
        super().__init__()
        self.dw = ConvBNAct(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=in_channels,
            act=act,
        )
        self.pw = ConvBNAct(in_channels, out_channels, kernel_size=1, stride=1, act=act)

    def forward(self, x: Tensor) -> Tensor:
        return self.pw(self.dw(x))


class LightCSPBlock(nn.Module):
    """Compact Cross-Stage Partial residual block for fast CPU inference."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 1,
        expansion: float = 0.5,
        act: str = "silu",
        depthwise: bool = False,
    ):
        super().__init__()
        hidden = max(16, int(out_channels * expansion))
        conv3_cls = DWConvBNAct if depthwise else ConvBNAct
        self.cv1 = ConvBNAct(in_channels, hidden, kernel_size=1, act=act)
        self.cv2 = ConvBNAct(in_channels, hidden, kernel_size=1, act=act)
        self.blocks = nn.Sequential(
            *[
                nn.Sequential(
                    conv3_cls(hidden, hidden, kernel_size=3, act=act),
                    conv3_cls(hidden, hidden, kernel_size=3, act=act),
                )
                for _ in range(max(1, num_blocks))
            ]
        )
        self.cv3 = ConvBNAct(hidden * 2, out_channels, kernel_size=1, act=act)

    def forward(self, x: Tensor) -> Tensor:
        y1 = self.cv1(x)
        for block in self.blocks:
            y1 = y1 + block(y1)
        y2 = self.cv2(x)
        return self.cv3(torch.cat([y1, y2], dim=1))


class PAFPN(BaseNeck):
    """3-scale Path Aggregation Feature Pyramid Network (P3, P4, P5; optionally pruning P5 head)."""

    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int | Sequence[int] = (96, 128, 192),
        num_blocks: int = 1,
        act: str = "silu",
        drop_p5_out: bool = False,
        depthwise: bool = False,
    ):
        super().__init__()
        in_ch = tuple(int(c) for c in in_channels)
        if len(in_ch) != 3:
            raise ValueError(f"PAFPN expects exactly 3 input scales (P3, P4, P5), got {len(in_ch)}")

        self.drop_p5_out = bool(drop_p5_out)
        if isinstance(out_channels, int):
            c3 = c4 = c5 = int(out_channels)
        else:
            out_ch_in = tuple(int(c) for c in out_channels)
            if len(out_ch_in) == 3:
                c3, c4, c5 = out_ch_in
            elif len(out_ch_in) == 2 and self.drop_p5_out:
                c3, c4 = out_ch_in
                c5 = c4
            else:
                raise ValueError(
                    f"out_channels must be int or 3-tuple (or 2-tuple when drop_p5_out=True), "
                    f"got {out_channels}"
                )

        self._out_channels = (c3, c4) if self.drop_p5_out else (c3, c4, c5)

        # Lateral 1x1 projections from arbitrary backbone channels
        self.lat_p3 = ConvBNAct(in_ch[0], c3, kernel_size=1, act=act)
        self.lat_p4 = ConvBNAct(in_ch[1], c4, kernel_size=1, act=act)
        self.lat_p5 = ConvBNAct(in_ch[2], c5, kernel_size=1, act=act)

        # Top-down FPN pathway: P5 -> P4 -> P3
        self.reduce_p5_to_p4 = ConvBNAct(c5, c4, kernel_size=1, act=act)
        self.fpn_p4 = LightCSPBlock(c4 * 2, c4, num_blocks=num_blocks, act=act, depthwise=depthwise)

        self.reduce_p4_to_p3 = ConvBNAct(c4, c3, kernel_size=1, act=act)
        self.fpn_p3 = LightCSPBlock(c3 * 2, c3, num_blocks=num_blocks, act=act, depthwise=depthwise)

        # Bottom-up PAN pathway: P3 -> P4 (and P4 -> P5 unless P5 head output is pruned)
        down_cls = DWConvBNAct if depthwise else ConvBNAct
        self.down_p3_to_p4 = down_cls(c3, c3, kernel_size=3, stride=2, act=act)
        self.pan_p4 = LightCSPBlock(
            c3 + c4, c4, num_blocks=num_blocks, act=act, depthwise=depthwise
        )

        if not self.drop_p5_out:
            self.down_p4_to_p5: nn.Module | None = down_cls(
                c4, c4, kernel_size=3, stride=2, act=act
            )
            self.pan_p5: nn.Module | None = LightCSPBlock(
                c4 + c5, c5, num_blocks=num_blocks, act=act, depthwise=depthwise
            )
        else:
            self.down_p4_to_p5 = None
            self.pan_p5 = None

    @property
    def out_channels(self) -> tuple[int, ...]:
        return self._out_channels

    def forward(self, features: Sequence[Tensor]) -> list[Tensor]:
        if len(features) != 3:
            raise ValueError(f"PAFPN.forward expected 3 feature maps, got {len(features)}")

        p3 = self.lat_p3(features[0])
        p4 = self.lat_p4(features[1])
        p5 = self.lat_p5(features[2])

        # Top-down fusion
        p5_up = F.interpolate(self.reduce_p5_to_p4(p5), size=p4.shape[-2:], mode="nearest")
        f4 = self.fpn_p4(torch.cat([p4, p5_up], dim=1))

        f4_up = F.interpolate(self.reduce_p4_to_p3(f4), size=p3.shape[-2:], mode="nearest")
        n3 = self.fpn_p3(torch.cat([p3, f4_up], dim=1))

        # Bottom-up fusion
        n4 = self.pan_p4(torch.cat([self.down_p3_to_p4(n3), f4], dim=1))
        if self.drop_p5_out:
            return [n3, n4]

        assert self.down_p4_to_p5 is not None and self.pan_p5 is not None
        n5 = self.pan_p5(torch.cat([self.down_p4_to_p5(n4), p5], dim=1))
        return [n3, n4, n5]


class P2P3P4PAFPN(BaseNeck):
    """High-resolution small-object PAFPN fusing P5->P4->P3->P2 and emitting [P2, P3, P4].

    Designed for small/distant armor detection (strides 4, 8, 16) while keeping P5 global semantic
    context in the top-down path and pruning the unused P5 detection head.
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int | Sequence[int] = (48, 64, 96),
        p5_context_channels: int | None = None,
        num_blocks: int = 1,
        act: str = "relu",
        depthwise: bool = True,
    ):
        super().__init__()
        in_ch = tuple(int(c) for c in in_channels)
        if len(in_ch) != 4:
            raise ValueError(
                f"P2P3P4PAFPN expects 4 backbone scales (P2, P3, P4, P5), got {len(in_ch)}"
            )

        if isinstance(out_channels, int):
            c2 = c3 = c4 = int(out_channels)
        else:
            out_ch = tuple(int(c) for c in out_channels)
            if len(out_ch) != 3:
                raise ValueError(f"out_channels must be int or 3-tuple (P2,P3,P4), got {out_ch}")
            c2, c3, c4 = out_ch

        c5 = int(p5_context_channels) if p5_context_channels is not None else c4
        self._out_channels = (c2, c3, c4)

        # Lateral 1x1 projections for P2, P3, P4, P5
        self.lat_p2 = ConvBNAct(in_ch[0], c2, kernel_size=1, act=act)
        self.lat_p3 = ConvBNAct(in_ch[1], c3, kernel_size=1, act=act)
        self.lat_p4 = ConvBNAct(in_ch[2], c4, kernel_size=1, act=act)
        self.lat_p5 = ConvBNAct(in_ch[3], c5, kernel_size=1, act=act)

        # Top-down FPN pathway: P5 -> P4 -> P3 -> P2
        self.reduce_p5_to_p4 = ConvBNAct(c5, c4, kernel_size=1, act=act)
        self.fpn_p4 = LightCSPBlock(c4 * 2, c4, num_blocks=num_blocks, act=act, depthwise=depthwise)

        self.reduce_p4_to_p3 = ConvBNAct(c4, c3, kernel_size=1, act=act)
        self.fpn_p3 = LightCSPBlock(c3 * 2, c3, num_blocks=num_blocks, act=act, depthwise=depthwise)

        self.reduce_p3_to_p2 = ConvBNAct(c3, c2, kernel_size=1, act=act)
        self.fpn_p2 = LightCSPBlock(c2 * 2, c2, num_blocks=num_blocks, act=act, depthwise=depthwise)

        # Bottom-up PAN pathway: P2 -> P3 -> P4 (no P5 output)
        down_cls = DWConvBNAct if depthwise else ConvBNAct
        self.down_p2_to_p3 = down_cls(c2, c2, kernel_size=3, stride=2, act=act)
        self.pan_p3 = LightCSPBlock(
            c2 + c3, c3, num_blocks=num_blocks, act=act, depthwise=depthwise
        )

        self.down_p3_to_p4 = down_cls(c3, c3, kernel_size=3, stride=2, act=act)
        self.pan_p4 = LightCSPBlock(
            c3 + c4, c4, num_blocks=num_blocks, act=act, depthwise=depthwise
        )

    @property
    def out_channels(self) -> tuple[int, ...]:
        return self._out_channels

    def forward(self, features: Sequence[Tensor]) -> list[Tensor]:
        if len(features) != 4:
            raise ValueError(f"P2P3P4PAFPN.forward expected 4 feature maps, got {len(features)}")

        p2 = self.lat_p2(features[0])
        p3 = self.lat_p3(features[1])
        p4 = self.lat_p4(features[2])
        p5 = self.lat_p5(features[3])

        # Top-down fusion
        p5_up = F.interpolate(self.reduce_p5_to_p4(p5), size=p4.shape[-2:], mode="nearest")
        f4 = self.fpn_p4(torch.cat([p4, p5_up], dim=1))

        f4_up = F.interpolate(self.reduce_p4_to_p3(f4), size=p3.shape[-2:], mode="nearest")
        f3 = self.fpn_p3(torch.cat([p3, f4_up], dim=1))

        f3_up = F.interpolate(self.reduce_p3_to_p2(f3), size=p2.shape[-2:], mode="nearest")
        n2 = self.fpn_p2(torch.cat([p2, f3_up], dim=1))

        # Bottom-up fusion
        n3 = self.pan_p3(torch.cat([self.down_p2_to_p3(n2), f3], dim=1))
        n4 = self.pan_p4(torch.cat([self.down_p3_to_p4(n3), f4], dim=1))

        return [n2, n3, n4]
