"""Anchor-free decoupled head predicting class(2), color(3), box_ltrb(4), and 4 corners(8)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...data.schema import NUM_CLASSES, NUM_COLORS, NUM_CORNERS
from ..interfaces import BaseHead, HeadOutputs
from ..necks.pafpn import ConvBNAct, DWConvBNAct


def make_anchor_grid(
    feature_shapes: Sequence[tuple[int, int]],
    strides: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Generate pixel-space anchor centers (A, 2) and strides (A, 1) across pyramid levels."""
    anchor_list: list[Tensor] = []
    stride_list: list[Tensor] = []
    for (fh, fw), stride in zip(feature_shapes, strides, strict=True):
        sy = (torch.arange(fh, device=device, dtype=dtype) + 0.5) * float(stride)
        sx = (torch.arange(fw, device=device, dtype=dtype) + 0.5) * float(stride)
        grid_y, grid_x = torch.meshgrid(sy, sx, indexing="ij")
        anchors = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)
        anchor_list.append(anchors)
        stride_list.append(torch.full((fh * fw, 1), float(stride), device=device, dtype=dtype))
    return torch.cat(anchor_list, dim=0), torch.cat(stride_list, dim=0)


class ScaleHeadBranch(nn.Module):
    """Per-scale decoupled semantic & geometry branches with clean output conv names for PTQ."""

    def __init__(
        self,
        in_channels: int,
        feat_channels: int,
        num_classes: int,
        num_colors: int,
        num_corners: int,
        act: str = "silu",
        prior_prob: float = 0.01,
        depthwise_sem: bool = False,
        depthwise_geo: bool = False,
        color_skip: bool = False,
    ):
        super().__init__()
        sem_block = DWConvBNAct if depthwise_sem else ConvBNAct
        geo_block = DWConvBNAct if depthwise_geo else ConvBNAct
        self.sem_tower = nn.Sequential(
            sem_block(in_channels, feat_channels, kernel_size=3, act=act),
            sem_block(feat_channels, feat_channels, kernel_size=3, act=act),
        )
        self.geo_tower = nn.Sequential(
            geo_block(in_channels, feat_channels, kernel_size=3, act=act),
            geo_block(feat_channels, feat_channels, kernel_size=3, act=act),
        )
        # Optional shallow 1x1 skip preserving local light-bar RGB color contrast for color_out
        self.color_skip_proj: nn.Module | None = (
            ConvBNAct(in_channels, feat_channels, kernel_size=1, act=act) if color_skip else None
        )

        # Explicitly named 1x1 output layers so NNCF PTQ can protect them cleanly
        self.cls_out = nn.Conv2d(feat_channels, num_classes, kernel_size=1)
        self.color_out = nn.Conv2d(feat_channels, num_colors, kernel_size=1)
        self.box_out = nn.Conv2d(feat_channels, 4, kernel_size=1)
        self.kpt_out = nn.Conv2d(feat_channels, num_corners * 2, kernel_size=1)

        self._init_biases(prior_prob)

    def _init_biases(self, prior_prob: float) -> None:
        cls_bias = -math.log((1.0 - prior_prob) / prior_prob)
        assert self.cls_out.bias is not None
        assert self.color_out.bias is not None
        assert self.box_out.bias is not None
        assert self.kpt_out.bias is not None
        nn.init.constant_(self.cls_out.bias, cls_bias)
        nn.init.constant_(self.color_out.bias, 0.0)
        # Positive initial ltrb bias prevents dead ReLU at step 0
        nn.init.constant_(self.box_out.bias, 1.0)
        nn.init.constant_(self.kpt_out.bias, 0.0)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        sem = self.sem_tower(x)
        geo = self.geo_tower(x)
        color_feat = sem + self.color_skip_proj(x) if self.color_skip_proj is not None else sem
        cls_logits = self.cls_out(sem)
        color_logits = self.color_out(color_feat)
        box_ltrb = F.relu(self.box_out(geo))
        kpts_offset = self.kpt_out(geo)
        return cls_logits, color_logits, box_ltrb, kpts_offset


class Decoupled4PtColorHead(BaseHead):
    """Multi-scale anchor-free decoupled head for 4-corner armor detection and color."""

    def __init__(
        self,
        in_channels: Sequence[int],
        strides: Sequence[int] = (8, 16, 32),
        feat_channels: int | Sequence[int] = 96,
        num_classes: int = NUM_CLASSES,
        num_colors: int = NUM_COLORS,
        num_corners: int = NUM_CORNERS,
        act: str = "silu",
        prior_prob: float = 0.01,
        depthwise_sem: bool = False,
        depthwise_geo: bool = False,
        color_skip: bool = False,
    ):
        super().__init__()
        if len(in_channels) != len(strides):
            raise ValueError(
                f"in_channels ({len(in_channels)}) and strides ({len(strides)}) must match"
            )
        if isinstance(feat_channels, int):
            branch_channels = tuple(int(feat_channels) for _ in in_channels)
        else:
            branch_channels = tuple(int(c) for c in feat_channels)
            if len(branch_channels) != len(in_channels):
                raise ValueError(
                    f"feat_channels ({len(branch_channels)}) must match in_channels ({len(in_channels)})"
                )

        self.num_classes = int(num_classes)
        self.num_colors = int(num_colors)
        self.num_corners = int(num_corners)
        self.strides = tuple(int(s) for s in strides)
        self._anchor_cache: dict[
            tuple[tuple[tuple[int, int], ...], torch.device, torch.dtype],
            tuple[Tensor, Tensor],
        ] = {}

        self.branches = nn.ModuleList(
            [
                ScaleHeadBranch(
                    in_channels=int(cin),
                    feat_channels=int(fch),
                    num_classes=self.num_classes,
                    num_colors=self.num_colors,
                    num_corners=self.num_corners,
                    act=act,
                    prior_prob=prior_prob,
                    depthwise_sem=bool(depthwise_sem),
                    depthwise_geo=bool(depthwise_geo),
                    color_skip=bool(color_skip),
                )
                for cin, fch in zip(in_channels, branch_channels, strict=True)
            ]
        )

    def forward(self, features: Sequence[Tensor]) -> HeadOutputs:
        if len(features) != len(self.branches):
            raise ValueError(
                f"Head expected {len(self.branches)} feature maps, got {len(features)}"
            )

        cls_list: list[Tensor] = []
        color_list: list[Tensor] = []
        box_list: list[Tensor] = []
        kpt_list: list[Tensor] = []
        shapes: list[tuple[int, int]] = []

        for feat, branch in zip(features, self.branches, strict=True):
            bsz, _, fh, fw = feat.shape
            shapes.append((fh, fw))
            cls_map, col_map, box_map, kpt_map = branch(feat)
            cls_list.append(cls_map.permute(0, 2, 3, 1).reshape(bsz, fh * fw, self.num_classes))
            color_list.append(col_map.permute(0, 2, 3, 1).reshape(bsz, fh * fw, self.num_colors))
            box_list.append(box_map.permute(0, 2, 3, 1).reshape(bsz, fh * fw, 4))
            kpt_list.append(kpt_map.permute(0, 2, 3, 1).reshape(bsz, fh * fw, self.num_corners * 2))

        cls_logits = torch.cat(cls_list, dim=1)
        color_logits = torch.cat(color_list, dim=1)
        box_ltrb = torch.cat(box_list, dim=1)
        kpts_offset = torch.cat(kpt_list, dim=1)

        if torch.onnx.is_in_onnx_export():
            anchor_points, stride_tensor = make_anchor_grid(
                shapes, self.strides, device=cls_logits.device, dtype=cls_logits.dtype
            )
        else:
            cache_key = (tuple(shapes), cls_logits.device, cls_logits.dtype)
            cached = self._anchor_cache.get(cache_key)
            if cached is None:
                cached = make_anchor_grid(
                    shapes, self.strides, device=cls_logits.device, dtype=cls_logits.dtype
                )
                self._anchor_cache[cache_key] = cached
            anchor_points, stride_tensor = cached

        # Decode ltrb & 4 corners into model input pixel coordinates
        # anchor_points: (1, A, 2), stride_tensor: (1, A, 1)
        ap = anchor_points.unsqueeze(0)
        st = stride_tensor.unsqueeze(0)
        lt = box_ltrb[..., :2] * st
        rb = box_ltrb[..., 2:] * st
        decoded_boxes = torch.cat([ap - lt, ap + rb], dim=-1)

        bsz, num_anchors = cls_logits.shape[:2]
        kpt_deltas = kpts_offset.reshape(bsz, num_anchors, self.num_corners, 2) * st.unsqueeze(-1)
        decoded_kpts = ap.unsqueeze(2) + kpt_deltas

        return HeadOutputs(
            cls_logits=cls_logits,
            color_logits=color_logits,
            box_ltrb=box_ltrb,
            kpts_offset=kpts_offset,
            anchor_points=anchor_points,
            stride_tensor=stride_tensor,
            decoded_boxes=decoded_boxes,
            decoded_kpts=decoded_kpts,
        )
