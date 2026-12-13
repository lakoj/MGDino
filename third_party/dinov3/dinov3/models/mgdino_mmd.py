# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# MGDino downstream decoder additions. The surrounding DINOv3 code remains
# governed by the DINOv3 license in this repository.

from __future__ import annotations

from contextlib import nullcontext
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn


MMD_TARGETS = ("eyelid", "mg_area", "gland")


class MultiScaleStripConvolution(nn.Module):
    """Parallel horizontal or vertical strip convolutions from MMD Eq. (9)."""

    def __init__(self, channels: int, kernel_sizes: Sequence[int], direction: str):
        super().__init__()
        if direction not in {"horizontal", "vertical"}:
            raise ValueError("direction must be 'horizontal' or 'vertical'")
        kernels = tuple(int(kernel) for kernel in kernel_sizes)
        if not kernels or any(kernel < 1 or kernel % 2 == 0 for kernel in kernels):
            raise ValueError("strip kernel sizes must be non-empty positive odd integers")
        branches = []
        for kernel in kernels:
            if direction == "horizontal":
                kernel_size, padding = (1, kernel), (0, kernel // 2)
            else:
                kernel_size, padding = (kernel, 1), (kernel // 2, 0)
            branches.append(nn.Conv2d(channels, channels, kernel_size, padding=padding, bias=False))
        self.branches = nn.ModuleList(branches)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * len(kernels), channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, channels),
            nn.GELU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([branch(features) for branch in self.branches], dim=1))


class BidirectionalCrossDirectionAttention(nn.Module):
    """Horizontal-to-vertical and vertical-to-horizontal cross-attention."""

    def __init__(self, channels: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.horizontal_queries_vertical = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.vertical_queries_horizontal = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.horizontal_projection = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.vertical_projection = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    @staticmethod
    def _tokens(features: torch.Tensor) -> torch.Tensor:
        return features.flatten(2).transpose(1, 2)

    @staticmethod
    def _feature_map(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], height, width)

    def forward(
        self,
        horizontal: torch.Tensor,
        vertical: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if horizontal.shape != vertical.shape:
            raise ValueError("BCDA horizontal and vertical features must have identical shapes")
        height, width = horizontal.shape[-2:]
        horizontal_tokens = self._tokens(horizontal)
        vertical_tokens = self._tokens(vertical)
        refined_horizontal, _ = self.horizontal_queries_vertical(
            query=horizontal_tokens,
            key=vertical_tokens,
            value=vertical_tokens,
            need_weights=False,
        )
        refined_vertical, _ = self.vertical_queries_horizontal(
            query=vertical_tokens,
            key=horizontal_tokens,
            value=horizontal_tokens,
            need_weights=False,
        )
        refined_horizontal = self.horizontal_projection(
            self._feature_map(refined_horizontal, height, width)
        )
        refined_vertical = self.vertical_projection(
            self._feature_map(refined_vertical, height, width)
        )
        return refined_horizontal, refined_vertical


class MultiLevelMeibographyDecoder(nn.Module):
    """Multi-level Meibography Decoder (MMD) for three hierarchical masks."""

    def __init__(
        self,
        *,
        in_channels: Sequence[int],
        decoder_channels: int = 256,
        strip_kernel_sizes: Sequence[int] = (7, 11, 21),
        attention_heads: int = 8,
        attention_dropout: float = 0.0,
        targets: Sequence[str] = MMD_TARGETS,
    ):
        super().__init__()
        in_channels = tuple(int(channels) for channels in in_channels)
        if not in_channels:
            raise ValueError("MMD requires at least one encoder feature level")
        self.expected_levels = len(in_channels)
        self.targets = tuple(str(target) for target in targets)
        if not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError("MMD targets must be non-empty and unique")

        self.multi_level_projection = nn.Sequential(
            nn.Conv2d(sum(in_channels), decoder_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, decoder_channels),
            nn.GELU(),
        )
        self.horizontal_norm = nn.GroupNorm(1, decoder_channels)
        self.vertical_norm = nn.GroupNorm(1, decoder_channels)
        self.horizontal_strips = MultiScaleStripConvolution(
            decoder_channels, strip_kernel_sizes, "horizontal"
        )
        self.vertical_strips = MultiScaleStripConvolution(
            decoder_channels, strip_kernel_sizes, "vertical"
        )
        self.cross_direction_attention = BidirectionalCrossDirectionAttention(
            decoder_channels, attention_heads, attention_dropout
        )
        self.direction_fusion = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, decoder_channels),
            nn.GELU(),
        )
        self.segmentation_heads = nn.ModuleDict(
            {target: nn.Conv2d(decoder_channels, 1, kernel_size=1) for target in self.targets}
        )

    def forward(
        self,
        features: Sequence[torch.Tensor],
        *,
        output_size: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        if len(features) != self.expected_levels:
            raise ValueError(f"MMD expected {self.expected_levels} levels, got {len(features)}")
        spatial_size = features[0].shape[-2:]
        if any(feature.ndim != 4 for feature in features):
            raise ValueError("MMD encoder features must all be [B,C,H,W]")
        aligned = [
            feature
            if feature.shape[-2:] == spatial_size
            else F.interpolate(feature, size=spatial_size, mode="bilinear", align_corners=False)
            for feature in features
        ]
        fused_levels = self.multi_level_projection(torch.cat(aligned, dim=1))
        horizontal = self.horizontal_strips(self.horizontal_norm(fused_levels))
        vertical = self.vertical_strips(self.vertical_norm(fused_levels))
        horizontal, vertical = self.cross_direction_attention(horizontal, vertical)
        decoded = self.direction_fusion(torch.cat([horizontal, vertical], dim=1))
        return {
            target: F.interpolate(
                head(decoded), size=output_size, mode="bilinear", align_corners=False
            )
            for target, head in self.segmentation_heads.items()
        }


class MGDinoSegmentor(nn.Module):
    """Frozen DINOv3 encoder plus MMD, using blocks 3/6/9/12 by default."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        layer_indices: Sequence[int] = (2, 5, 8, 11),
        decoder_channels: int = 256,
        strip_kernel_sizes: Sequence[int] = (7, 11, 21),
        attention_heads: int = 8,
        attention_dropout: float = 0.0,
        targets: Sequence[str] = MMD_TARGETS,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.layer_indices = tuple(int(index) for index in layer_indices)
        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        embed_dim = int(getattr(backbone, "embed_dim"))
        self.decoder = MultiLevelMeibographyDecoder(
            in_channels=(embed_dim,) * len(self.layer_indices),
            decoder_channels=decoder_channels,
            strip_kernel_sizes=strip_kernel_sizes,
            attention_heads=attention_heads,
            attention_dropout=attention_dropout,
            targets=targets,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        context = torch.no_grad() if self.freeze_backbone else nullcontext()
        with context:
            features = self.backbone.get_intermediate_layers(
                images,
                n=self.layer_indices,
                reshape=True,
                norm=True,
            )
        return self.decoder(features, output_size=images.shape[-2:])


def hierarchical_segmentation_loss(
    logits: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor | None],
    *,
    eps: float = 1.0e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sum Dice+BCE over available targets, excluding missing annotations."""

    losses = {}
    total = None
    for name, prediction in logits.items():
        target = targets.get(name)
        if target is None:
            continue
        if target.ndim == 3:
            target = target.unsqueeze(1)
        target = target.to(device=prediction.device, dtype=prediction.dtype)
        if target.shape != prediction.shape:
            raise ValueError(
                f"Target '{name}' shape {tuple(target.shape)} does not match logits {tuple(prediction.shape)}"
            )
        bce = F.binary_cross_entropy_with_logits(prediction, target)
        probabilities = prediction.sigmoid()
        reduce_dims = tuple(range(1, prediction.ndim))
        intersection = (probabilities * target).sum(dim=reduce_dims)
        denominator = probabilities.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
        dice = 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()
        target_loss = bce + dice
        losses[f"{name}_bce"] = bce
        losses[f"{name}_dice"] = dice
        losses[f"{name}_loss"] = target_loss
        total = target_loss if total is None else total + target_loss
    if total is None:
        raise ValueError("No annotated MMD targets were supplied")
    losses["total"] = total
    return total, losses
