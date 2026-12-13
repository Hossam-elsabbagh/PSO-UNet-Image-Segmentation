"""Model and loss controls for the isolated enhanced segmentation study."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from src.losses import masked_bce_with_logits, masked_soft_dice_loss
from src.unet import CompactUNet


def _normalization(name: str, channels: int) -> nn.Module:
    if name == "none":
        return nn.Identity()
    if name == "batch":
        return nn.BatchNorm2d(channels)
    groups = min(8, max(1, channels // 2))
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class _ConvBlock(nn.Module):
    """Two normalized convolutions with an optional residual projection."""

    def __init__(self, in_channels: int, out_channels: int, norm: str, residual: bool) -> None:
        super().__init__()
        use_bias = norm == "none"
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=use_bias),
            _normalization(norm, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=use_bias),
            _normalization(norm, out_channels),
        )
        self.shortcut = None
        if residual:
            self.shortcut = (
                nn.Identity()
                if in_channels == out_channels
                else nn.Conv2d(in_channels, out_channels, 1, bias=False)
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.layers(inputs)
        if self.shortcut is not None:
            output = output + self.shortcut(inputs)
        return F.relu(output, inplace=True)


class _ConfigurableUNet(nn.Module):
    def __init__(
        self, architecture: str, base_channels: int, depth: int, dropout: float,
        normalization: str, upsampling: str,
    ) -> None:
        super().__init__()
        self.config = dict(
            architecture=architecture,
            base_channels=base_channels,
            depth=depth,
            dropout=dropout,
            normalization=normalization,
            upsampling=upsampling,
        )
        residual = architecture == "residual"
        widths = [base_channels * 2**level for level in range(depth + 1)]
        self.encoder = nn.ModuleList(
            _ConvBlock(previous, width, normalization, residual)
            for previous, width in zip([3, *widths[:-2]], widths[:-1])
        )
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _ConvBlock(widths[-2], widths[-1], normalization, residual)
        self.dropout = nn.Dropout2d(dropout)

        self.upsampling = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for deeper, skip in zip(reversed(widths[1:]), reversed(widths[:-1])):
            if upsampling == "transpose":
                self.upsampling.append(nn.ConvTranspose2d(deeper, skip, 2, stride=2))
                merge_channels = 2 * skip
            else:
                self.upsampling.append(nn.Identity())
                merge_channels = deeper + skip
            self.decoder.append(_ConvBlock(merge_channels, skip, normalization, residual))
        self.output = nn.Conv2d(base_channels, 1, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = inputs
        skips = []
        for block in self.encoder:
            output = block(output)
            skips.append(output)
            output = self.pool(output)
        output = self.dropout(self.bottleneck(output))
        for upsample, block, skip in zip(self.upsampling, self.decoder, reversed(skips)):
            output = upsample(output)
            if output.shape[-2:] != skip.shape[-2:]:
                output = F.interpolate(output, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            output = block(torch.cat((skip, output), dim=1))
        return self.output(output)

    def get_config(self) -> dict[str, object]:
        """Return keyword arguments for build_model."""
        return dict(self.config)


def build_model(
    architecture: str = "historical",
    *,
    base_channels: int = 16,
    depth: int = 4,
    dropout: float = 0.1,
    normalization: str | None = None,
    upsampling: str = "bilinear",
) -> nn.Module:
    """Build a model for one-logit binary segmentation.

    Historical uses the original CompactUNet and its constructor config.
    Plain and residual use the enhanced constructor config.
    """
    if architecture not in {"historical", "plain", "residual"}:
        raise ValueError(f"Unknown architecture: {architecture}")
    if not isinstance(base_channels, int) or not isinstance(depth, int):
        raise ValueError("base_channels and depth must be integers")
    if base_channels < 1 or depth not in {3, 4, 5} or not 0 <= dropout < 1:
        raise ValueError("Expected positive base_channels, depth in [3, 5], and dropout in [0, 1)")
    if normalization is None:
        normalization = "group" if architecture == "residual" else "none"
    if normalization not in {"none", "group", "batch"}:
        raise ValueError(f"Unknown normalization: {normalization}")
    if upsampling not in {"bilinear", "transpose"}:
        raise ValueError(f"Unknown upsampling: {upsampling}")
    if architecture == "historical":
        if (depth, normalization, upsampling) != (4, "none", "bilinear"):
            raise ValueError("Historical U-Net requires depth=4, normalization='none', and bilinear upsampling")
        return CompactUNet(
            encoder_channels=tuple(base_channels * 2**level for level in range(4)),
            bottleneck_channels=base_channels * 16,
            dropout=dropout,
        )
    return _ConfigurableUNet(architecture, base_channels, depth, dropout, normalization, upsampling)


def _masked_average(pixel_loss: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    counts = valid.flatten(1).sum(dim=1)
    reduced = (pixel_loss * valid).flatten(1).sum(dim=1) / counts.clamp_min(1)
    return reduced.sum() / (counts > 0).sum().clamp_min(1)


def _focal_loss(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return _masked_average((-torch.expm1(-bce)).square() * bce, valid)


def _tversky_loss(
    logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, power: float,
) -> torch.Tensor:
    probabilities = logits.sigmoid()
    positives = probabilities * targets
    tp = (positives * valid).flatten(1).sum(dim=1)
    fp = ((probabilities - positives) * valid).flatten(1).sum(dim=1)
    fn = ((targets - positives) * valid).flatten(1).sum(dim=1)
    smooth = 1e-6
    loss = ((0.3 * fp + 0.7 * fn) / (tp + 0.3 * fp + 0.7 * fn + smooth)).pow(power)
    included = valid.flatten(1).any(dim=1)
    return (loss * included).sum() / included.sum().clamp_min(1)


def segmentation_loss(
    logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor, *,
    kind: str = "bce_dice", bce_weight: float = 0.5,
) -> torch.Tensor:
    """Calculate an equally weighted mean over images with labeled pixels.

    Focal BCE uses gamma 2. Tversky weights FP and FN by 0.3 and 0.7.
    Focal Tversky raises the Tversky loss to the power of 4/3.
    """
    if logits.ndim != 4 or logits.shape != targets.shape or logits.shape != valid_mask.shape:
        raise ValueError("Expected logits, targets and valid_mask with identical NCHW shapes")
    if not 0 <= bce_weight <= 1:
        raise ValueError("bce_weight must be in [0, 1]")
    valid = valid_mask > 0
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    logits = torch.where(valid, logits, 0.0)
    targets = torch.where(valid, targets.to(logits.dtype), 0.0)

    if kind == "bce_dice":
        return (
            bce_weight * masked_bce_with_logits(logits, targets, valid)
            + (1 - bce_weight) * masked_soft_dice_loss(logits, targets, valid)
        )
    losses: dict[str, Callable[..., torch.Tensor]] = {
        "bce": masked_bce_with_logits,
        "dice": masked_soft_dice_loss,
        "focal": _focal_loss,
    }
    if kind in losses:
        return losses[kind](logits, targets, valid)
    if kind == "tversky":
        return _tversky_loss(logits, targets, valid, power=1.0)
    if kind == "focal_tversky":
        return _tversky_loss(logits, targets, valid, power=4 / 3)
    raise ValueError(f"Unknown segmentation loss: {kind}")
