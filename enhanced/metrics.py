"""Per-image valid-pixel overlap and trimap-aware boundary metrics."""

from __future__ import annotations

import torch


def _pixels(bits: torch.Tensor) -> torch.Tensor:
    return bits.flatten(1).sum(dim=1).to(torch.float64)


def _boundaries(mask: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mark both endpoints of each labeled 4-neighbor foreground transition."""
    vertical = (mask[..., 1:, :] != mask[..., :-1, :]) & valid[..., 1:, :] & valid[..., :-1, :]
    horizontal = (mask[..., :, 1:] != mask[..., :, :-1]) & valid[..., :, 1:] & valid[..., :, :-1]
    boundary = torch.zeros_like(mask)
    boundary[..., 1:, :] |= vertical
    boundary[..., :-1, :] |= vertical
    boundary[..., :, 1:] |= horizontal
    boundary[..., :, :-1] |= horizontal
    return boundary


def _within_distance(mask: torch.Tensor, valid: torch.Tensor, radius: int) -> torch.Tensor:
    """Grow through connected labeled pixels using Manhattan distance."""
    near = mask
    for _ in range(radius):
        expanded = near.clone()
        expanded[..., 1:, :] |= near[..., :-1, :]
        expanded[..., :-1, :] |= near[..., 1:, :]
        expanded[..., :, 1:] |= near[..., :, :-1]
        expanded[..., :, :-1] |= near[..., :, 1:]
        near = expanded & valid
    return near


@torch.no_grad()
def per_image_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    threshold: float = 0.5,
    boundary_tolerance: int = 2,
) -> dict[str, torch.Tensor]:
    """Compute foreground and labeled-transition metrics for each image.

    Foreground metrics are one for two empty foreground sets. Use included to
    select images with labeled pixels. Boundary metrics include only images with
    at least one ground-truth transition between two labeled neighbors. Report
    boundary_included coverage because an unsupervised trimap band can hide the
    true contour. Matches may traverse only valid pixels.
    """
    if logits.ndim != 4 or logits.shape != targets.shape or logits.shape != valid_mask.shape:
        raise ValueError("Expected logits, targets and valid_mask with identical NCHW shapes")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if not isinstance(boundary_tolerance, int) or boundary_tolerance < 0:
        raise ValueError("boundary_tolerance must be a nonnegative integer")

    valid = valid_mask > 0
    prediction = (logits.sigmoid() >= threshold) & valid
    actual = (targets > 0.5) & valid
    tp = _pixels(prediction & actual)
    predicted_count = _pixels(prediction)
    actual_count = _pixels(actual)
    total = predicted_count + actual_count
    both_empty = total == 0
    perfect = torch.ones_like(tp)
    prediction_boundary = _boundaries(prediction, valid)
    actual_boundary = _boundaries(actual, valid)
    predicted_edge_count = _pixels(prediction_boundary)
    actual_edge_count = _pixels(actual_boundary)
    boundary_included = actual_edge_count > 0
    boundary_precision = (
        _pixels(prediction_boundary & _within_distance(actual_boundary, valid, boundary_tolerance))
        / predicted_edge_count.clamp_min(1)
    )
    boundary_recall = (
        _pixels(actual_boundary & _within_distance(prediction_boundary, valid, boundary_tolerance))
        / actual_edge_count.clamp_min(1)
    )
    boundary_f1 = (
        2 * boundary_precision * boundary_recall
        / (boundary_precision + boundary_recall).clamp_min(torch.finfo(tp.dtype).tiny)
    )
    return {
        "dice": torch.where(both_empty, perfect, 2 * tp / total.clamp_min(1)),
        "iou": torch.where(both_empty, perfect, tp / (total - tp).clamp_min(1)),
        "precision": torch.where(both_empty, perfect, tp / predicted_count.clamp_min(1)),
        "recall": torch.where(both_empty, perfect, tp / actual_count.clamp_min(1)),
        "included": valid.flatten(1).any(dim=1),
        "boundary_precision": boundary_precision.masked_fill(~boundary_included, float("nan")),
        "boundary_recall": boundary_recall.masked_fill(~boundary_included, float("nan")),
        "boundary_f1": boundary_f1.masked_fill(~boundary_included, float("nan")),
        "boundary_included": boundary_included,
    }
