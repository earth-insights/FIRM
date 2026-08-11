"""Pixel mask BCE-Dice loss with optional boundary weighting and residual regularization."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bce_dice_loss(
    logit: torch.Tensor,
    prob: torch.Tensor,
    gt: torch.Tensor,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
    dice_eps: float = 1.0,
    weight: torch.Tensor | None = None,
) -> dict:
    gt = gt.to(prob.dtype)
    bce_elem = F.binary_cross_entropy_with_logits(logit, gt, reduction="none")
    if weight is not None:
        w = weight.to(bce_elem.dtype)
        bce = (w * bce_elem).sum() / w.sum().clamp_min(1e-6)
    else:
        bce = bce_elem.mean()
    inter = (prob * gt).sum()
    denom = prob.sum() + gt.sum()
    dice = 1.0 - (2.0 * inter + dice_eps) / (denom + dice_eps)
    loss = bce_weight * bce + dice_weight * dice
    return {"loss": loss, "bce": bce, "dice": dice}


def residual_reg(residual: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Penalize residuals outside the detached gate to preserve the codebook prior."""
    return ((1.0 - gate) * residual.abs()).mean()


def boundary_weight_map(gt: torch.Tensor, dilate: int, weight: float) -> torch.Tensor:
    """Weight BCE inside a dilated ground-truth boundary band."""
    g = gt.to(torch.float32)[None, None]
    k = 3
    dil = F.max_pool2d(g, k, stride=1, padding=k // 2)
    ero = -F.max_pool2d(-g, k, stride=1, padding=k // 2)
    band = (dil - ero) > 0
    if dilate > 0:
        ks = 2 * dilate + 1
        band = F.max_pool2d(band.float(), ks, stride=1, padding=dilate) > 0
    wmap = torch.ones_like(g)
    wmap[band] = float(weight)
    return wmap[0, 0]
