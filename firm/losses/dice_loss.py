"""Marginalize code posteriors into a soft foreground map for Dice loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def assemble_soft_foreground(p: torch.Tensor, bit_table: torch.Tensor,
                             h1: int, w1: int) -> torch.Tensor:
    """Assemble posteriors using the codebook's row-major sub-cell layout."""
    q = p @ bit_table.to(p.dtype)
    n_bits = bit_table.shape[1]
    r = int(round(n_bits ** 0.5))
    assert r * r == n_bits, f"bit_table second dim {n_bits} is not a perfect square"
    return q.view(h1, w1, r, r).permute(0, 2, 1, 3).reshape(h1 * r, w1 * r)


def soft_foreground_at_grid(
    logits: torch.Tensor,
    bit_table: torch.Tensor,
    h1: int, w1: int,
    out_h: int, out_w: int,
) -> torch.Tensor:
    """Return a differentiable soft foreground map, resizing only when requested."""
    p = F.softmax(logits.float(), dim=-1)
    Q = assemble_soft_foreground(p, bit_table, h1, w1)
    if Q.shape == (out_h, out_w):
        return Q
    return F.interpolate(
        Q[None, None], size=(out_h, out_w), mode="bilinear", align_corners=False
    )[0, 0]


def soft_dice_from_logits(
    logits: torch.Tensor,
    y0: torch.Tensor,
    bit_table: torch.Tensor,
    h1: int, w1: int,
    eps: float = 1.0,
) -> torch.Tensor:
    p = F.softmax(logits.float(), dim=-1)
    Q = assemble_soft_foreground(p, bit_table, h1, w1)
    G = y0.to(Q.device).float()
    if G.shape != Q.shape:
        # Tolerate callers with a mismatched target grid.
        G = F.interpolate(G[None, None], size=Q.shape, mode="nearest")[0, 0]
    inter = (Q * G).sum()
    denom = Q.sum() + G.sum()
    return 1.0 - (2.0 * inter + eps) / (denom + eps)
