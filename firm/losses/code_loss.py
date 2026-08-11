"""Codebook loss combining weighted or focal CE with expected Hamming distance."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import ClassWeightCfg


def build_class_weight_vector(cfg: ClassWeightCfg, codebook_size: int,
                              background_value: int = 0) -> torch.Tensor:
    w = torch.full((codebook_size,), cfg.foreground_weight, dtype=torch.float32)
    if cfg.mode == "weight":
        w[background_value] = cfg.background_weight
    return w


def code_ce_hamming_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    hamming_table: torch.Tensor,
    class_weight: torch.Tensor,
    *,
    lambda_ce: float = 1.0,
    lambda_hamming: float = 1.0,
    mode: str = "weight",
    focal_gamma: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return summed weighted loss and position count for batch-wide normalization."""
    logits = logits.float()
    log_p = F.log_softmax(logits, dim=-1)
    p = log_p.exp()
    tgt = target.to(logits.device).long()

    ce = F.nll_loss(log_p, tgt, reduction="none")
    if mode == "focal":
        pt = p.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-6)
        ce = (1.0 - pt) ** focal_gamma * ce

    # Gather each target's distance row to compute E_P[d_H(c, target)].
    d_rows = hamming_table.to(logits.device)[tgt]
    hamming = (p * d_rows).sum(dim=-1)

    w = class_weight.to(logits.device)[tgt]
    per_pos = w * (lambda_ce * ce + lambda_hamming * hamming)
    return per_pos.sum(), torch.tensor(float(per_pos.numel()), device=logits.device)
