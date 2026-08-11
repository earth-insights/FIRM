"""Aggregate code and Dice losses over all segmentation targets in a micro-batch."""

from __future__ import annotations

import torch

from ..config import LossCfg
from .code_loss import build_class_weight_vector, code_ce_hamming_loss
from .dice_loss import soft_dice_from_logits


def compute_segmentation_losses(per_target: list[dict], codebook, loss_cfg: LossCfg):
    """Average code loss by position and soft-Dice by target."""
    device = per_target[0]["logits"].device if per_target else torch.device("cpu")
    cw = build_class_weight_vector(loss_cfg.class_weight, codebook.size,
                                   codebook.background_value).to(device)

    all_logits = torch.cat([t["logits"] for t in per_target], dim=0)
    all_targets = torch.cat([t["target"].to(device) for t in per_target], dim=0)
    loss_sum, count = code_ce_hamming_loss(
        all_logits, all_targets, codebook.hamming_table, cw,
        lambda_ce=loss_cfg.lambda_ce,
        lambda_hamming=loss_cfg.lambda_hamming,
        mode=loss_cfg.class_weight.mode,
        focal_gamma=loss_cfg.class_weight.focal_gamma,
    )
    mask_loss = loss_sum / count.clamp_min(1.0)

    dice_terms = []
    for t in per_target:
        dice_terms.append(
            soft_dice_from_logits(
                t["logits"], t["y0"], codebook.bit_table, t["h1"], t["w1"],
                eps=loss_cfg.dice_eps,
            )
        )
    dice_loss = torch.stack(dice_terms).mean() if dice_terms else all_logits.new_zeros(())

    with torch.no_grad():
        pred = all_logits.argmax(dim=-1)
        acc = (pred == all_targets).float().mean()
        fg_gt = (all_targets != codebook.background_value).float().mean()
    stats = {"code_acc": acc.item(), "fg_code_ratio": fg_gt.item(),
             "n_positions": int(count.item())}
    return {"mask_loss": mask_loss, "dice_loss": dice_loss, "stats": stats}
