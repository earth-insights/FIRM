"""Optimizer and learning-rate scheduler."""

from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import LambdaLR

from ..config import Config


def build_optimizer(model, cfg: Config) -> torch.optim.Optimizer:
    base_lr = cfg.optim.lr
    scale = cfg.model.trainable.embed_lmhead_lr_scale
    heavy = cfg.model.trainable.full_unfreeze_embed_lmhead

    decay_main, decay_embed = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if heavy and ("embed_tokens" in name or "lm_head" in name):
            decay_embed.append(p)
        else:
            decay_main.append(p)

    groups = [{"params": decay_main, "lr": base_lr}]
    if decay_embed:
        groups.append({"params": decay_embed, "lr": base_lr * scale})

    return torch.optim.AdamW(
        groups, lr=base_lr, betas=tuple(cfg.optim.betas),
        eps=cfg.optim.eps, weight_decay=cfg.optim.weight_decay,
    )


def build_scheduler(optimizer, cfg: Config) -> LambdaLR:
    max_steps = cfg.optim.max_steps
    warmup = int(cfg.optim.warmup_ratio * max_steps)
    min_ratio = cfg.optim.min_lr / cfg.optim.lr if cfg.optim.lr > 0 else 0.0

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step) / max(1, warmup)
        if cfg.optim.scheduler == "constant":
            return 1.0
        progress = (step - warmup) / max(1, max_steps - warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)
