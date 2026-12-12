"""Restrict embedding and language-head updates to selected token rows."""

from __future__ import annotations

import torch
import torch.nn as nn


def _row_mask_hook(weight: nn.Parameter, trainable_rows: list[int]):
    rows = torch.tensor(sorted(set(trainable_rows)), dtype=torch.long)
    keep = {"mask": None}

    def hook(grad: torch.Tensor) -> torch.Tensor:
        if keep["mask"] is None or keep["mask"].device != grad.device:
            m = torch.zeros(grad.shape[0], 1, device=grad.device, dtype=grad.dtype)
            m[rows.to(grad.device)] = 1.0
            keep["mask"] = m
        return grad * keep["mask"]

    return weight.register_hook(hook)


def apply_row_grad_mask(weight: nn.Parameter, trainable_rows: list[int]):
    """Unfreeze ``weight`` and restrict its trainable rows."""
    weight.requires_grad_(True)
    return _row_mask_hook(weight, trainable_rows)


@torch.no_grad()
def init_new_rows(weight: nn.Parameter, rows: list[int], mode: str = "mean",
                  noise: float = 2e-3, ref_row: int | None = None) -> None:
    """Initialise selected embedding or language-head rows."""
    if mode == "keep":
        return
    rows_t = torch.tensor(sorted(set(rows)), dtype=torch.long, device=weight.device)
    if mode == "mean":
        base = weight.data[: rows_t.min().item()].mean(dim=0)
        for r in rows_t.tolist():
            src = base if ref_row is None else weight.data[ref_row]
            weight.data[r] = src + noise * torch.randn_like(base)
    elif mode == "normal":
        weight.data[rows_t] = noise * torch.randn(
            (rows_t.numel(), weight.shape[1]), device=weight.device, dtype=weight.dtype
        )
    else:
        raise ValueError(f"unknown init mode {mode}")
