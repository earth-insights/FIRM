"""Stage-2 masks with causal history and isolated bidirectional target blocks."""

from __future__ import annotations

import torch


def _neg(dtype: torch.dtype) -> float:
    return torch.finfo(dtype).min


def build_block_diag_mask(
    hist_len: int, num_targets: int, n1: int,
    dtype: torch.dtype, device: torch.device,
) -> torch.Tensor:
    """Build a full mask for history followed by isolated target blocks."""
    neg = _neg(dtype)
    ph = num_targets * n1
    l2 = hist_len + ph
    m = torch.zeros(l2, l2, dtype=dtype, device=device)

    if hist_len > 0:
        tri = torch.triu(torch.ones(hist_len, hist_len, dtype=torch.bool, device=device), diagonal=1)
        m[:hist_len, :hist_len].masked_fill_(tri, neg)
        # Blocking history queries from placeholders keeps stage-1 K/V reusable.
        m[:hist_len, hist_len:] = neg

    if ph > 0:
        block_id = torch.arange(num_targets, device=device).repeat_interleave(n1)
        cross = block_id[:, None] != block_id[None, :]
        m[hist_len:, hist_len:].masked_fill_(cross, neg)
    return m[None, None]


def build_per_target_mask(
    hist_len: int, n1: int, dtype: torch.dtype, device: torch.device,
) -> torch.Tensor:
    """Build a full mask for history and one bidirectional target block."""
    neg = _neg(dtype)
    l2 = hist_len + n1
    m = torch.zeros(l2, l2, dtype=dtype, device=device)
    if hist_len > 0:
        tri = torch.triu(torch.ones(hist_len, hist_len, dtype=torch.bool, device=device), diagonal=1)
        m[:hist_len, :hist_len].masked_fill_(tri, neg)
        m[:hist_len, hist_len:] = neg
    return m[None, None]


# Cached masks contain only placeholder query rows; columns remain ordered as
# [history K/V | placeholder K/V], matching the reused stage-1 cache.


def build_block_diag_cached_mask(
    hist_len: int, num_targets: int, n1: int,
    dtype: torch.dtype, device: torch.device,
) -> torch.Tensor:
    """Build cached placeholder rows while preserving cross-target isolation."""
    neg = _neg(dtype)
    ph = num_targets * n1
    kv = hist_len + ph
    m = torch.zeros(ph, kv, dtype=dtype, device=device)
    if ph > 0:
        block_id = torch.arange(num_targets, device=device).repeat_interleave(n1)
        cross = block_id[:, None] != block_id[None, :]
        m[:, hist_len:].masked_fill_(cross, neg)
    return m[None, None]


def build_per_target_cached_mask(
    hist_len: int, n1: int, dtype: torch.dtype, device: torch.device,
) -> torch.Tensor:
    """Build cached rows for one target, which may read all history tokens."""
    return torch.zeros(n1, hist_len + n1, dtype=dtype, device=device)[None, None]
