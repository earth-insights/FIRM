"""Build interleaved-MRoPE-compatible Stage-2 position ids."""

from __future__ import annotations

import torch


def build_placeholder_position_ids(
    stage1_pos: torch.Tensor,
    image_token_indices: torch.Tensor,
    num_targets: int,
) -> torch.Tensor:
    """Reuse each visual token's Stage-1 MRoPE id for every target placeholder."""
    img_pos = stage1_pos[:, image_token_indices]
    return img_pos.repeat(1, num_targets)


def build_stage2_position_ids(
    stage1_pos: torch.Tensor,
    hist_len: int,
    image_token_indices: torch.Tensor,
    num_targets: int,
) -> torch.Tensor:
    """Build position ids for history followed by all target blocks."""
    hist_pos = stage1_pos[:, :hist_len]
    if num_targets == 0:
        return hist_pos
    block_pos = build_placeholder_position_ids(stage1_pos, image_token_indices, num_targets)
    return torch.cat([hist_pos, block_pos], dim=1)


def build_per_target_position_ids(
    stage1_pos: torch.Tensor,
    hist_len: int,
    image_token_indices: torch.Tensor,
) -> torch.Tensor:
    """Build position ids for history followed by one target block."""
    hist_pos = stage1_pos[:, :hist_len]
    img_pos = build_placeholder_position_ids(stage1_pos, image_token_indices, 1)
    return torch.cat([hist_pos, img_pos], dim=1)
