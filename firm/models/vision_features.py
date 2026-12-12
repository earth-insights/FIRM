"""Capture pre-merge vision features and reconstruct the resized ViT input."""

from __future__ import annotations

import torch


class FpreCapture:
    """Capture and detach the frozen visual merger's input."""

    def __init__(self, merger_module):
        self._captured: torch.Tensor | None = None
        self._handle = merger_module.register_forward_pre_hook(self._hook)

    def _hook(self, module, args):
        self._captured = args[0].detach()

    def pop(self) -> torch.Tensor | None:
        out = self._captured
        self._captured = None
        return out

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def split_pre_merge(f_pre_flat: torch.Tensor, image_grid_thw: torch.Tensor) -> list[torch.Tensor]:
    """Split pre-merge features by the unmerged per-image token counts."""
    sizes = image_grid_thw.prod(-1).tolist()
    return list(torch.split(f_pre_flat, sizes, dim=0))


def flatten_to_raster(x: torch.Tensor, gh: int, gw: int, merge: int) -> torch.Tensor:
    """Undo the processor's block-major ordering into a raster grid."""
    m = merge
    D = x.shape[-1]
    assert x.shape[0] == gh * gw, f"F_pre rows {x.shape[0]} != gh*gw {gh*gw}"
    assert gh % m == 0 and gw % m == 0, (gh, gw, m)
    return (
        x.view(gh // m, gw // m, m, m, D)
        .permute(0, 2, 1, 3, 4)
        .reshape(gh, gw, D)
    )


def reconstruct_resized_image(
    pixel_values_b: torch.Tensor,
    grid_thw_b: torch.Tensor,
    patch_size: int,
    temporal_patch_size: int,
    merge_size: int,
    channels: int = 3,
) -> torch.Tensor:
    """Invert processor packing to recover the normalized resized image."""
    t, gh, gw = [int(v) for v in grid_thw_b.tolist()]
    ps, tps, m, C = patch_size, temporal_patch_size, merge_size, channels
    perm = [0, 3, 6, 4, 7, 2, 1, 5, 8]
    inv = [perm.index(o) for o in range(9)]
    x = pixel_values_b.view(t, gh // m, gw // m, m, m, C, tps, ps, ps)
    x = x.permute(*inv).contiguous()
    # Image frames are duplicated across the temporal patch dimension.
    img = x.reshape(t, tps, C, gh * ps, gw * ps)[0, 0]
    return img
