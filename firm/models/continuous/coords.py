"""Coordinate transforms for the continuous renderer's two lattices."""

from __future__ import annotations

import torch


def output_grid_to_resized(
    out_h: int, out_w: int, h_rsz: float, w_rsz: float,
    device, dtype=torch.float32,
):
    """Map output-pixel centers to resized-image coordinates."""
    xs = torch.arange(out_w, device=device, dtype=dtype)
    ys = torch.arange(out_h, device=device, dtype=dtype)
    x_rsz = (xs + 0.5) * (float(w_rsz) / out_w) - 0.5
    y_rsz = (ys + 0.5) * (float(h_rsz) / out_h) - 0.5
    return (
        x_rsz[None, :].expand(out_h, out_w),
        y_rsz[:, None].expand(out_h, out_w),
    )


def patch_frac_coords(x_rsz: torch.Tensor, y_rsz: torch.Tensor, cell_size: float):
    """Convert resized-image coordinates to fractional lattice coordinates."""
    gv = x_rsz / cell_size - 0.5
    gu = y_rsz / cell_size - 0.5
    return gu, gv


def bilinear_neighbors(gu: torch.Tensor, gv: torch.Tensor, hl: int, wl: int):
    """Return four bilinear neighbors, clamping gathers but not weights or offsets."""
    u0 = torch.floor(gu)
    v0 = torch.floor(gv)
    fu = gu - u0
    fv = gv - v0
    out = []
    for a in (0, 1):
        wu = fu if a == 1 else (1.0 - fu)
        ui = u0 + a
        for b in (0, 1):
            wv = fv if b == 1 else (1.0 - fv)
            vi = v0 + b
            out.append({
                "w": wu * wv,
                "u_c": ui.clamp(0, hl - 1).long(),
                "v_c": vi.clamp(0, wl - 1).long(),
                "dv": gv - vi,
                "du": gu - ui,
            })
    return out


def nearest_neighbor(gu: torch.Tensor, gv: torch.Tensor, hl: int, wl: int):
    """Return the nearest lattice neighbor."""
    ui = torch.round(gu)
    vi = torch.round(gv)
    return {
        "w": torch.ones_like(gu),
        "u_c": ui.clamp(0, hl - 1).long(),
        "v_c": vi.clamp(0, wl - 1).long(),
        "dv": gv - vi,
        "du": gu - ui,
    }


def resized_to_normalized_grid(x_rsz: torch.Tensor, y_rsz: torch.Tensor,
                               h_rsz: float, w_rsz: float) -> torch.Tensor:
    """Build an ``align_corners=False`` grid over the resized-image extent."""
    gx = 2.0 * (x_rsz + 0.5) / w_rsz - 1.0
    gy = 2.0 * (y_rsz + 0.5) / h_rsz - 1.0
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    return grid[None, :, None, :]
