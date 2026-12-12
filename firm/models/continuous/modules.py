"""Learnable components of the continuous mask renderer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(c: int, target: int = 32) -> int:
    g = min(target, c)
    while c % g != 0:
        g -= 1
    return g


class SemanticUnmerger(nn.Module):
    """Lift mask-token states onto the render lattice with PixelShuffle."""

    def __init__(self, d: int, channels: int, r: int = 2):
        super().__init__()
        self.channels = channels
        self.r = r
        self.w_u = nn.Linear(d, r * r * channels)

    def forward(self, h_mask: torch.Tensor, h1: int, w1: int) -> torch.Tensor:
        r = self.r
        x = self.w_u(h_mask)
        x = x.view(1, h1, w1, r * r * self.channels).permute(0, 3, 1, 2)
        x = F.pixel_shuffle(x, r)
        return x[0]


class _MixerBlock(nn.Module):
    """Residual mixer initialized as the identity."""

    def __init__(self, c: int):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.pw = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        y = self.pw(F.gelu(self.dw(y)))
        return x + y


class FusionMixer(nn.Module):
    """Fuse aligned semantic, visual, target, and prior features."""

    def __init__(self, channels: int, d: int, d_v: int, use_fpre: bool, mixer_layers: int):
        super().__init__()
        self.channels = channels
        self.use_fpre = use_fpre
        self.w_s = nn.Linear(channels, channels)
        self.w_z = nn.Linear(d, channels)
        self.w_q = nn.Linear(1, channels)
        self.w_f = nn.Linear(d_v, channels) if use_fpre else None
        self.blocks = nn.ModuleList([_MixerBlock(channels) for _ in range(mixer_layers)])
        # Preserve the semantic path at initialization.
        with torch.no_grad():
            self.w_s.weight.copy_(torch.eye(channels))
            self.w_s.bias.zero_()

    def forward(self, s_k: torch.Tensor, f_pre_grid, z_k: torch.Tensor,
                q_k: torch.Tensor) -> torch.Tensor:
        g = self.w_s(s_k.permute(1, 2, 0))
        if self.use_fpre and f_pre_grid is not None:
            g = g + self.w_f(f_pre_grid)
        g = g + self.w_z(z_k)[None, None, :]
        g = g + self.w_q(q_k.unsqueeze(-1))
        g = g.permute(2, 0, 1).unsqueeze(0)
        for blk in self.blocks:
            g = blk(g)
        return g[0]


class ImageDetailStem(nn.Module):
    """Extract sub-patch detail from the resized RGB input."""

    def __init__(self, channels):
        super().__init__()
        layers = []
        c_in = 3
        for c in channels:
            layers += [
                nn.Conv2d(c_in, c, 3, stride=2, padding=1),
                nn.GroupNorm(_num_groups(c), c),
                nn.GELU(),
            ]
            c_in = c
        self.net = nn.Sequential(*layers)
        self.out_channels = c_in

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if img.dim() == 3:
            img = img[None]
        return self.net(img)


class PointMLP(nn.Module):
    """Predict a residual logit from local point features."""

    def __init__(self, in_dim: int, hidden):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, 1)
        # Start from the codebook baseline.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(a)).squeeze(-1)
