"""Project target identity and connector features into placeholder embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn


class PlaceholderProjector(nn.Module):
    def __init__(self, hidden_size: int, init: str = "near_identity", init_noise: float = 1e-3):
        super().__init__()
        self.hidden_size = hidden_size
        self.w_t = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self._init_weights(init, init_noise)

    def _init_weights(self, init: str, noise: float) -> None:
        with torch.no_grad():
            if init in ("identity", "near_identity"):
                eye = torch.eye(self.hidden_size)
                self.w_t.weight.copy_(eye)
                self.w_v.weight.copy_(eye)
                if init == "near_identity":
                    self.w_t.weight.add_(noise * torch.randn_like(self.w_t.weight))
                    self.w_v.weight.add_(noise * torch.randn_like(self.w_v.weight))
            elif init == "random":
                nn.init.normal_(self.w_t.weight, std=0.02)
                nn.init.normal_(self.w_v.weight, std=0.02)
            else:
                raise ValueError(f"unknown init {init}")

    def forward(self, z_k: torch.Tensor, c: torch.Tensor, e_mask: torch.Tensor) -> torch.Tensor:
        """Build one target's placeholder block."""
        # The projector stays fp32 even when the backbone uses bf16.
        wdtype = self.w_t.weight.dtype
        tz = self.w_t(z_k.to(wdtype))
        vc = self.w_v(c.to(wdtype))
        return e_mask.to(wdtype)[None, :] + tz[None, :] + vc
