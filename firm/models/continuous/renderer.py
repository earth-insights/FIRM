"""Codebook-guided continuous mask renderer.

The codebook lattice owns the prior, gate, and base logit; the independent render
lattice owns fused features and residuals. Prior features are detached outside
the optional base-logit gradient path, preventing residual losses from changing
code logits. Renderer parameters and inputs operate in fp32.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import coords as CO
from .modules import FusionMixer, ImageDetailStem, PointMLP, SemanticUnmerger


@dataclass
class TargetContext:
    """Precomputed codebook-prior and render-lattice state for one target."""
    g: torch.Tensor
    logit_q: torch.Tensor
    q_det: torch.Tensor
    q_att: torch.Tensor
    e4: torch.Tensor | None
    hc: int
    wc: int
    hl: int
    wl: int
    h_rsz: float
    w_rsz: float


class ContinuousRenderer(nn.Module):
    def __init__(self, cfg, d: int, d_v: int, patch_size: int = 16,
                 codebook_r: int = 2, merge_r: int = 2, render_r: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.patch_size = patch_size
        self.codebook_r = codebook_r
        self.merge_r = merge_r
        # Defaulting to codebook resolution preserves coupled-render compatibility.
        self.render_r = codebook_r if render_r is None else render_r
        self.cell_size_codebook = merge_r * patch_size / codebook_r
        self.cell_size_render = merge_r * patch_size / self.render_r
        C = cfg.channels
        self.unmerger = SemanticUnmerger(d, C, self.render_r)
        self.fusion = FusionMixer(C, d, d_v, cfg.use_fpre, cfg.mixer_layers)
        self.stem = ImageDetailStem(cfg.stem_channels) if cfg.use_image_stem else None
        e_dim = self.stem.out_channels if self.stem is not None else 0
        self.e_dim = e_dim
        in_dim = C + 2 + 1 + e_dim
        self.point_mlp = PointMLP(in_dim, cfg.point_mlp_hidden)

    def image_stem(self, i_rsz: torch.Tensor | None):
        """Extract optional image-detail features."""
        if self.stem is None or i_rsz is None:
            return None
        p = next(self.stem.parameters())
        return self.stem(i_rsz.to(p.dtype))

    def prepare(self, h_mask, z_k, q_att_grid, f_pre_grid, e4, h1, w1,
                h_rsz, w_rsz) -> TargetContext:
        """Fuse one target while keeping its codebook prior on the native lattice."""
        pdt = next(self.parameters()).dtype
        hc, wc = self.codebook_r * h1, self.codebook_r * w1
        hl, wl = self.render_r * h1, self.render_r * w1
        q_att = q_att_grid.to(torch.float32)
        assert tuple(q_att.shape) == (hc, wc), (
            f"q_att_grid must be the native codebook-lattice map {(hc, wc)} "
            f"(codebook_r*h1 x codebook_r*w1), got {tuple(q_att.shape)}"
        )
        s_k = self.unmerger(h_mask.to(pdt), h1, w1)
        q_det = q_att.detach()
        # Only a detached copy of the prior enters render-lattice fusion.
        q_det_render = self._resize_to_lattice(q_det, hl, wl)
        f_grid = self._align_f_pre(f_pre_grid, hl, wl, pdt)
        g = self.fusion(s_k, f_grid, z_k.to(pdt), q_det_render.to(pdt)).to(torch.float32)
        eps = self.cfg.logit_eps
        q_base = q_att if self.cfg.base_logit_grad else q_det
        logit_q = torch.logit(q_base.clamp(eps, 1.0 - eps))
        return TargetContext(g=g, logit_q=logit_q, q_det=q_det, q_att=q_att, e4=e4,
                             hc=hc, wc=wc, hl=hl, wl=wl,
                             h_rsz=float(h_rsz), w_rsz=float(w_rsz))

    @staticmethod
    def _resize_to_lattice(q: torch.Tensor, hl: int, wl: int) -> torch.Tensor:
        """Resize a map onto the render lattice when needed."""
        if q.shape[0] == hl and q.shape[1] == wl:
            return q
        return F.interpolate(q[None, None], size=(hl, wl), mode="bilinear",
                             align_corners=False)[0, 0]

    def _align_f_pre(self, f_pre_grid, hl: int, wl: int, pdt):
        """Align pre-merge features with the render lattice."""
        if f_pre_grid is None:
            return None
        f_grid = f_pre_grid.to(pdt)
        if f_grid.shape[0] == hl and f_grid.shape[1] == wl:
            return f_grid
        f_grid = F.interpolate(
            f_grid.permute(2, 0, 1).unsqueeze(0), size=(hl, wl),
            mode="bilinear", align_corners=False,
        )[0].permute(1, 2, 0).contiguous()
        return f_grid

    def _sample_e(self, ctx: TargetContext, x_rsz, y_rsz):
        if ctx.e4 is None:
            return None
        grid = CO.resized_to_normalized_grid(x_rsz, y_rsz, ctx.h_rsz, ctx.w_rsz)
        e = F.grid_sample(ctx.e4, grid.to(ctx.e4.dtype), mode="bilinear",
                          align_corners=False, padding_mode="border")
        return e[0, :, :, 0].t().to(torch.float32)

    @staticmethod
    def _interp(map2d, nbs):
        """Interpolate a map from precomputed bilinear neighbors."""
        out = None
        for nb in nbs:
            v = nb["w"] * map2d[nb["u_c"], nb["v_c"]]
            out = v if out is None else out + v
        return out

    def _residual(self, ctx, nbs, q_mlp, e_feat):
        """Predict and blend residuals over render-lattice neighbors."""
        C = ctx.g
        inputs, weights = [], []
        for nb in nbs:
            g_i = C[:, nb["u_c"], nb["v_c"]].t()
            parts = [g_i, nb["dv"].unsqueeze(-1), nb["du"].unsqueeze(-1),
                     q_mlp.unsqueeze(-1)]
            if e_feat is not None:
                parts.append(e_feat)
            inputs.append(torch.cat(parts, dim=-1))
            weights.append(nb["w"])
        a = torch.stack(inputs, dim=0)
        r = self.point_mlp(a)
        w = torch.stack(weights, dim=0)
        return (w * r).sum(dim=0)

    def _codebook_neighbors(self, x_rsz, y_rsz, ctx: TargetContext):
        """Return codebook-lattice neighbors for prior sampling."""
        gu, gv = CO.patch_frac_coords(x_rsz, y_rsz, self.cell_size_codebook)
        return CO.bilinear_neighbors(gu, gv, ctx.hc, ctx.wc)

    def _render_coords(self, ctx: TargetContext, x_rsz, y_rsz) -> dict:
        """Render at flattened resized-image coordinates."""
        nbs_c = self._codebook_neighbors(x_rsz, y_rsz, ctx)
        base = self._interp(ctx.logit_q, nbs_c)
        q_det_tilde = self._interp(ctx.q_det, nbs_c)

        # No-gate mode also returns None so callers can disable its regularizer.
        if self.cfg.use_gate:
            q_gate = q_det_tilde if self.cfg.detach_gate else self._interp(ctx.q_att, nbs_c)
            gate = 4.0 * q_gate * (1.0 - q_gate)
        else:
            gate = None

        q_mlp = q_det_tilde if self.cfg.detach_mlp_q else self._interp(ctx.q_att, nbs_c)

        e_feat = self._sample_e(ctx, x_rsz, y_rsz)

        if self.cfg.use_local_ensemble:
            if self.render_r == self.codebook_r:
                nbs_r = nbs_c
            else:
                gu_r, gv_r = CO.patch_frac_coords(x_rsz, y_rsz, self.cell_size_render)
                nbs_r = CO.bilinear_neighbors(gu_r, gv_r, ctx.hl, ctx.wl)
            residual = self._residual(ctx, nbs_r, q_mlp, e_feat)
        else:
            gu_r, gv_r = CO.patch_frac_coords(x_rsz, y_rsz, self.cell_size_render)
            nn_ = CO.nearest_neighbor(gu_r, gv_r, ctx.hl, ctx.wl)
            residual = self._residual(ctx, [nn_], q_mlp, e_feat)

        logit = (base + gate * residual) if gate is not None else (base + residual)
        return {"prob": torch.sigmoid(logit), "logit": logit, "base": base,
                "residual": residual, "gate": gate, "q_tilde": q_det_tilde}

    def render_grid(self, ctx: TargetContext, out_h: int, out_w: int) -> dict:
        """Render dense two-dimensional output maps."""
        xr, yr = CO.output_grid_to_resized(out_h, out_w, ctx.h_rsz, ctx.w_rsz,
                                           device=ctx.g.device)
        out = self._render_coords(ctx, xr.reshape(-1), yr.reshape(-1))
        return {k: (v.view(out_h, out_w) if v is not None else None)
                for k, v in out.items()}

    def base_prob_grid(self, ctx: TargetContext, out_h: int, out_w: int) -> torch.Tensor:
        """Render the codebook baseline used to locate the boundary band."""
        xr, yr = CO.output_grid_to_resized(out_h, out_w, ctx.h_rsz, ctx.w_rsz,
                                           device=ctx.g.device)
        nbs = self._codebook_neighbors(xr.reshape(-1), yr.reshape(-1), ctx)
        base = self._interp(ctx.logit_q, nbs).view(out_h, out_w)
        return torch.sigmoid(base)

    def render_flat(self, ctx: TargetContext, out_h: int, out_w: int,
                    flat_idx: torch.Tensor) -> dict:
        """Render a subset of flattened output-grid cells."""
        xr, yr = CO.output_grid_to_resized(out_h, out_w, ctx.h_rsz, ctx.w_rsz,
                                           device=ctx.g.device)
        xr = xr.reshape(-1)[flat_idx]
        yr = yr.reshape(-1)[flat_idx]
        return self._render_coords(ctx, xr, yr)

    @staticmethod
    def boundary_band(prob_2d: torch.Tensor, dilate: int) -> torch.Tensor:
        """Return a dilated morphological boundary band."""
        b = (prob_2d > 0.5).float()[None, None]
        k = 3
        dil = F.max_pool2d(b, k, stride=1, padding=k // 2)
        ero = -F.max_pool2d(-b, k, stride=1, padding=k // 2)
        edge = (dil - ero) > 0
        if dilate > 0:
            ks = 2 * dilate + 1
            edge = F.max_pool2d(edge.float(), ks, stride=1, padding=dilate) > 0
        return edge[0, 0]
