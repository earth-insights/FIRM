"""Two-stage FIRM wrapper around Qwen3-VL.

Stage 2 uses target-isolated placeholder blocks with visual MRoPE positions.
Surgical token rows remain separate trainable parameters and must be synchronized
into the frozen base matrices before Hugging Face generation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_mask import (build_block_diag_cached_mask, build_block_diag_mask,
                             build_per_target_cached_mask, build_per_target_mask)
from .placeholders import PlaceholderProjector
from .position_ids import (build_per_target_position_ids,
                           build_placeholder_position_ids,
                           build_stage2_position_ids)
from .vision_features import (FpreCapture, flatten_to_raster,
                              reconstruct_resized_image, split_pre_merge)


class FIRMModel(nn.Module):
    def __init__(
        self,
        core,
        hidden_size: int,
        codebook,
        tied: bool,
        new_token_ids: list[int],
        seg_id: int,
        mask_id: int,
        image_token_id: int,
        projector: PlaceholderProjector,
        attn_backend: str = "sdpa",
        per_target_forward: str = "auto",
        per_target_budget: int = 4096,
        loss_fp32: bool = True,
        surgical_rows: bool = True,
    ):
        super().__init__()
        self.core = core
        self.hidden_size = hidden_size
        self.codebook = codebook
        self.tied = tied
        self.new_token_ids = list(new_token_ids)
        self.seg_id = seg_id
        self.mask_id = mask_id
        self.image_token_id = image_token_id
        self.projector = projector
        self.attn_backend = attn_backend
        self.per_target_forward = per_target_forward
        self.per_target_budget = per_target_budget
        self.loss_fp32 = loss_fp32
        self.surgical_rows = surgical_rows

        self.loss_cfg = None
        self.loss_weights = {"text": 1.0, "mask": 1.0, "dice": 1.0}

        self.continuous = None
        self.cont_cfg = None
        self._fpre_capture: FpreCapture | None = None
        self.pix_loss_scale: float = 1.0
        # Defaults match Qwen3-VL and are replaced from the processor by the builder.
        self.patch_size = 16
        self.temporal_patch_size = 2
        self.merge_size = 2
        self.image_channels = 3

        self._id2local = {tid: i for i, tid in enumerate(self.new_token_ids)}
        self.seg_local = self._id2local[seg_id]
        self.mask_local = self._id2local[mask_id]
        self.code_locals = torch.tensor(
            [self._id2local[t] for t in codebook.token_ids], dtype=torch.long
        )
        self.register_buffer("code_token_ids", torch.tensor(codebook.token_ids, dtype=torch.long),
                             persistent=False)

        self.new_embed_rows: nn.Parameter | None = None
        self.new_lm_rows: nn.Parameter | None = None

    @property
    def _qwen(self):
        m = self.core
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            return m.base_model.model
        return m

    @property
    def _qmodel(self):
        return self._qwen.model

    @property
    def _text_model(self):
        return self._qmodel.language_model

    @property
    def _embed(self):
        return self._text_model.embed_tokens

    @property
    def _lm_head(self):
        return self._qwen.lm_head

    @property
    def device(self):
        return self._lm_head.weight.device

    @property
    def model_dtype(self):
        return self._lm_head.weight.dtype

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Embed token ids, splicing trainable rows for the new tokens."""
        emb = self._embed(ids)
        if not self.surgical_rows or self.new_embed_rows is None:
            return emb
        out = emb
        for tid, local in self._id2local.items():
            mask = ids == tid
            if mask.any():
                row = self.new_embed_rows[local].to(out.dtype)
                out = out.masked_scatter(mask.unsqueeze(-1).expand_as(out),
                                         row.expand(int(mask.sum()), -1))
        return out

    def e_mask_vec(self) -> torch.Tensor:
        if self.surgical_rows and self.new_embed_rows is not None:
            return self.new_embed_rows[self.mask_local]
        return self._embed.weight[self.mask_id]

    def code_logits_from_hidden(self, H: torch.Tensor) -> torch.Tensor:
        """Project hidden states onto the trainable code-token rows."""
        if self.surgical_rows and self.new_lm_rows is not None:
            rows = self.new_lm_rows[self.code_locals.to(self.new_lm_rows.device)]
            if self.loss_fp32:
                return H.float() @ rows.float().t()
            return H @ rows.to(H.dtype).t()
        rows = self._lm_head.weight[self.code_token_ids.to(self._lm_head.weight.device)]
        return (H.float() @ rows.float().t()) if self.loss_fp32 else (H @ rows.t())

    def text_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Full-vocab logits with new-token columns spliced from trainable rows."""
        logits = self._lm_head(h)
        if self.surgical_rows and self.new_lm_rows is not None:
            new_logits = h.to(self.new_lm_rows.dtype) @ self.new_lm_rows.t()
            ids = torch.tensor(self.new_token_ids, device=logits.device)
            logits = logits.clone()
            logits[..., ids] = new_logits.to(logits.dtype)
        return logits

    def image_features(self, pixel_values, image_grid_thw):
        """Extract connector, deepstack, and optional pre-merge vision features."""
        if self.continuous is not None:
            if self._fpre_capture is None:
                self._fpre_capture = FpreCapture(self._qmodel.visual.merger)
            else:
                self._fpre_capture.pop()
        image_embeds, deepstack = self._qmodel.get_image_features(pixel_values, image_grid_thw)
        merge2 = self._qmodel.visual.spatial_merge_size ** 2
        n1 = (image_grid_thw.prod(-1) // merge2).tolist()
        f_pre = None
        if self.continuous is not None:
            f_pre = split_pre_merge(self._fpre_capture.pop(), image_grid_thw)
        return image_embeds, deepstack, n1, f_pre

    def collect_per_target(self, batch, stage1_out):
        """Gather per-target discrete and optional continuous loss inputs."""
        from ..losses import compute_segmentation_losses  # noqa: F401 (lazy)
        per_target: list[dict] = []
        render_targets: list[dict] = []
        cont = self.continuous is not None
        input_ids = batch["input_ids"].to(self.device)
        bsz = input_ids.shape[0]
        for b in range(bsz):
            seg_pos = batch["seg_positions"][b]
            hist_len = int(batch["seq_lens"][b])
            hist_ids = input_ids[b, :hist_len]
            code_logits_list, hidden_list = self.stage2_sample(b, hist_ids, seg_pos, stage1_out)
            code_planes = batch["code_plane"][b]
            y0s = batch["y0"][b]
            z_b = e4_b = None
            gt_b = batch["gt_masks"][b] if cont else []
            if cont and len(code_logits_list) > 0:
                z_b = stage1_out["h1"][b, seg_pos.to(self.device)]
                e4_b = self.continuous.image_stem(stage1_out["i_rsz"][b])
            for k, lg in enumerate(code_logits_list):
                tgt = code_planes[k].reshape(-1).to(lg.device)
                # Catch codebook or merge geometry mismatches before computing loss.
                assert lg.shape[0] == tgt.numel(), (
                    f"stage-2 N1={lg.shape[0]} != code_plane numel={tgt.numel()} "
                    f"(h1={int(batch['h1'][b])}, w1={int(batch['w1'][b])})"
                )
                assert lg.shape[1] == self.codebook.size, (
                    f"stage-2 classes={lg.shape[1]} != codebook.size={self.codebook.size}"
                )
                per_target.append({
                    "logits": lg, "target": tgt,
                    "y0": y0s[k].to(lg.device),
                    "h1": int(batch["h1"][b]), "w1": int(batch["w1"][b]),
                })
                if cont and k < len(gt_b):
                    render_targets.append({
                        "logits": lg,
                        "h_mask": hidden_list[k],
                        "z": z_b[k],
                        "f_pre_grid": stage1_out["f_pre_grid"][b],
                        "e4": e4_b,
                        "h1": int(batch["h1"][b]), "w1": int(batch["w1"][b]),
                        "gt": gt_b[k],
                    })
        return per_target, render_targets

    def forward(self, batch) -> dict:
        from ..losses import compute_segmentation_losses
        s1 = self.stage1(batch["input_ids"], batch["attention_mask"],
                         batch["pixel_values"], batch["image_grid_thw"])
        text_loss = self.text_ce(s1["h1"], batch["labels"])
        per_target, render_targets = self.collect_per_target(batch, s1)

        lw = self.loss_weights
        zero = text_loss.new_zeros(())
        if len(per_target) == 0:
            total = lw["text"] * text_loss
            return {"text_loss": text_loss, "mask_loss": zero, "dice_loss": zero,
                    "pix_loss": zero, "reg_loss": zero, "total_loss": total, "stats": {}}

        seg = compute_segmentation_losses(per_target, self.codebook, self.loss_cfg)
        total = (lw["text"] * text_loss
                 + lw["mask"] * seg["mask_loss"]
                 + lw["dice"] * seg["dice_loss"])
        out = {
            "text_loss": text_loss,
            "mask_loss": seg["mask_loss"],
            "dice_loss": seg["dice_loss"],
            "pix_loss": zero,
            "reg_loss": zero,
            "total_loss": total,
            "stats": seg["stats"],
        }
        if self.continuous is not None and len(render_targets) > 0:
            pix_loss, reg_loss, pstats = self.compute_continuous_loss(render_targets)
            scale = float(self.pix_loss_scale)
            total = total + scale * (self.cont_cfg.lambda_pix * pix_loss
                                     + self.cont_cfg.lambda_reg * reg_loss)
            out["pix_loss"] = pix_loss
            out["reg_loss"] = reg_loss
            out["total_loss"] = total
            out["stats"].update(pstats)
        return out

    def _resample_gt(self, gt, out_h: int, out_w: int) -> torch.Tensor:
        """Resample a ground-truth mask onto the uniform render grid."""
        g = torch.as_tensor(gt, dtype=torch.float32, device=self.device)[None, None]
        mode = self.cont_cfg.gt_resample
        kw = {} if mode == "area" else {"align_corners": False}
        g = F.interpolate(g, size=(out_h, out_w), mode=mode, **kw)[0, 0]
        return (g > self.cont_cfg.gt_threshold).float()

    def _render_target(self, rt):
        """Prepare one target's renderer context and output geometry."""
        from ..losses.dice_loss import soft_foreground_at_grid
        cr = self.codebook.r
        rr = self.continuous.render_r
        h1, w1 = rt["h1"], rt["w1"]
        hc, wc = cr * h1, cr * w1
        q_att = soft_foreground_at_grid(rt["logits"], self.codebook.bit_table, h1, w1, hc, wc)
        # ViT geometry, rather than either renderer lattice, defines image size.
        h_rsz = self.merge_size * h1 * self.patch_size
        w_rsz = self.merge_size * w1 * self.patch_size
        ctx = self.continuous.prepare(rt["h_mask"], rt["z"], q_att, rt["f_pre_grid"],
                                      rt["e4"], h1, w1, h_rsz, w_rsz)
        u = self.cont_cfg.upsample
        return ctx, u * rr * h1, u * rr * w1

    def compute_continuous_loss(self, render_targets):
        """Compute pixel and residual losses averaged over targets."""
        from ..losses import bce_dice_loss, boundary_weight_map, residual_reg
        c = self.cont_cfg
        pix_terms, reg_terms, bce_log, dice_log = [], [], [], []
        for rt in render_targets:
            ctx, out_h, out_w = self._render_target(rt)
            gt_out = self._resample_gt(rt["gt"], out_h, out_w)
            n = out_h * out_w
            subsample = (self.training and c.train_max_points > 0
                         and n > c.train_max_points)
            if subsample:
                idx = torch.randperm(n, device=gt_out.device)[:c.train_max_points]
                r = self.continuous.render_flat(ctx, out_h, out_w, idx)
                gt_f = gt_out.reshape(-1)[idx]
                weight = None
                if c.boundary_bias:
                    wmap = boundary_weight_map(gt_out, c.boundary_dilate, c.boundary_weight)
                    weight = wmap.reshape(-1)[idx]
                bd = bce_dice_loss(r["logit"], r["prob"], gt_f,
                                   c.pix_bce_weight, c.pix_dice_weight,
                                   c.pix_dice_eps, weight)
            else:
                r = self.continuous.render_grid(ctx, out_h, out_w)
                weight = (boundary_weight_map(gt_out, c.boundary_dilate, c.boundary_weight)
                          if c.boundary_bias else None)
                bd = bce_dice_loss(r["logit"], r["prob"], gt_out,
                                   c.pix_bce_weight, c.pix_dice_weight,
                                   c.pix_dice_eps, weight)
            pix_terms.append(bd["loss"])
            bce_log.append(bd["bce"].detach())
            dice_log.append(bd["dice"].detach())
            # The residual regularizer is undefined without a gate.
            if c.use_gate and c.lambda_reg > 0:
                reg_terms.append(residual_reg(r["residual"], r["gate"]))
        pix_loss = torch.stack(pix_terms).mean()
        reg_loss = (torch.stack(reg_terms).mean() if reg_terms
                    else pix_loss.new_zeros(()))
        stats = {"pix_bce": float(torch.stack(bce_log).mean()),
                 "pix_dice_loss": float(torch.stack(dice_log).mean()),
                 "n_render_targets": len(render_targets)}
        return pix_loss, reg_loss, stats

    @torch.no_grad()
    def render_continuous_masks(self, stage1_out, code_logits_list, hidden_list,
                                seg_positions, h1: int, w1: int):
        """Render continuous foreground-probability maps for all targets."""
        from ..losses.dice_loss import soft_foreground_at_grid
        b = 0
        cr = self.codebook.r
        rr = self.continuous.render_r
        hc, wc = cr * h1, cr * w1
        h_rsz = self.merge_size * h1 * self.patch_size
        w_rsz = self.merge_size * w1 * self.patch_size
        z_all = stage1_out["h1"][b, seg_positions.to(self.device)]
        f_pre_grid = stage1_out["f_pre_grid"][b]
        e4 = self.continuous.image_stem(stage1_out["i_rsz"][b])
        u = self.cont_cfg.upsample
        out_h, out_w = u * rr * h1, u * rr * w1
        maps = []
        for k, lg in enumerate(code_logits_list):
            q_att = soft_foreground_at_grid(lg, self.codebook.bit_table, h1, w1, hc, wc)
            ctx = self.continuous.prepare(hidden_list[k], z_all[k], q_att, f_pre_grid,
                                          e4, h1, w1, h_rsz, w_rsz)
            if self.cont_cfg.infer_render == "boundary":
                base = self.continuous.base_prob_grid(ctx, out_h, out_w)
                band = self.continuous.boundary_band(base, self.cont_cfg.boundary_dilate)
                prob = base.clone()
                idx = band.reshape(-1).nonzero(as_tuple=True)[0]
                if idx.numel() > 0:
                    r = self.continuous.render_flat(ctx, out_h, out_w, idx)
                    prob.reshape(-1)[idx] = r["prob"]
            else:
                prob = self.continuous.render_grid(ctx, out_h, out_w)["prob"]
            maps.append(prob.float().cpu().numpy())
        return maps, (out_h, out_w)

    def stage1(self, input_ids, attention_mask, pixel_values, image_grid_thw,
               use_cache: bool = False):
        """Run Stage 1, optionally retaining history K/V for evaluation reuse."""
        device = self.device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        pixel_values = pixel_values.to(device)
        image_grid_thw = image_grid_thw.to(device)

        image_embeds, deepstack, n1, f_pre = self.image_features(pixel_values, image_grid_thw)
        img_cat = torch.cat(image_embeds, dim=0).to(self.model_dtype)

        inputs_embeds = self.embed_ids(input_ids)
        image_mask, _ = self._qmodel.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, image_features=img_cat
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, img_cat)
        visual_pos_masks = image_mask[..., 0]

        pos1, _ = self._qmodel.get_rope_index(input_ids, image_grid_thw, None, attention_mask)

        out = self._text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=pos1,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=list(deepstack),
            use_cache=use_cache,
        )
        h1 = out.last_hidden_state
        result = {
            "h1": h1,
            "image_embeds": image_embeds,
            "deepstack": list(deepstack),
            "n1": n1,
            "pos1": pos1,
            # Training never retains this evaluation-only cache.
            "past_key_values": out.past_key_values if use_cache else None,
        }
        if self.continuous is not None:
            pv_split = torch.split(pixel_values, image_grid_thw.prod(-1).tolist(), dim=0)
            f_pre_grid, i_rsz = [], []
            for b in range(len(n1)):
                gh, gw = int(image_grid_thw[b, 1]), int(image_grid_thw[b, 2])
                f_pre_grid.append(flatten_to_raster(f_pre[b], gh, gw, self.merge_size))
                i_rsz.append(reconstruct_resized_image(
                    pv_split[b], image_grid_thw[b], self.patch_size,
                    self.temporal_patch_size, self.merge_size, self.image_channels))
            result["f_pre_grid"] = f_pre_grid
            result["i_rsz"] = i_rsz
        return result

    def _slice_deepstack(self, deepstack, b: int, n1_list: list[int]):
        off = sum(n1_list[:b])
        n1 = n1_list[b]
        return [ds[off:off + n1] for ds in deepstack]

    def _history_embeds(self, hist_ids, c_b):
        """Embed history tokens and scatter connector features."""
        hemb = self.embed_ids(hist_ids)
        img_mask = (hist_ids == self.image_token_id)
        if img_mask.any():
            hemb = hemb.masked_scatter(
                img_mask.unsqueeze(-1).expand_as(hemb), c_b.to(hemb.dtype)
            )
        return hemb

    def _decide_per_target(self, num_targets: int, n1: int) -> bool:
        if self.per_target_forward == "always":
            return True
        if self.per_target_forward == "never":
            return False
        return num_targets * n1 > self.per_target_budget

    def stage2_sample(self, b: int, hist_ids, seg_positions, stage1_out):
        """Return code logits and mask-token hidden states for each target."""
        device = self.device
        c_b = stage1_out["image_embeds"][b].to(device)
        n1_list = stage1_out["n1"]
        n1 = n1_list[b]
        hist_len = int(hist_ids.numel())
        K = int(seg_positions.numel())
        if K == 0:
            return [], []

        z_b = stage1_out["h1"][b, seg_positions.to(device)]
        e_mask = self.e_mask_vec()
        deepstack_b = self._slice_deepstack(stage1_out["deepstack"], b, n1_list)
        img_tok_idx = (hist_ids == self.image_token_id).nonzero(as_tuple=True)[0].to(device)
        pos1_b = stage1_out["pos1"][:, b, :]
        hemb = self._history_embeds(hist_ids.to(device), c_b)

        per_target = self._decide_per_target(K, n1)
        if per_target:
            return self._stage2_per_target(
                hemb, z_b, c_b, e_mask, deepstack_b, img_tok_idx, pos1_b, hist_len, n1, K
            )
        return self._stage2_block_diag(
            hemb, z_b, c_b, e_mask, deepstack_b, img_tok_idx, pos1_b, hist_len, n1, K
        )

    def _placeholder_block(self, z_k, c_b, e_mask) -> torch.Tensor:
        return self.projector(z_k, c_b, e_mask).to(self.model_dtype)

    def _run_text_block(self, inputs_embeds, pos, mask4d, vpm, deepstack_b):
        out = self._text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=mask4d,
            position_ids=pos,
            visual_pos_masks=vpm,
            deepstack_visual_embeds=deepstack_b,
            use_cache=False,
        )
        return out.last_hidden_state[0]

    def _stage2_block_diag(self, hemb, z_b, c_b, e_mask, deepstack_b,
                           img_tok_idx, pos1_b, hist_len, n1, K):
        blocks = [self._placeholder_block(z_b[k], c_b, e_mask) for k in range(K)]
        E = torch.cat(blocks, dim=0)
        full = torch.cat([hemb, E], dim=0).unsqueeze(0)
        l2 = hist_len + K * n1
        pos = build_stage2_position_ids(pos1_b, hist_len, img_tok_idx, K).unsqueeze(1)
        mask4d = build_block_diag_mask(hist_len, K, n1, full.dtype, full.device)
        vpm = torch.zeros(1, l2, dtype=torch.bool, device=full.device)
        vpm[0, :hist_len][img_tok_idx] = True
        H = self._run_text_block(full, pos, mask4d, vpm, deepstack_b)
        H_ph = H[hist_len:]
        logits = self.code_logits_from_hidden(H_ph)
        code = [logits[k * n1:(k + 1) * n1] for k in range(K)]
        hidden = [H_ph[k * n1:(k + 1) * n1] for k in range(K)]
        return code, hidden

    def _stage2_per_target(self, hemb, z_b, c_b, e_mask, deepstack_b,
                           img_tok_idx, pos1_b, hist_len, n1, K):
        out, hidden = [], []
        pos = build_per_target_position_ids(pos1_b, hist_len, img_tok_idx).unsqueeze(1)
        mask4d = build_per_target_mask(hist_len, n1, self.model_dtype, self.device)
        l2 = hist_len + n1
        vpm = torch.zeros(1, l2, dtype=torch.bool, device=self.device)
        vpm[0, :hist_len][img_tok_idx] = True
        for k in range(K):
            block = self._placeholder_block(z_b[k], c_b, e_mask)
            full = torch.cat([hemb, block], dim=0).unsqueeze(0)
            H = self._run_text_block(full, pos, mask4d, vpm, deepstack_b)
            H_ph = H[hist_len:]
            out.append(self.code_logits_from_hidden(H_ph))
            hidden.append(H_ph)
        return out, hidden

    # The Stage-2 mask blocks history queries from placeholders, so evaluation may
    # reuse Stage-1 history K/V. The cache must contain exactly the current sample.
    def _run_text_block_cached(self, inputs_embeds, pos, mask4d, cache):
        """Run the placeholder block against the reused history K/V.

        Deepstack is omitted because it applies only to history image tokens and
        was already incorporated when Stage 1 built the cache.
        """
        out = self._text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=mask4d,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
        )
        return out.last_hidden_state[0]

    def stage2_sample_cached(self, b: int, hist_ids, seg_positions, stage1_out):
        """Run Stage 2 in evaluation by reusing the Stage-1 history cache."""
        device = self.device
        cache = stage1_out["past_key_values"]
        assert cache is not None, (
            "stage2_sample_cached requires stage1(..., use_cache=True); got no cache"
        )
        n1 = stage1_out["n1"][b]
        K = int(seg_positions.numel())
        if K == 0:
            return [], []
        c_b = stage1_out["image_embeds"][b].to(device)
        z_b = stage1_out["h1"][b, seg_positions.to(device)]
        e_mask = self.e_mask_vec()
        img_tok_idx = (hist_ids == self.image_token_id).nonzero(as_tuple=True)[0].to(device)
        pos1_b = stage1_out["pos1"][:, b, :]
        hist_len = int(hist_ids.numel())

        if self._decide_per_target(K, n1):
            return self._stage2_per_target_cached(
                z_b, c_b, e_mask, img_tok_idx, pos1_b, hist_len, n1, K, cache
            )
        return self._stage2_block_diag_cached(
            z_b, c_b, e_mask, img_tok_idx, pos1_b, hist_len, n1, K, cache
        )

    def _stage2_block_diag_cached(self, z_b, c_b, e_mask, img_tok_idx, pos1_b,
                                  hist_len, n1, K, cache):
        blocks = [self._placeholder_block(z_b[k], c_b, e_mask) for k in range(K)]
        E = torch.cat(blocks, dim=0).unsqueeze(0)
        pos = build_placeholder_position_ids(pos1_b, img_tok_idx, K).unsqueeze(1)
        mask4d = build_block_diag_cached_mask(hist_len, K, n1, E.dtype, E.device)
        H_ph = self._run_text_block_cached(E, pos, mask4d, cache)
        logits = self.code_logits_from_hidden(H_ph)
        code = [logits[k * n1:(k + 1) * n1] for k in range(K)]
        hidden = [H_ph[k * n1:(k + 1) * n1] for k in range(K)]
        return code, hidden

    def _stage2_per_target_cached(self, z_b, c_b, e_mask, img_tok_idx, pos1_b,
                                  hist_len, n1, K, cache):
        out, hidden = [], []
        pos = build_placeholder_position_ids(pos1_b, img_tok_idx, 1).unsqueeze(1)
        mask4d = build_per_target_cached_mask(hist_len, n1, self.model_dtype, self.device)
        for k in range(K):
            block = self._placeholder_block(z_b[k], c_b, e_mask).unsqueeze(0)
            H_ph = self._run_text_block_cached(block, pos, mask4d, cache)
            out.append(self.code_logits_from_hidden(H_ph))
            hidden.append(H_ph)
            # Remove target K/V so the next isolated target sees history only.
            cache.crop(hist_len)
        return out, hidden

    def text_ce(self, h1, labels) -> torch.Tensor:
        """Compute full-vocabulary CE only for supervised answer positions."""
        labels = labels.to(h1.device)
        if not getattr(self.loss_cfg, "text_ce_supervised_only", True):
            return self._text_ce_dense(h1, labels)
        shift_hidden = h1[:, :-1, :]
        shift_labels = labels[:, 1:]
        supervised = shift_labels != -100
        h_sup = shift_hidden[supervised]
        labels_sup = shift_labels[supervised]
        logits_sup = self.text_logits(h_sup)
        return F.cross_entropy(logits_sup.float(), labels_sup)

    def _text_ce_dense(self, h1, labels) -> torch.Tensor:
        """Compute the dense reference text CE."""
        logits = self.text_logits(h1)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, pixel_values, image_grid_thw, **gen_kwargs):
        self.sync_new_rows_to_base()
        gen_model = self.core if hasattr(self.core, "generate") else self._qwen
        return gen_model.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            pixel_values=pixel_values, image_grid_thw=image_grid_thw, **gen_kwargs,
        )

    @torch.no_grad()
    def sync_new_rows_to_base(self) -> None:
        """Synchronize surgical rows into base weights for generation or saving."""
        if not self.surgical_rows or self.new_embed_rows is None:
            return
        ids = torch.tensor(self.new_token_ids, device=self._embed.weight.device)
        self._embed.weight.data[ids] = self.new_embed_rows.data.to(self._embed.weight.dtype)
        if not self.tied:
            self._lm_head.weight.data[ids.to(self._lm_head.weight.device)] = \
                self.new_lm_rows.data.to(self._lm_head.weight.dtype)

    def trainable_state_dict(self) -> dict:
        from peft import get_peft_model_state_dict
        state = {"projector": self.projector.state_dict()}
        try:
            state["lora"] = get_peft_model_state_dict(self.core)
        except Exception:
            state["lora"] = {}
        if self.new_embed_rows is not None:
            state["new_embed_rows"] = self.new_embed_rows.detach().cpu()
        if self.new_lm_rows is not None and not self.tied:
            state["new_lm_rows"] = self.new_lm_rows.detach().cpu()
        if self.continuous is not None:
            state["continuous"] = {k: v.detach().cpu()
                                   for k, v in self.continuous.state_dict().items()}
            # Persist geometry required to validate renderer weight shapes on load.
            state["continuous_meta"] = {
                "render_lattice_r": int(self.continuous.render_r),
                "codebook_r": int(self.codebook.r),
            }
        # Codebook geometry determines new-token and classifier row shapes.
        state["codebook_meta"] = {
            "codebook_r": int(self.codebook.r),
            "codebook_size": int(self.codebook.size),
            "n_new_tokens": int(len(self.new_token_ids)),
        }
        return state

    def load_trainable_state_dict(self, state: dict) -> None:
        from peft import set_peft_model_state_dict

        from ..utils import peft_compat
        peft_compat.install()

        meta = state.get("codebook_meta")
        if meta is not None and meta.get("codebook_r") is not None:
            ckpt_r = int(meta["codebook_r"])
            if ckpt_r != int(self.codebook.r):
                raise ValueError(
                    f"Checkpoint codebook_r={ckpt_r} but the current config uses "
                    f"codebook_r={self.codebook.r}. The code / new-token rows are "
                    f"shape-incompatible across codebook resolutions -- do not resume a "
                    f"{ckpt_r}x{ckpt_r} run into a {self.codebook.r}x{self.codebook.r} "
                    f"config (start fresh, or partially load only LoRA/projector)."
                )
        if state.get("lora"):
            set_peft_model_state_dict(self.core, state["lora"])
        if "projector" in state:
            self.projector.load_state_dict(state["projector"])
        if self.new_embed_rows is not None and "new_embed_rows" in state:
            self.new_embed_rows.data.copy_(state["new_embed_rows"].to(self.new_embed_rows.device))
        if self.new_lm_rows is not None and not self.tied and "new_lm_rows" in state:
            self.new_lm_rows.data.copy_(state["new_lm_rows"].to(self.new_lm_rows.device))
        if self.continuous is not None and state.get("continuous"):
            # Older checkpoints coupled render and codebook lattices, so their
            # codebook metadata is the compatibility fallback.
            cmeta = state.get("continuous_meta") or {}
            ckpt_rr = cmeta.get("render_lattice_r")
            if ckpt_rr is None and meta is not None:
                ckpt_rr = meta.get("codebook_r")
            if ckpt_rr is not None and int(ckpt_rr) != int(self.continuous.render_r):
                raise ValueError(
                    f"Checkpoint render_lattice_r={int(ckpt_rr)} but the current "
                    f"config uses continuous.render_lattice_r={self.continuous.render_r}. "
                    f"The continuous renderer (semantic unmerger PixelShuffle head, "
                    f"fusion / residual grid) is shape-incompatible across render "
                    f"lattices -- point the config at the matching render_lattice_r "
                    f"(start fresh, or partially load only LoRA/projector)."
                )
            dev = next(self.continuous.parameters()).device
            self.continuous.load_state_dict(
                {k: v.to(dev) for k, v in state["continuous"].items()})
        self.sync_new_rows_to_base()
