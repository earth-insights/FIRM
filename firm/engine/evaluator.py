"""Generation, mask decoding and IoU evaluation."""

from __future__ import annotations

import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .. import constants as C
from ..config import Config
from ..data.builder import build_dataset
from ..data.processor import SequenceBuilder
from ..data.transforms import decode_code_plane_to_mask, resize_mask_to_grid
from ..losses.dice_loss import assemble_soft_foreground
from ..metrics.iou import inter_union
from ..metrics.multimask import MultiMaskEvaluator
from ..utils import dist as D
from .eval_io import PredictionWriter
from .generation_cache import CachedPrediction, GenerationCacheInferencer


def _identity_collate(batch):
    return batch


class Evaluator:
    def __init__(self, model, processor, tokenizer, codebook, cfg: Config, exp_dir: str | None = None):
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.codebook = codebook
        self.cfg = cfg
        self.exp_dir = exp_dir
        self.seg_id = tokenizer.convert_tokens_to_ids(C.SEG_TOKEN)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        # Connector and codebook resolutions are independent.
        self.merge_r = cfg.method.merge_r
        self.codebook_r = codebook.r
        self.builder = SequenceBuilder(processor, tokenizer, cfg.prompts.system,
                                       cfg.data.max_seq_len,
                                       question_template=cfg.prompts.question_template)
        self.decode_table = codebook.decode_table.cpu().numpy()
        self.bit_table = codebook.bit_table.cpu()
        self._cache_inferencer = GenerationCacheInferencer(
            self, self._unwrapped, tokenizer
        )

        self.sam = None
        if cfg.eval.use_sam:
            from .sam_refine import SAMRefiner
            self.sam = SAMRefiner(
                cfg.eval.sam_checkpoint,
                device=str(self._unwrapped.device),
                batch_size=cfg.eval.sam_batch_size,
                sample_points=cfg.eval.sam_sample_points,
                num_points=cfg.eval.sam_num_points,
                refine_iters=cfg.eval.sam_refine_iters,
                seed=cfg.experiment.seed,
            )

        self._soft_threshold = cfg.eval.threshold
        if cfg.eval.mask_upsample in ("bilinear", "continuous") and self._soft_threshold <= 0.0:
            self._soft_threshold = 0.5

    @property
    def _unwrapped(self):
        return self.model.module if hasattr(self.model, "module") else self.model

    def _splits(self, split: str) -> list[str]:
        if self.cfg.data.dataset == "lasers":
            return list(C.LASERS_TEST_SPLITS) if split == "all" else [split]
        if self.cfg.data.dataset == "refer_seg":
            return list(C.REFER_SEG_SPLIT_GROUPS[split])
        if self.cfg.data.dataset == "drseg":
            return ["val", "test"] if split == "all" else [split]
        return [split]

    def _sam_enabled(self, in_training: bool) -> bool:
        if self.sam is None:
            return False
        if in_training and not self.cfg.eval.sam_in_training:
            return False
        return True

    @staticmethod
    def _pbar(total: int, desc: str):
        """Create a main-process progress bar when available."""
        if not D.is_main_process():
            return None
        try:
            from tqdm import tqdm
        except ImportError:
            return None
        return tqdm(total=total, desc=desc, leave=False, dynamic_ncols=True)

    @torch.no_grad()
    def _generate_history(self, raw_items: list[dict]):
        m = self._unwrapped
        device = m.device
        images = [it["image"] for it in raw_items]
        questions = [it["question"] for it in raw_items]
        enc = self.builder.build_infer_batch(images, questions)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        pixel_values = enc["pixel_values"].to(device)
        grid = enc["image_grid_thw"].to(device)

        gen_kwargs = dict(max_new_tokens=self.cfg.generation.max_new_tokens,
                          do_sample=self.cfg.generation.do_sample)
        if self.cfg.generation.do_sample:
            gen_kwargs["temperature"] = self.cfg.generation.temperature
            gen_kwargs["top_p"] = self.cfg.generation.top_p
        gen = m.generate(
            input_ids=input_ids, attention_mask=attn,
            pixel_values=pixel_values, image_grid_thw=grid, **gen_kwargs,
        )
        lp = input_ids.shape[1]
        patches = grid.prod(-1).tolist()
        offsets = [0]
        for p in patches:
            offsets.append(offsets[-1] + int(p))

        results = []
        for b in range(len(raw_items)):
            real_len = int(attn[b].sum())
            n_lead = lp - real_len
            full = gen[b]
            hist = full[n_lead:]
            nonpad = (hist != self.pad_id).nonzero(as_tuple=True)[0]
            if nonpad.numel():
                hist = hist[: nonpad[-1].item() + 1]
            answer = self.tokenizer.decode(full[lp:], skip_special_tokens=False)
            pv_b = pixel_values[offsets[b]:offsets[b + 1]]
            # Only answer-region [SEG] tokens trigger masks.
            results.append((hist, pv_b, grid[b:b + 1], answer, real_len))
        return results

    @torch.no_grad()
    def _predict_logits(self, hist_ids, pixel_values_b, grid_b, answer_start: int = 0):
        """Run the full Stage-1 replay baseline using answer-region triggers."""
        m = self._unwrapped
        seg_positions = (hist_ids == self.seg_id).nonzero(as_tuple=True)[0]
        seg_positions = seg_positions[seg_positions >= answer_start]
        gh, gw = int(grid_b[0, 1].item()), int(grid_b[0, 2].item())
        h1c, w1c = gh // self.merge_r, gw // self.merge_r
        if seg_positions.numel() == 0:
            return [], [], None, seg_positions, (h1c, w1c)
        attn_b = torch.ones_like(hist_ids[None])
        s1 = m.stage1(hist_ids[None], attn_b, pixel_values_b, grid_b)
        code_logits, hidden = m.stage2_sample(0, hist_ids, seg_positions, s1)
        return code_logits, hidden, s1, seg_positions, (h1c, w1c)

    def _prediction_from_replay(
        self,
        hist_ids,
        pixel_values_b,
        grid_b,
        answer,
        answer_start,
    ) -> CachedPrediction:
        code_logits, hidden, stage1, seg_positions, grid_hw = self._predict_logits(
            hist_ids, pixel_values_b, grid_b, answer_start
        )
        return CachedPrediction(
            code_logits=code_logits,
            hidden=hidden,
            stage1=stage1,
            seg_positions=seg_positions,
            grid_hw=grid_hw,
            answer=answer,
            grid_thw=grid_b,
        )

    @torch.no_grad()
    def _predict_raw_item(self, raw_item: dict) -> CachedPrediction:
        """Predict one raw item, using generation-time state capture by default."""
        if self.cfg.eval.reuse_stage1_kv_cache:
            return self._cache_inferencer.predict(raw_item)
        generated = self._generate_history([raw_item])[0]
        return self._prediction_from_replay(*generated)

    def _logits_to_masks(self, pred_ctx, h1, w1, target_shape):
        """Decode target masks at ``target_shape``."""
        th, tw = target_shape
        code_logits = pred_ctx["code_logits"]
        mode = self.cfg.eval.mask_upsample
        if mode == "continuous":
            return self._continuous_masks(pred_ctx, h1, w1, target_shape)
        preds = []
        for lg in code_logits:
            if mode == "nearest":
                plane = lg.argmax(dim=-1).view(h1, w1).cpu().numpy()
                m_h0 = decode_code_plane_to_mask(plane, self.decode_table, self.codebook_r)
                pred = cv2.resize(m_h0.astype(np.uint8), (tw, th),
                                  interpolation=cv2.INTER_NEAREST).astype(np.uint8)
            else:
                p = F.softmax(lg.float(), dim=-1)
                Q = assemble_soft_foreground(p, self.bit_table.to(p.device), h1, w1).cpu().numpy()
                Q_up = cv2.resize(Q.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
                pred = (Q_up > self._soft_threshold).astype(np.uint8)
            preds.append(pred)
        return preds

    def _continuous_masks(self, pred_ctx, h1, w1, target_shape):
        """Render, resize and binarize continuous target masks."""
        th, tw = target_shape
        prob_maps = pred_ctx.get("prob_maps")
        if prob_maps is None:
            m = self._unwrapped
            prob_maps, _ = m.render_continuous_masks(
                pred_ctx["s1"], pred_ctx["code_logits"], pred_ctx["hidden"],
                pred_ctx["seg_positions"], h1, w1)
            pred_ctx["prob_maps"] = prob_maps
        preds = []
        for prob in prob_maps:
            up = cv2.resize(prob.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
            preds.append((up > self._soft_threshold).astype(np.uint8))
        return preds

    @torch.no_grad()
    def evaluate(self, split: str, max_samples: int = 0, logger=None,
                 artifact_subdir: str = "", in_training: bool = False) -> dict:
        """Evaluate model masks and optional SAM refinements over ``split``."""
        from torch.utils.data import DataLoader
        self.model.eval()
        sam_on = self._sam_enabled(in_training)
        results: dict = {}
        # Cached generation requires an unpadded single-sample prompt.
        bs = 1 if self.cfg.eval.reuse_stage1_kv_cache else max(1, self.cfg.eval.batch_size)
        for sub in self._splits(split):
            ds = build_dataset(self.cfg, self.builder, sub, is_train=False, eval_raw=True)
            n = len(ds) if max_samples <= 0 else min(max_samples, len(ds))
            loader = DataLoader(ds, batch_size=bs, shuffle=False,
                                num_workers=min(self.cfg.data.num_workers, 8),
                                collate_fn=_identity_collate)
            meter = MultiMaskEvaluator(self.cfg.eval.metrics)
            group_meters: dict[str, MultiMaskEvaluator] = {}
            writer = self._make_writer(sub, artifact_subdir, sam_on)
            sam_jobs: list | None = [] if sam_on else None

            pbar = self._pbar(n, f"[gen] {sub}")
            done = 0
            for raw_batch in loader:
                if done >= n:
                    break
                if self.cfg.eval.reuse_stage1_kv_cache:
                    predictions = [self._predict_raw_item(it) for it in raw_batch]
                else:
                    generated = self._generate_history(raw_batch)
                    predictions = [
                        self._prediction_from_replay(*item) for item in generated
                    ]
                for it, prediction in zip(raw_batch, predictions):
                    if done >= n:
                        break
                    self._eval_one(
                        it, prediction, meter, group_meters, writer, sam_jobs
                    )
                    done += 1
                    if pbar is not None:
                        pbar.update(1)
            if pbar is not None:
                pbar.close()
            if writer is not None:
                writer.flush_manifest()

            res_sub = meter.results()
            group_res = {g: gm.results() for g, gm in group_meters.items()}
            if sam_on:
                sam_res, sam_group_res = self._run_sam_phase(sub, sam_jobs, writer)
                self._merge_sam(res_sub, sam_res)
                for g, gr in group_res.items():
                    if g in sam_group_res:
                        self._merge_sam(gr, sam_group_res[g])
            if writer is not None:
                writer.close()
            if group_res:
                res_sub["by_group"] = {g: group_res[g] for g in sorted(group_res)}
            results[sub] = res_sub
            if logger is not None:
                self._log_sub(logger, sub, res_sub)
        results["_macro"] = self._macro(results)
        return results

    def _eval_one(self, it, prediction, meter, group_meters, writer, sam_jobs):
        code_logits = prediction.code_logits
        hidden = prediction.hidden
        s1 = prediction.stage1
        seg_positions = prediction.seg_positions
        h1, w1 = prediction.grid_hw
        answer = prediction.answer
        pred_ctx = {"code_logits": code_logits, "hidden": hidden, "s1": s1,
                    "seg_positions": seg_positions}
        orig_h, orig_w = it["orig_size"]
        gts_orig = [g.astype(np.uint8) for g in it["gt_masks"]]
        # Saved and SAM-input masks always use original image resolution.
        preds_orig = self._logits_to_masks(pred_ctx, h1, w1,
                                           (orig_h, orig_w)) if code_logits else []
        group = it.get("group")
        meters = [meter]
        if group is not None:
            gm = group_meters.get(group)
            if gm is None:
                gm = MultiMaskEvaluator(self.cfg.eval.metrics)
                group_meters[group] = gm
            meters.append(gm)
        if self.cfg.eval.iou_space == "original":
            for mt in meters:
                mt.update(preds_orig, gts_orig, (orig_h, orig_w))
        else:
            gh, gw = self.codebook_r * h1, self.codebook_r * w1
            preds_m = self._logits_to_masks(pred_ctx, h1, w1,
                                            (gh, gw)) if code_logits else []
            gts_m = [resize_mask_to_grid(g, gh, gw) for g in gts_orig]
            for mt in meters:
                mt.update(preds_m, gts_m, (gh, gw))

        img_np = np.asarray(it["image"]) if (writer is not None or sam_jobs is not None) else None
        row_idx = stem = None
        if writer is not None:
            per = self._per_sample_iou(preds_orig, gts_orig) if (preds_orig or gts_orig) else None
            row_idx, stem = writer.write(
                it["meta_id"], it["image_name"], preds_orig, gts_orig, answer,
                per_sample_iou=per,
                image_rgb=img_np if self.cfg.eval.save_visualizations else None,
                group=group,
            )
        if sam_jobs is not None:
            sam_jobs.append({
                "image": img_np,
                "preds": preds_orig,
                "gts": gts_orig,
                "orig_size": (orig_h, orig_w),
                "row_idx": row_idx,
                "stem": stem,
                "group": group,
            })

    def _run_sam_phase(self, sub, sam_jobs, writer) -> tuple[dict, dict]:
        sam_meter = MultiMaskEvaluator(self.cfg.eval.metrics)
        sam_group_meters: dict[str, MultiMaskEvaluator] = {}
        # Each predicted mask is refined independently.
        units = []
        unit_map = []
        for ji, job in enumerate(sam_jobs):
            for mi, p in enumerate(job["preds"]):
                units.append((job["image"], p))
                unit_map.append((ji, mi))

        pbar = self._pbar(len(units), f"[sam] {sub}")
        prog = (lambda k: pbar.update(k)) if pbar is not None else None
        refined = self.sam.refine_units(units, progress=prog) if units else []
        if pbar is not None:
            pbar.close()

        sam_preds = [[None] * len(job["preds"]) for job in sam_jobs]
        for (ji, mi), rmask in zip(unit_map, refined):
            sam_preds[ji][mi] = rmask
        for ji, job in enumerate(sam_jobs):
            sps = [m for m in sam_preds[ji] if m is not None]
            sam_meter.update(sps, job["gts"], job["orig_size"])
            group = job.get("group")
            if group is not None:
                gm = sam_group_meters.get(group)
                if gm is None:
                    gm = MultiMaskEvaluator(self.cfg.eval.metrics)
                    sam_group_meters[group] = gm
                gm.update(sps, job["gts"], job["orig_size"])
            if writer is not None and job["row_idx"] is not None:
                iou_sam = self._per_sample_iou(sps, job["gts"]) if (sps or job["gts"]) else None
                writer.write_sam(job["row_idx"], job["stem"], sps, iou_sam)
        return sam_meter.results(), {g: gm.results() for g, gm in sam_group_meters.items()}

    @staticmethod
    def _per_sample_iou(preds, gts) -> float:
        if not gts:
            return 1.0 if not preds else 0.0
        shape = gts[0].shape
        pu = np.zeros(shape, np.uint8)
        gu = np.zeros(shape, np.uint8)
        for p in preds:
            pu |= (cv2.resize(p.astype(np.uint8), (shape[1], shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        for g in gts:
            gu |= (g > 0).astype(np.uint8)
        i, u = inter_union(pu, gu)
        return (i / u) if u > 0 else 1.0

    def _make_writer(self, sub: str, artifact_subdir: str, sam_on: bool):
        if not (self.cfg.eval.save_predictions or self.cfg.eval.save_visualizations):
            return None
        if self.exp_dir is None or not D.is_main_process():
            return None
        out_dir = os.path.join(self.exp_dir, "eval", artifact_subdir, sub)
        os.makedirs(out_dir, exist_ok=True)
        return PredictionWriter(out_dir, self.cfg.eval.save_predictions,
                                self.cfg.eval.save_visualizations, enable_sam=sam_on)

    @staticmethod
    def _merge_sam(res_sub: dict, sam_res: dict) -> None:
        for mname, d in sam_res.items():
            if mname in res_sub:
                res_sub[mname]["gIoU_sam"] = d["gIoU"]
                res_sub[mname]["cIoU_sam"] = d["cIoU"]
                res_sub[mname]["count_sam"] = d["count"]

    @staticmethod
    def _is_metric(v) -> bool:
        return isinstance(v, dict) and "gIoU" in v

    @classmethod
    def _fmt_metrics(cls, d: dict) -> str:
        parts = []
        for mname, m in d.items():
            if not cls._is_metric(m):
                continue
            s = f"{mname} gIoU={m['gIoU']:.4f} cIoU={m['cIoU']:.4f}"
            if "gIoU_sam" in m:
                s += f" | sam gIoU={m['gIoU_sam']:.4f} cIoU={m['cIoU_sam']:.4f}"
            parts.append(s)
        return " ; ".join(parts)

    @classmethod
    def _log_sub(cls, logger, sub: str, res_sub: dict) -> None:
        logger.info(f"[eval:{sub}] " + cls._fmt_metrics(res_sub))
        by_group = res_sub.get("by_group")
        if by_group:
            for g in sorted(by_group):
                logger.info(f"[eval:{sub}/{g}] " + cls._fmt_metrics(by_group[g]))

    @classmethod
    def _macro(cls, results: dict) -> dict:
        subs = [v for k, v in results.items() if not k.startswith("_")]
        if not subs:
            return {}
        macro = {}
        for mname, v in subs[0].items():
            if not cls._is_metric(v):
                continue
            entry = {
                "gIoU": float(np.mean([s[mname]["gIoU"] for s in subs])),
                "cIoU": float(np.mean([s[mname]["cIoU"] for s in subs])),
            }
            if "gIoU_sam" in v:
                entry["gIoU_sam"] = float(np.mean([s[mname].get("gIoU_sam", 0.0) for s in subs]))
                entry["cIoU_sam"] = float(np.mean([s[mname].get("cIoU_sam", 0.0) for s in subs]))
            macro[mname] = entry
        return macro
