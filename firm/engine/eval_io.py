"""Evaluation masks, manifests and visual overlays."""

from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np


class PredictionWriter:
    def __init__(self, out_dir: str, save_preds: bool, save_vis: bool, enable_sam: bool = False):
        self.out_dir = out_dir
        self.save_preds = save_preds
        self.save_vis = save_vis
        self.enable_sam = enable_sam
        self._counter = 0
        self.rows: list[dict] = []
        self.manifest_path = os.path.join(out_dir, "manifest.jsonl")
        if save_preds:
            self.mask_dir = os.path.join(out_dir, "masks")
            os.makedirs(self.mask_dir, exist_ok=True)
            # Keep artifact directories aligned with the rewritten manifest.
            self._clear(self.mask_dir, "*.npz")
            self.mask_sam_dir = os.path.join(out_dir, "masks_sam")
            self._clear(self.mask_sam_dir, "*.npz")
            if enable_sam:
                os.makedirs(self.mask_sam_dir, exist_ok=True)
        if save_vis:
            self.vis_dir = os.path.join(out_dir, "vis")
            os.makedirs(self.vis_dir, exist_ok=True)
            self._clear(self.vis_dir, "*.png")

    @staticmethod
    def _clear(directory: str, pattern: str) -> None:
        for f in glob.glob(os.path.join(directory, pattern)):
            try:
                os.remove(f)
            except OSError:
                pass

    def write(self, sample_id, image_name, preds, gts, answer, per_sample_iou=None,
              image_rgb=None, group=None):
        """Record masks and return their manifest index and artifact stem."""
        idx = self._counter
        self._counter += 1
        id_part = str(sample_id).replace("/", "_")
        stem = f"{idx:06d}_{id_part}"

        mask_file = None
        if self.save_preds and preds:
            mask_file = f"{stem}.npz"
            np.savez_compressed(
                os.path.join(self.mask_dir, mask_file),
                **{f"pred_{i}": p.astype(np.uint8) for i, p in enumerate(preds)},
            )
        row = {
            "idx": idx,
            "id": str(sample_id), "image": image_name,
            "n_pred": len(preds), "n_gt": len(gts),
            "mask_file": mask_file,
            "answer": answer, "iou": per_sample_iou,
        }
        if group is not None:
            row["group"] = group
        if self.enable_sam:
            row["iou_sam"] = None
            row["mask_sam_file"] = None
        self.rows.append(row)

        if self.save_vis and image_rgb is not None:
            self._overlay(stem, image_rgb, preds, gts)
        return idx, stem

    def write_sam(self, row_idx: int, stem: str, sam_preds, iou_sam=None) -> None:
        """Record one sample's stage-2 SAM masks and fold ``iou_sam`` into its row."""
        mask_sam_file = None
        if self.save_preds and sam_preds:
            mask_sam_file = f"{stem}.npz"
            np.savez_compressed(
                os.path.join(self.mask_sam_dir, mask_sam_file),
                **{f"pred_{i}": p.astype(np.uint8) for i, p in enumerate(sam_preds)},
            )
        row = self.rows[row_idx]
        row["iou_sam"] = iou_sam
        row["mask_sam_file"] = mask_sam_file

    def _overlay(self, stem, image_rgb, preds, gts) -> None:
        h, w = image_rgb.shape[:2]
        canvas = image_rgb[:, :, ::-1].copy()
        pred_u = np.zeros((h, w), np.uint8)
        gt_u = np.zeros((h, w), np.uint8)
        for p in preds:
            pu = cv2.resize(p.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            pred_u |= (pu > 0).astype(np.uint8)
        for g in gts:
            gu = cv2.resize(g.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            gt_u |= (gu > 0).astype(np.uint8)
        overlay = canvas.copy()
        overlay[gt_u > 0] = (0, 200, 0)
        overlay[pred_u > 0] = (0, 0, 220)
        blended = cv2.addWeighted(canvas, 0.55, overlay, 0.45, 0)
        cv2.imwrite(os.path.join(self.vis_dir, f"{stem}.png"), blended)

    def flush_manifest(self) -> None:
        """Rewrite the buffered manifest."""
        if not self.save_preds:
            return
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            for row in self.rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self.flush_manifest()
