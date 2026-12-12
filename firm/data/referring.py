"""Single-target RefSegRS, RISBench, and RRSIS-D dataset adapters."""

from __future__ import annotations

import json
import os
import pickle

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset

from .. import constants as C
from .transforms import build_targets_for_image, resample_image_and_masks


class _ReferringBase(Dataset):
    """Shared indexing, prompting, and target construction for referring datasets."""

    def __init__(self, root: str, split: str, builder, tau: float = 0.5, r: int = 2,
                 codebook_r: int = 2, is_train: bool = True, repeat: int = 2,
                 question_templates: list[str] | None = None,
                 answer_templates: list[str] | None = None, eval_raw: bool = False,
                 resample_long_side: int | None = None):
        self.root = root
        self.split = split
        self.builder = builder
        self.tau = tau
        self.r = r
        self.codebook_r = codebook_r
        self.is_train = is_train
        self.repeat = max(1, int(repeat))
        self.eval_raw = eval_raw
        self.resample_long_side = resample_long_side
        self.question_templates = list(question_templates or C.REFER_SEG_QUESTION_TEMPLATES)
        self.answer_templates = list(answer_templates or C.REFER_SEG_ANSWER_TEMPLATES)
        entries = self._build_index()
        # Repetition resamples templates without copying entry dictionaries.
        if self.is_train and self.repeat > 1:
            entries = entries * self.repeat
        self.entries = entries

    def _build_index(self) -> list[dict]:
        raise NotImplementedError

    def _load(self, entry: dict):
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.entries)

    def _pick(self, templates: list[str]) -> str:
        # Evaluation always uses template zero for deterministic prompts.
        if self.is_train and len(templates) > 1:
            return templates[int(np.random.randint(len(templates)))]
        return templates[0]

    @staticmethod
    def _binarize(mask: np.ndarray) -> np.ndarray:
        if mask.ndim == 3:                       # RefSegRS masks are 3-channel
            mask = mask[..., 0]
        return (mask != 0).astype(np.uint8)

    def __getitem__(self, i: int) -> dict:
        entry = self.entries[i]
        image, mask = self._load(entry)
        expr = entry["text"]
        question = self._pick(self.question_templates).replace(C.REFER_SEG_PLACEHOLDER, expr)
        answer = (self._pick(self.answer_templates).replace(C.REFER_SEG_PLACEHOLDER, expr)
                  + " " + C.SEG_TOKEN)
        masks = [mask]
        image, masks = resample_image_and_masks(image, masks, self.resample_long_side)

        if self.eval_raw:
            return {
                "image": image, "question": question, "gt_masks": masks,
                "orig_size": (image.height, image.width),
                "image_name": entry["image_name"], "meta_id": entry["meta_id"],
                "answer": answer,
            }

        sample = self.builder.build_train_sample(image, question, answer, r=self.r)
        # Supervision uses the codebook output grid, not the visual-token grid.
        label_h = sample["h1"] * self.codebook_r
        label_w = sample["w1"] * self.codebook_r
        targets = build_targets_for_image(masks, label_h, label_w, self.tau, self.codebook_r)
        sample["y0"] = targets["y0"]
        sample["code_plane"] = targets["code_plane"]
        sample["gt_masks"] = masks
        sample["orig_size"] = (image.height, image.width)
        sample["question"] = question
        sample["answer"] = answer
        sample["meta_id"] = entry["meta_id"]
        sample["image_name"] = entry["image_name"]
        return sample


class RefSegRSDataset(_ReferringBase):
    """RefSegRS: ``output_phrase_{split}.txt`` = ``"<int_id> <phrase>"``."""

    def _build_index(self) -> list[dict]:
        path = os.path.join(self.root, f"output_phrase_{self.split}.txt")
        entries: list[dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split(" ", 1)
                img_id = parts[0]
                phrase = parts[1].strip() if len(parts) > 1 else ""
                entries.append({
                    "text": phrase, "img_id": img_id,
                    "image_name": f"{img_id}.tif", "meta_id": img_id,
                })
        return entries

    def _load(self, entry: dict):
        img_id = entry["img_id"]
        image = Image.open(os.path.join(self.root, "images", f"{img_id}.tif")).convert("RGB")
        lbl = np.asarray(Image.open(os.path.join(self.root, "masks", f"{img_id}.tif")))
        return image, self._binarize(lbl)


class RISBenchDataset(_ReferringBase):
    """RISBench: ``output_phrase_{split}.txt`` = ``"<file.png> <sentence>"``."""

    def _build_index(self) -> list[dict]:
        path = os.path.join(self.root, f"output_phrase_{self.split}.txt")
        entries: list[dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split(" ", 1)
                fname = parts[0]
                sent = parts[1].strip() if len(parts) > 1 else ""
                entries.append({
                    "text": sent, "file": fname,
                    "image_name": fname, "meta_id": os.path.splitext(fname)[0],
                })
        return entries

    def _load(self, entry: dict):
        fname = entry["file"]
        image = Image.open(os.path.join(self.root, "img_rgb", fname)).convert("RGB")
        lbl = np.asarray(Image.open(os.path.join(self.root, "mask", fname)))
        return image, self._binarize(lbl)


class RRSISDataset(_ReferringBase):
    """RRSIS-D: RefCOCO-style refs(unc).p (split field) + COCO-RLE instances.json."""

    def _build_index(self) -> list[dict]:
        ann_dir = os.path.join(self.root, "rrsisd")
        with open(os.path.join(ann_dir, "refs(unc).p"), "rb") as f:
            try:
                refs = pickle.load(f)
            except UnicodeDecodeError:
                f.seek(0)
                refs = pickle.load(f, encoding="latin1")

        entries: list[dict] = []
        for ref in refs:
            if ref.get("split") != self.split:
                continue
            sent = ref["sentences"][0]
            text = (sent.get("sent") or sent.get("raw") or "").strip()
            entries.append({
                "text": text, "file": ref["file_name"], "ann_id": ref["ann_id"],
                "image_name": ref["file_name"], "meta_id": ref.get("ref_id"),
            })

        # Keep only this split's RLE annotations to bound memory use.
        needed = {e["ann_id"] for e in entries}
        with open(os.path.join(ann_dir, "instances.json"), "r", encoding="utf-8") as f:
            inst = json.load(f)
        self._ann_by_id = {a["id"]: a for a in inst["annotations"] if a["id"] in needed}
        return entries

    def _load(self, entry: dict):
        image = Image.open(
            os.path.join(self.root, "images", "rrsisd", "JPEGImages", entry["file"])
        ).convert("RGB")
        ann = self._ann_by_id[entry["ann_id"]]
        seg = ann["segmentation"]
        rle = dict(seg[0] if isinstance(seg, list) else seg)   # [rle] -> rle
        if isinstance(rle.get("counts"), str):
            rle["counts"] = rle["counts"].encode("utf-8")
        m = np.asarray(mask_utils.decode(rle), dtype=np.uint8)
        if m.ndim == 3:                                        # (H, W, n) -> first
            m = m[..., 0]
        if m.shape[:2] != (image.height, image.width):        # safety (COCO size == img)
            m = cv2.resize(m, (image.width, image.height), interpolation=cv2.INTER_NEAREST)
        return image, (m != 0).astype(np.uint8)
