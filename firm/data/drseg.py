"""DRSeg single-target polygon dataset with one trailing ``[SEG]`` per answer."""

from __future__ import annotations

import json
import os
import re

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .. import constants as C
from .refer_seg import decode_segmentation
from .transforms import build_targets_for_image, resample_image_and_masks

_SPLIT_DIR = {"train": "DRtrain", "val": "DRval", "test": "DRtest"}

# Answers may span lines; non-greedy matching avoids consuming later tags.
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]*>")


def extract_answer_text(raw: str) -> str:
    """Extract ``<answer>`` content, or strip tags as a fallback, and normalize whitespace."""
    m = _ANSWER_RE.search(raw or "")
    text = m.group(1) if m else _TAG_RE.sub(" ", raw or "")
    return " ".join(text.split())


class DRSegDataset(Dataset):
    """DRSeg drone-view reasoning segmentation (single target, one [SEG])."""

    def __init__(self, root: str, split: str, builder, tau: float = 0.5, r: int = 2,
                 codebook_r: int = 2, is_train: bool = True, eval_raw: bool = False,
                 resample_long_side: int | None = None):
        self.root = root
        self.split = split
        self.builder = builder
        self.tau = tau
        self.r = r
        self.codebook_r = codebook_r
        self.eval_raw = eval_raw
        self.resample_long_side = resample_long_side
        if split not in _SPLIT_DIR:
            raise KeyError(f"DRSeg split must be train|val|test, got {split!r}")
        self.img_dir = os.path.join(root, _SPLIT_DIR[split])
        self.json_path = os.path.join(root, "label", f"DRSeg_{split}.json")
        self.entries = self._build_index()

    def _build_index(self) -> list[dict]:
        with open(self.json_path, "r", encoding="utf-8") as f:
            records = json.load(f)
        drop = C.DRSEG_FILTER_IDS.get(self.split, frozenset())
        entries: list[dict] = []
        for rec in records:
            rid = rec["id"]
            if rid in drop:
                continue
            ann_list = rec.get("ann_list") or []
            questions = rec.get("questions") or []
            answers = rec.get("answers") or []
            if not ann_list or not questions or not answers:
                continue
            seg = ann_list[0].get("segmentation")
            if not seg:
                continue
            reasoning = rec.get("reasoning_types") or []
            answer = extract_answer_text(answers[0])
            if not answer:
                continue
            entries.append({
                "meta_id": rid,
                "image_path": os.path.join(self.img_dir, f"{rid}.jpg"),
                "image_name": f"{rid}.jpg",
                "seg": seg,
                "height": int(rec["height"]),
                "width": int(rec["width"]),
                "question": questions[0],
                "answer": answer + " " + C.SEG_TOKEN,
                "group": reasoning[0] if reasoning else None,
            })
        return entries

    def __len__(self) -> int:
        return len(self.entries)

    def _load(self, entry: dict):
        image = Image.open(entry["image_path"]).convert("RGB")
        mask = decode_segmentation(entry["seg"], entry["height"], entry["width"])
        if mask.shape[:2] != (image.height, image.width):    # safety: polygon coords == img
            mask = cv2.resize(mask, (image.width, image.height),
                              interpolation=cv2.INTER_NEAREST)
        return image, (mask != 0).astype(np.uint8)

    def __getitem__(self, i: int) -> dict:
        entry = self.entries[i]
        image, mask = self._load(entry)
        question = entry["question"]
        answer = entry["answer"]
        masks = [mask]
        image, masks = resample_image_and_masks(image, masks, self.resample_long_side)

        if self.eval_raw:
            return {
                "image": image, "question": question, "gt_masks": masks,
                "orig_size": (image.height, image.width),
                "image_name": entry["image_name"], "meta_id": entry["meta_id"],
                "answer": answer, "group": entry["group"],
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
