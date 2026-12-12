"""Joint REFER datasets supporting polygons and compressed, uncompressed, or wrapped RLE."""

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


def _rle_to_bytes(rle: dict) -> dict:
    """Copy an RLE dict, encoding a str ``counts`` to bytes for pycocotools."""
    rle = dict(rle)
    if isinstance(rle.get("counts"), str):
        rle["counts"] = rle["counts"].encode("utf-8")
    return rle


def decode_segmentation(seg, height: int, width: int) -> np.ndarray:
    """Decode supported COCO segmentation forms, unioning multiple components."""
    if isinstance(seg, list):
        if len(seg) == 0:
            return np.zeros((height, width), dtype=np.uint8)
        if isinstance(seg[0], dict):                        # list-wrapped RLE(s)
            m = mask_utils.decode([_rle_to_bytes(r) for r in seg])
        else:                                               # polygon(s)
            rles = mask_utils.frPyObjects(seg, height, width)
            m = mask_utils.decode(mask_utils.merge(rles))
    elif isinstance(seg.get("counts"), list):               # uncompressed RLE dict
        m = mask_utils.decode(mask_utils.frPyObjects(seg, height, width))
    else:                                                   # compressed RLE dict
        m = mask_utils.decode(_rle_to_bytes(seg))
    if m.ndim == 3:                                         # (H, W, n) -> union
        m = m.sum(axis=2)
    return (m > 0).astype(np.uint8)


def _image_path(root: str, dataset: str, file_name: str) -> str:
    """Resolve COCO and refCLEF image names against their distinct layouts."""
    if dataset == "refclef":
        return os.path.join(root, "images", "saiapr_tc-12", file_name)
    return os.path.join(root, "images", "coco_2014", "train2014", file_name)


class ReferSegDataset(Dataset):
    """Joint refCLEF/refCOCO/refCOCO+/refCOCOg referring segmentation (single target)."""

    def __init__(self, root: str, split: str, builder, tau: float = 0.5, r: int = 2,
                 codebook_r: int = 2, is_train: bool = True, repeat: int = 2,
                 eval_raw: bool = False, resample_long_side: int | None = None,
                 question_templates: list[str] | None = None,
                 answer_templates: list[str] | None = None):
        """Load joint training data or one configured evaluation split."""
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
        self.entries = self._build_index()

    def _build_index(self) -> list[dict]:
        if self.split == "train":
            specs = [(ds, sb, "train") for ds, sb in C.REFER_SEG_TRAIN_SPECS]
        else:
            if self.split not in C.REFER_SEG_EVAL_SPLIT_SPECS:
                raise KeyError(
                    f"unknown refer_seg split {self.split!r}; expected 'train' or one "
                    f"of {sorted(C.REFER_SEG_EVAL_SPLIT_SPECS)}"
                )
            specs = [C.REFER_SEG_EVAL_SPLIT_SPECS[self.split]]

        entries: list[dict] = []
        for ds, split_by, split_name in specs:
            entries.extend(self._index_one(ds, split_by, split_name))

        # Repetition resamples templates without copying entry dictionaries.
        if self.is_train and self.repeat > 1:
            entries = entries * self.repeat
        return entries

    def _index_one(self, dataset: str, split_by: str, split_name: str) -> list[dict]:
        ds_dir = os.path.join(self.root, dataset)
        with open(os.path.join(ds_dir, f"refs({split_by}).p"), "rb") as f:
            try:
                refs = pickle.load(f)
            except UnicodeDecodeError:                       # Legacy Python 2 pickle.
                f.seek(0)
                refs = pickle.load(f, encoding="latin1")
        with open(os.path.join(ds_dir, "instances.json"), "r", encoding="utf-8") as f:
            inst = json.load(f)
        ann_by = {a["id"]: a for a in inst["annotations"]}
        img_by = {im["id"]: im for im in inst["images"]}

        # Training follows REFER's image-level selection. This also includes other
        # refCLEF ref splits on train images; refCLEF is never evaluated here.
        if split_name == "train":
            train_img_ids = {r["image_id"] for r in refs if r.get("split") == "train"}
            selected = [r for r in refs if r["image_id"] in train_img_ids]
        else:
            selected = [r for r in refs if r.get("split") == split_name]

        entries: list[dict] = []
        for ref in selected:
            ann = ann_by.get(ref["ann_id"])
            if ann is None:
                continue
            im = img_by[ref["image_id"]]
            shared = {
                "dataset": dataset,
                "image_path": _image_path(self.root, dataset, im["file_name"]),
                "image_name": os.path.basename(im["file_name"]),
                "seg": ann["segmentation"],
                "height": int(im["height"]),
                "width": int(im["width"]),
            }
            for sent in ref["sentences"]:
                text = (sent.get("sent") or sent.get("raw") or "").strip()
                if not text:
                    continue
                entry = dict(shared)
                entry["text"] = text
                entry["meta_id"] = f"{dataset}_{ref.get('ref_id')}_{sent.get('sent_id')}"
                entries.append(entry)
        return entries

    def __len__(self) -> int:
        return len(self.entries)

    def _load(self, entry: dict):
        image = Image.open(entry["image_path"]).convert("RGB")
        mask = decode_segmentation(entry["seg"], entry["height"], entry["width"])
        if mask.shape[:2] != (image.height, image.width):   # safety: COCO size == img
            mask = cv2.resize(mask, (image.width, image.height),
                              interpolation=cv2.INTER_NEAREST)
        return image, (mask != 0).astype(np.uint8)

    def _pick(self, templates: list[str]) -> str:
        # Evaluation always uses template zero for deterministic prompts.
        if self.is_train and len(templates) > 1:
            return templates[int(np.random.randint(len(templates)))]
        return templates[0]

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
