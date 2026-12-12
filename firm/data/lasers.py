"""LaSeRS dataset; the k-th ``[SEG]`` maps to the k-th RLE mask without unioning."""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset

from .transforms import build_targets_for_image, resample_image_and_masks


class LaSeRSDataset(Dataset):
    def __init__(self, root: str, split: str, builder, tau: float = 0.5, r: int = 2,
                 codebook_r: int = 2, holdout_ratio: float = 0.0, holdout_seed: int = 42,
                 holdout_part: str = "train", eval_raw: bool = False,
                 resample_long_side: int | None = None):
        """Load the training split or a configured LaSeRS test subset."""
        self.root = root
        self.split = split
        self.builder = builder
        self.tau = tau
        self.r = r
        self.codebook_r = codebook_r
        self.eval_raw = eval_raw
        self.resample_long_side = resample_long_side
        is_train = split == "train"
        self.image_dir = os.path.join(root, "train" if is_train else "test", "images")
        ann_name = "train_data.json" if is_train else f"{split}.json"
        ann_path = os.path.join(root, "train" if is_train else "test", "annotations", ann_name)
        with open(ann_path, "r", encoding="utf-8") as f:
            self.records = json.load(f)
        if is_train and holdout_ratio > 0.0:
            rng = np.random.RandomState(holdout_seed)
            idx = np.arange(len(self.records))
            rng.shuffle(idx)
            n_hold = int(len(idx) * holdout_ratio)
            keep = idx[n_hold:] if holdout_part == "train" else idx[:n_hold]
            self.records = [self.records[i] for i in sorted(keep.tolist())]

    def __len__(self) -> int:
        return len(self.records)

    def _decode_masks(self, rle_list: list) -> list[np.ndarray]:
        out = []
        for rle in rle_list:
            r = dict(rle)
            if isinstance(r.get("counts"), str):
                r["counts"] = r["counts"].encode("utf-8")
            out.append(np.asarray(mask_utils.decode(r), dtype=np.uint8))
        return out

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i]
        image = Image.open(os.path.join(self.image_dir, rec["image_name"])).convert("RGB")
        question = rec["description"]
        answer = rec["answer"]
        masks = self._decode_masks(rec["mask"])
        image, masks = resample_image_and_masks(image, masks, self.resample_long_side)

        if self.eval_raw:
            return {
                "image": image, "question": question, "gt_masks": masks,
                "orig_size": (image.height, image.width),
                "image_name": rec["image_name"], "meta_id": rec.get("id", i),
                "answer": answer,
            }

        sample = self.builder.build_train_sample(image, question, answer, r=self.r)
        # Labels use the codebook grid; code planes remain on the visual-token grid.
        label_h = sample["h1"] * self.codebook_r
        label_w = sample["w1"] * self.codebook_r
        targets = build_targets_for_image(masks, label_h, label_w, self.tau, self.codebook_r)
        sample["y0"] = targets["y0"]
        sample["code_plane"] = targets["code_plane"]
        sample["gt_masks"] = masks
        sample["orig_size"] = (image.height, image.width)
        sample["question"] = question
        sample["answer"] = answer
        sample["meta_id"] = rec.get("id", i)
        sample["image_name"] = rec["image_name"]
        return sample
