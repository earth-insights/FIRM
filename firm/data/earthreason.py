"""EarthReason single-target dataset with nonzero label pixels as foreground."""

from __future__ import annotations

import glob
import json
import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .. import constants as C
from .transforms import build_targets_for_image, resample_image_and_masks


def _list_sorted(folder: str, exts: tuple[str, ...]) -> list[str]:
    files: list[str] = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, f"*{e}")))
    return sorted(files)


class EarthReasonDataset(Dataset):
    def __init__(self, root: str, split: str, builder, tau: float = 0.5, r: int = 2,
                 codebook_r: int = 2, question_sampling: str = "all", eval_question_index: int = 0,
                 skip_empty_answer: bool = True, is_train: bool = True,
                 seg_suffix: str = C.EARTHREASON_SEG_SUFFIX, eval_raw: bool = False,
                 resample_long_side: int | None = None):
        self.root = root
        self.split = split
        self.builder = builder
        self.tau = tau
        self.r = r
        self.codebook_r = codebook_r
        self.is_train = is_train
        self.eval_raw = eval_raw
        self.resample_long_side = resample_long_side
        self.question_sampling = question_sampling
        self.eval_question_index = eval_question_index
        self.seg_suffix = seg_suffix

        img_dir = os.path.join(root, split, "images")
        lbl_dir = os.path.join(root, split, "labels")
        qa_dir = os.path.join(root, split, "QAs")
        images = _list_sorted(img_dir, (".jpg", ".jpeg", ".png"))
        labels = _list_sorted(lbl_dir, (".png",))
        qas = _list_sorted(qa_dir, (".json",))
        assert len(images) == len(labels) == len(qas), (
            f"EarthReason {split}: mismatch images={len(images)} "
            f"labels={len(labels)} qas={len(qas)}"
        )

        self.images, self.labels, self.qas = images, labels, qas
        self.index: list[tuple[int, int]] = []
        for img_idx, qa_path in enumerate(qas):
            with open(qa_path, "r", encoding="utf-8") as f:
                qa = json.load(f)
            answer = qa.get("answer", [])
            if skip_empty_answer and (not answer):
                continue
            questions = qa.get("questions", [])
            n_q = len(questions)
            if n_q == 0:
                continue
            if is_train and question_sampling == "all":
                for q_idx in range(n_q):
                    self.index.append((img_idx, q_idx))
            elif is_train and question_sampling == "random":
                self.index.append((img_idx, -1))  # Sentinel for per-access random sampling.
            else:
                q_idx = min(eval_question_index, n_q - 1)
                self.index.append((img_idx, q_idx))

    def __len__(self) -> int:
        return len(self.index)

    def _make_answer(self, answer_field) -> str:
        if isinstance(answer_field, list):
            text = " ".join(a for a in answer_field if a)
        else:
            text = str(answer_field)
        text = text.strip()
        if not text:
            text = C.EARTHREASON_NO_TARGET
        return text + self.seg_suffix

    def __getitem__(self, i: int) -> dict:
        img_idx, q_idx = self.index[i]
        with open(self.qas[img_idx], "r", encoding="utf-8") as f:
            qa = json.load(f)
        questions = qa["questions"]
        if q_idx == -1:
            q_idx = int(np.random.randint(len(questions)))
        question = questions[q_idx]
        answer = self._make_answer(qa.get("answer", []))

        image = Image.open(self.images[img_idx]).convert("RGB")
        lbl = np.asarray(Image.open(self.labels[img_idx]))
        if lbl.ndim == 3:
            lbl = lbl[..., 0]
        mask = (lbl != 0).astype(np.uint8)
        masks = [mask]
        image, masks = resample_image_and_masks(image, masks, self.resample_long_side)

        if self.eval_raw:
            return {
                "image": image, "question": question, "gt_masks": masks,
                "orig_size": (image.height, image.width),
                "image_name": os.path.basename(self.images[img_idx]),
                "meta_id": os.path.splitext(os.path.basename(self.qas[img_idx]))[0],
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
        sample["meta_id"] = os.path.splitext(os.path.basename(self.qas[img_idx]))[0]
        sample["image_name"] = os.path.basename(self.images[img_idx])
        return sample
