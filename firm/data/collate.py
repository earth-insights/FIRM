"""Collate variable-length sequences and per-target segmentation data."""

from __future__ import annotations

import torch


class Collator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, samples: list[dict]) -> dict:
        bsz = len(samples)
        max_len = max(int(s["input_ids"].numel()) for s in samples)

        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for b, s in enumerate(samples):
            n = int(s["input_ids"].numel())
            input_ids[b, :n] = s["input_ids"]
            attention_mask[b, :n] = s["attention_mask"]
            labels[b, :n] = s["labels"]

        pixel_values = torch.cat([s["pixel_values"] for s in samples], dim=0)
        image_grid_thw = torch.stack([s["image_grid_thw"] for s in samples], dim=0)

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "seq_lens": torch.tensor([int(s["input_ids"].numel()) for s in samples]),
            "seg_positions": [s["seg_positions"] for s in samples],
            "code_plane": [[torch.as_tensor(c, dtype=torch.long) for c in s["code_plane"]]
                           for s in samples],
            "y0": [[torch.as_tensor(y, dtype=torch.float32) for y in s["y0"]]
                   for s in samples],
            "gt_masks": [s.get("gt_masks", []) for s in samples],
            "h0": [s["h0"] for s in samples],
            "w0": [s["w0"] for s in samples],
            "h1": [s["h1"] for s in samples],
            "w1": [s["w1"] for s in samples],
            "n1": [s["n1"] for s in samples],
            "orig_size": [s.get("orig_size") for s in samples],
            "image_name": [s.get("image_name") for s in samples],
            "meta_id": [s.get("meta_id") for s in samples],
            "question": [s.get("question") for s in samples],
            "answer": [s.get("answer") for s in samples],
        }
        return batch
