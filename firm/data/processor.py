"""Build Qwen3-VL stage-1 sequences; stage-2 ``[MASK]`` embeddings are not tokenized here."""

from __future__ import annotations

import numpy as np
import torch

from .. import constants as C


class SequenceBuilder:
    """Wraps a Qwen3-VL ``AutoProcessor`` + tokenizer to build training samples."""

    def __init__(self, processor, tokenizer, system_prompt: str, max_seq_len: int = 8192,
                 question_template: str | None = None):
        self.processor = processor
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_seq_len = max_seq_len
        self.question_template = question_template or C.QUESTION_TEMPLATE_DEFAULT
        self.seg_id = tokenizer.convert_tokens_to_ids(C.SEG_TOKEN)
        self.image_token_id = C.QWEN_IMAGE_TOKEN_ID
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self._end_suffix = "<|im_end|>\n"

    def _prompt_text(self, question: str) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system",
                             "content": [{"type": "text", "text": self.system_prompt}]})
        messages.append({"role": "user", "content": self._user_content(question)})
        return self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _user_content(self, question: str) -> list[dict]:
        """Interleave the image marker and replace ``<refer>`` without interpreting braces."""
        tmpl = self.question_template or C.QUESTION_TEMPLATE_DEFAULT
        if "<image>" in tmpl:
            before, after = tmpl.split("<image>", 1)
        else:
            before, after = "", tmpl
        before = before.replace("<refer>", question)
        after = after.replace("<refer>", question)
        content: list[dict] = []
        if before:
            content.append({"type": "text", "text": before})
        content.append({"type": "image"})
        if after:
            content.append({"type": "text", "text": after})
        return content

    def _grid_sizes(self, image_grid_thw: torch.Tensor, r: int) -> tuple[int, int, int, int, int]:
        _, gh, gw = [int(v) for v in image_grid_thw[0].tolist()]
        h0, w0 = gh, gw
        h1, w1 = gh // r, gw // r
        return h0, w0, h1, w1, h1 * w1

    def build_train_sample(self, image, question: str, answer: str, r: int = 2) -> dict:
        """Tokenize a sample with labels restricted to the teacher-forced answer span."""
        prompt_text = self._prompt_text(question)
        enc = self.processor(text=[prompt_text], images=[image],
                             return_tensors="pt", padding=False)
        prompt_ids = enc["input_ids"][0]
        pixel_values = enc["pixel_values"]
        image_grid_thw = enc["image_grid_thw"]

        answer_render = answer + self._end_suffix
        answer_ids = torch.tensor(
            self.tokenizer(answer_render, add_special_tokens=False)["input_ids"],
            dtype=torch.long,
        )

        input_ids = torch.cat([prompt_ids, answer_ids], dim=0)
        labels = torch.full_like(input_ids, -100)
        labels[len(prompt_ids):] = answer_ids

        if input_ids.numel() > self.max_seq_len:
            input_ids = input_ids[: self.max_seq_len]
            labels = labels[: self.max_seq_len]

        # Prompt text may contain ``[SEG]``; only supervised answer triggers count.
        is_seg = input_ids == self.seg_id
        answer_region = labels != -100
        seg_positions = (is_seg & answer_region).nonzero(as_tuple=True)[0]
        h0, w0, h1, w1, n1 = self._grid_sizes(image_grid_thw, r)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": torch.ones_like(input_ids),
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw[0],
            "seg_positions": seg_positions,
            "h0": h0, "w0": w0, "h1": h1, "w1": w1, "n1": n1,
        }

    def build_infer_inputs(self, image, question: str) -> dict:
        """Inputs for stage-1 generation at inference (no answer)."""
        prompt_text = self._prompt_text(question)
        enc = self.processor(text=[prompt_text], images=[image],
                             return_tensors="pt", padding=False)
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "pixel_values": enc["pixel_values"],
            "image_grid_thw": enc["image_grid_thw"][0],
        }

    def build_infer_batch(self, images: list, questions: list[str]) -> dict:
        """Build a left-padded generation batch with concatenated variable-size patches."""
        prompts = [self._prompt_text(q) for q in questions]
        old_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            enc = self.processor(text=prompts, images=list(images),
                                 return_tensors="pt", padding=True)
        finally:
            self.tokenizer.padding_side = old_side
        return enc
