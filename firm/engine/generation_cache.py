"""Capture generation state required by cached Stage-2 evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ..models.vision_features import flatten_to_raster, reconstruct_resized_image


GENERATION_CACHE_IMPLEMENTATION = "generation_cache_v1"
STAGE1_REPLAY_IMPLEMENTATION = "stage1_replay_v1"


@dataclass
class CachedPrediction:
    code_logits: list[Any]
    hidden: list[Any]
    stage1: dict[str, Any] | None
    seg_positions: torch.Tensor
    grid_hw: tuple[int, int]
    answer: str
    grid_thw: torch.Tensor


def _cache_sequence_length(cache: Any) -> int:
    if cache is None:
        return 0
    get_seq_length = getattr(cache, "get_seq_length", None)
    if get_seq_length is None:
        raise TypeError(f"generation returned unsupported cache type {type(cache).__name__}")
    try:
        return int(get_seq_length())
    except TypeError:
        return int(get_seq_length(0))


def _drop_output_cache(output: Any) -> None:
    if output is not None and hasattr(output, "past_key_values"):
        output.past_key_values = None


def _extract_history(
    sequences: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_id: int,
) -> tuple[torch.Tensor, int]:
    """Normalize the unpadded batch-one generation history."""
    if sequences.ndim != 2 or sequences.shape[0] != 1:
        raise RuntimeError(f"generation-cache inference requires batch=1; got {sequences.shape}")
    prompt_width = int(input_ids.shape[1])
    real_prompt_len = int(attention_mask[0].sum().item())
    leading_pad = prompt_width - real_prompt_len
    if leading_pad != 0:
        raise RuntimeError(
            "generation-cache inference requires an unpadded batch-one prompt; "
            f"observed {leading_pad} leading pad token(s)"
        )

    history = sequences[0]
    nonpad = (history != pad_id).nonzero(as_tuple=True)[0]
    if nonpad.numel() > 0:
        history = history[: int(nonpad[-1].item()) + 1]
    return history, real_prompt_len


class _GenerationCapture:
    """Scoped hooks for generated ``[SEG]`` and visual states not returned by HF."""

    def __init__(self, model: Any, seg_id: int, capture_f_pre: bool):
        self.model = model
        self.seg_id = int(seg_id)
        self.capture_f_pre = bool(capture_f_pre)
        self.seg_hidden: list[torch.Tensor] = []
        self.vision_tokens: torch.Tensor | None = None
        self.f_pre: torch.Tensor | None = None
        self._pending_language_input: tuple[torch.Tensor | None, int] | None = None
        self._handles: list[Any] = []

    def __enter__(self) -> "_GenerationCapture":
        qmodel = self.model._qmodel
        self._handles = [
            qmodel.register_forward_pre_hook(self._before_qmodel, with_kwargs=True),
            qmodel.register_forward_hook(self._after_qmodel, with_kwargs=True),
            qmodel.visual.register_forward_hook(self._after_visual),
        ]
        if self.capture_f_pre:
            self._handles.append(
                qmodel.visual.merger.register_forward_pre_hook(self._before_merger)
            )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()
        self._pending_language_input = None

        persistent_capture = getattr(self.model, "_fpre_capture", None)
        if persistent_capture is not None:
            persistent_capture.pop()

    def _before_qmodel(self, module, args, kwargs) -> None:
        if self._pending_language_input is not None:
            raise RuntimeError("nested Qwen forward detected during generation capture")
        input_ids = kwargs.get("input_ids")
        if input_ids is not None and (input_ids.ndim != 2 or input_ids.shape[0] != 1):
            raise RuntimeError(f"generation capture requires batch=1; got {input_ids.shape}")
        self._pending_language_input = (
            input_ids,
            _cache_sequence_length(kwargs.get("past_key_values")),
        )

    def _after_qmodel(self, module, args, kwargs, output) -> None:
        pending = self._pending_language_input
        self._pending_language_input = None
        if pending is None:
            raise RuntimeError("Qwen output hook ran without a matching input hook")
        input_ids, past_len = pending
        if past_len == 0:
            return
        if input_ids is None:
            raise RuntimeError("incremental Qwen forward did not expose input_ids")

        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            hidden = output[0]
        if hidden.ndim != 3 or hidden.shape[:2] != input_ids.shape:
            raise RuntimeError(
                "generated-token hidden shape does not match its input ids: "
                f"hidden={tuple(hidden.shape)}, input_ids={tuple(input_ids.shape)}"
            )
        offsets = (input_ids[0] == self.seg_id).nonzero(as_tuple=True)[0]
        if offsets.numel() > 0:
            rows = hidden[0, offsets].detach()
            self.seg_hidden.extend(rows.unbind(0))

    def _after_visual(self, module, args, output) -> None:
        if self.vision_tokens is not None:
            raise RuntimeError("Qwen vision encoder ran more than once during one generation")
        tokens = output[0]
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2:
            raise RuntimeError(f"unexpected Qwen vision output: {type(tokens).__name__}")
        self.vision_tokens = tokens.detach()

    def _before_merger(self, module, args) -> None:
        if self.f_pre is not None:
            raise RuntimeError("Qwen visual merger ran more than once during one generation")
        if not args or not isinstance(args[0], torch.Tensor):
            raise RuntimeError("Qwen visual merger did not receive a tensor input")
        self.f_pre = args[0].detach()


class GenerationCacheInferencer:
    """Generate once, retain history state, then run the cached Stage 2."""

    def __init__(self, evaluator: Any, model: Any, tokenizer: Any):
        self.evaluator = evaluator
        self.model = model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def predict(self, raw_item: dict[str, Any]) -> CachedPrediction:
        ev = self.evaluator
        model = self.model
        device = model.device

        encoded = ev.builder.build_infer_batch([raw_item["image"]], [raw_item["question"]])
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        pixel_values = encoded["pixel_values"].to(device)
        grid = encoded["image_grid_thw"].to(device)

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": ev.cfg.generation.max_new_tokens,
            "do_sample": ev.cfg.generation.do_sample,
            "use_cache": True,
            "cache_implementation": "dynamic",
            "return_dict_in_generate": True,
        }
        if ev.cfg.generation.do_sample:
            generation_kwargs.update(
                temperature=ev.cfg.generation.temperature,
                top_p=ev.cfg.generation.top_p,
            )

        generation_output = None
        stage1 = None
        capture = _GenerationCapture(
            model,
            ev.seg_id,
            capture_f_pre=model.continuous is not None,
        )
        try:
            with capture:
                generation_output = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=grid,
                    **generation_kwargs,
                )
                if not hasattr(generation_output, "sequences"):
                    raise RuntimeError("Qwen generate did not return sequences with cache metadata")

                sequences = generation_output.sequences
                history, answer_start = _extract_history(
                    sequences,
                    input_ids,
                    attention_mask,
                    ev.pad_id,
                )
                answer = self.tokenizer.decode(
                    sequences[0, input_ids.shape[1]:],
                    skip_special_tokens=False,
                )
                seg_positions = (history == ev.seg_id).nonzero(as_tuple=True)[0]
                seg_positions = seg_positions[seg_positions >= answer_start]

                gh = int(grid[0, 1].item())
                gw = int(grid[0, 2].item())
                h1 = gh // ev.merge_r
                w1 = gw // ev.merge_r
                if seg_positions.numel() == 0:
                    if capture.seg_hidden:
                        raise RuntimeError(
                            "captured generated [SEG] states but normalized history has none"
                        )
                    return CachedPrediction(
                        code_logits=[],
                        hidden=[],
                        stage1=None,
                        seg_positions=seg_positions,
                        grid_hw=(h1, w1),
                        answer=answer,
                        grid_thw=grid,
                    )

                cache = generation_output.past_key_values
                cache_len = _cache_sequence_length(cache)
                history_len = int(history.numel())
                if cache_len == history_len - 1:
                    cache = self._complete_last_token(history, cache, cache_len)
                elif cache_len != history_len:
                    raise RuntimeError(
                        "generation cache/history length mismatch: "
                        f"cache={cache_len}, history={history_len}; expected history or history-1"
                    )
                if _cache_sequence_length(cache) != history_len:
                    raise RuntimeError(
                        "generation cache completion did not reach the normalized history length"
                    )

            stage1 = self._build_stage1(
                history=history,
                attention_mask=torch.ones_like(history[None]),
                pixel_values=pixel_values,
                grid=grid,
                seg_positions=seg_positions,
                cache=cache,
                capture=capture,
                grid_hw=(h1, w1),
            )
            code_logits, hidden = model.stage2_sample_cached(
                0,
                history,
                seg_positions,
                stage1,
            )
            return CachedPrediction(
                code_logits=code_logits,
                hidden=hidden,
                stage1=stage1,
                seg_positions=seg_positions,
                grid_hw=(h1, w1),
                answer=answer,
                grid_thw=grid,
            )
        finally:
            if stage1 is not None:
                stage1["past_key_values"] = None
            _drop_output_cache(generation_output)

    def _complete_last_token(self, history: torch.Tensor, cache: Any, cache_len: int) -> Any:
        completion = self.model._qwen(
            input_ids=history[-1:].unsqueeze(0),
            attention_mask=torch.ones_like(history[None]),
            past_key_values=cache,
            cache_position=torch.tensor(
                [cache_len], dtype=torch.long, device=history.device
            ),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        completed_cache = completion.past_key_values
        _drop_output_cache(completion)
        return completed_cache

    def _build_stage1(
        self,
        history: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        grid: torch.Tensor,
        seg_positions: torch.Tensor,
        cache: Any,
        capture: _GenerationCapture,
        grid_hw: tuple[int, int],
    ) -> dict[str, Any]:
        if len(capture.seg_hidden) != int(seg_positions.numel()):
            raise RuntimeError(
                "generated [SEG] hidden-state count mismatch: "
                f"captured={len(capture.seg_hidden)}, history={int(seg_positions.numel())}"
            )
        if capture.vision_tokens is None:
            raise RuntimeError("generation did not expose Qwen connector tokens")

        seg_hidden = torch.stack(capture.seg_hidden, dim=0)
        sparse_h1 = seg_hidden.new_zeros((1, history.numel(), seg_hidden.shape[-1]))
        sparse_h1[0, seg_positions] = seg_hidden

        gh = int(grid[0, 1].item())
        gw = int(grid[0, 2].item())
        n1 = int(grid[0].prod().item()) // (self.model.merge_size ** 2)
        if n1 != grid_hw[0] * grid_hw[1]:
            raise RuntimeError(f"unexpected visual geometry: n1={n1}, grid={grid_hw}")
        if capture.vision_tokens.shape[0] != n1:
            raise RuntimeError(
                "connector-token count mismatch: "
                f"captured={capture.vision_tokens.shape[0]}, expected={n1}"
            )

        position_ids, _ = self.model._qmodel.get_rope_index(
            history[None],
            grid,
            None,
            attention_mask,
        )
        stage1: dict[str, Any] = {
            "h1": sparse_h1,
            "image_embeds": (capture.vision_tokens,),
            "deepstack": [],
            "n1": [n1],
            "pos1": position_ids,
            "past_key_values": cache,
        }

        if self.model.continuous is not None:
            if capture.f_pre is None:
                raise RuntimeError("generation did not expose pre-merge visual features")
            expected_premerge = int(grid[0].prod().item())
            if capture.f_pre.shape[0] != expected_premerge:
                raise RuntimeError(
                    "pre-merge visual-token count mismatch: "
                    f"captured={capture.f_pre.shape[0]}, expected={expected_premerge}"
                )
            stage1["f_pre_grid"] = [
                flatten_to_raster(capture.f_pre, gh, gw, self.model.merge_size)
            ]
            stage1["i_rsz"] = [
                reconstruct_resized_image(
                    pixel_values,
                    grid[0],
                    self.model.patch_size,
                    self.model.temporal_patch_size,
                    self.model.merge_size,
                    self.model.image_channels,
                )
            ]
        return stage1
