"""Construct the Qwen3-VL backbone and FIRM trainable components."""

from __future__ import annotations

import torch
import torch.nn as nn

from .. import constants as C
from ..codebook import build_codebook
from ..config import Config
from .grad_mask import apply_row_grad_mask, init_new_rows
from .firm_model import FIRMModel
from .placeholders import PlaceholderProjector

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _load_processor_and_tokenizer(cfg: Config):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(
        cfg.model.base_model,
        min_pixels=cfg.data.pixels.min_pixels,
        max_pixels=cfg.data.pixels.max_pixels,
        use_fast=True,
    )
    tokenizer = processor.tokenizer
    new_special_tokens = C.make_new_special_tokens(cfg.method.codebook_r)
    added = tokenizer.add_special_tokens(
        {"additional_special_tokens": new_special_tokens},
        replace_additional_special_tokens=False,
    )
    return processor, tokenizer, added


def _device_map(cfg: Config):
    from ..utils import dist as D
    if cfg.gpu.multi_mode == "shard" and len(cfg.gpu.ids) > 1:
        return "balanced"
    local = D.get_local_rank()
    return {"": f"cuda:{local}"} if torch.cuda.is_available() else None


def build_model(cfg: Config):
    """Build the model, processor, tokenizer, and codebook."""
    from transformers import Qwen3VLForConditionalGeneration

    processor, tokenizer, _ = _load_processor_and_tokenizer(cfg)
    torch_dtype = _DTYPES[cfg.model.dtype]

    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model.base_model,
        dtype=torch_dtype,
        attn_implementation=cfg.model.attn_implementation,
        device_map=_device_map(cfg),
        low_cpu_mem_usage=True,
    )
    qwen.config.use_cache = False

    # Resize only when codebook tokens exceed spare vocabulary rows; initialization
    # below owns every new row, so Transformers mean-resizing is unnecessary.
    n_emb = qwen.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > n_emb:
        try:
            qwen.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        except TypeError:  # Older Transformers.
            qwen.resize_token_embeddings(len(tokenizer))
        from ..utils import dist as D
        if D.is_main_process():
            print(f"[build_model] codebook_r={cfg.method.codebook_r}: registered "
                  f"{len(tokenizer) - n_emb} extra tokens beyond the spare vocab rows "
                  f"-> resized embeddings {n_emb} -> {len(tokenizer)}.")

    codebook = build_codebook(tokenizer, cfg.method.codebook_r)
    new_special_tokens = C.make_new_special_tokens(cfg.method.codebook_r)
    new_token_ids = [tokenizer.convert_tokens_to_ids(t) for t in new_special_tokens]
    seg_id = tokenizer.convert_tokens_to_ids(C.SEG_TOKEN)
    mask_id = tokenizer.convert_tokens_to_ids(C.MASK_TOKEN)

    tie = qwen.config.tie_word_embeddings
    if cfg.model.tie_word_embeddings is not None:
        tie = bool(cfg.model.tie_word_embeddings)
    hidden = qwen.config.text_config.hidden_size

    # Guard against a model_scale label that disagrees with the loaded checkpoint.
    _scale_dims = {"2b": 2048, "4b": 2560, "8b": 4096}
    exp_d = _scale_dims.get(cfg.model.model_scale)
    if exp_d is not None and hidden != exp_d:
        raise ValueError(
            f"model_scale={cfg.model.model_scale!r} expects text hidden_size "
            f"{exp_d}, but the loaded model has {hidden}. Check model.base_model "
            f"and model.model_scale agree."
        )

    for p in qwen.parameters():
        p.requires_grad_(False)

    surgical = not cfg.model.trainable.full_unfreeze_embed_lmhead
    core = qwen
    if cfg.model.trainable.lora.enabled:
        from peft import LoraConfig, get_peft_model
        lcfg = cfg.model.trainable.lora
        vlcfg = cfg.model.trainable.vision_lora
        modules_to_save = None
        if not surgical:
            modules_to_save = ["embed_tokens", "lm_head"]
        target = list(lcfg.target_modules)
        rank_pattern: dict = {}
        alpha_pattern: dict = {}
        if vlcfg.enabled:
            # PEFT suffix matching keeps vision ranks separate from LLM projections.
            for t in vlcfg.target_modules:
                if t not in target:
                    target.append(t)
                rank_pattern[t] = vlcfg.r
                alpha_pattern[t] = vlcfg.alpha
        lora_cfg = LoraConfig(
            r=lcfg.r, lora_alpha=lcfg.alpha, lora_dropout=lcfg.dropout,
            target_modules=target, modules_to_save=modules_to_save,
            rank_pattern=rank_pattern, alpha_pattern=alpha_pattern,
            bias="none", task_type="CAUSAL_LM",
        )
        core = get_peft_model(qwen, lora_cfg)

    projector = PlaceholderProjector(
        hidden, init=cfg.model.trainable.wt_wv_init,
        init_noise=cfg.model.trainable.wt_wv_init_noise,
    )
    if not cfg.model.trainable.train_wt_wv:
        for p in projector.parameters():
            p.requires_grad_(False)
    # Match PEFT adapter precision for optimizer stability.
    projector = projector.float()

    model = FIRMModel(
        core=core, hidden_size=hidden, codebook=codebook, tied=tie,
        new_token_ids=new_token_ids, seg_id=seg_id, mask_id=mask_id,
        image_token_id=C.QWEN_IMAGE_TOKEN_ID, projector=projector,
        attn_backend=cfg.attention.backend,
        per_target_forward=cfg.attention.per_target_forward,
        per_target_budget=cfg.attention.per_target_token_budget,
        loss_fp32=cfg.loss.loss_fp32, surgical_rows=surgical,
    )

    _attach_trainable_rows(model, cfg, new_token_ids, tie, surgical)

    if cfg.continuous.enabled:
        from .continuous import ContinuousRenderer
        d_v = qwen.config.vision_config.hidden_size
        ip = processor.image_processor
        # Both values describe Qwen's connector merge, so disagreement invalidates
        # the renderer's coordinate system.
        if cfg.method.merge_r != int(ip.merge_size):
            raise ValueError(
                f"method.merge_r={cfg.method.merge_r} disagrees with the image "
                f"processor's spatial_merge_size={int(ip.merge_size)}. The "
                f"continuous renderer's cell size and the model's h_rsz both encode "
                f"this merge factor and must match."
            )
        renderer = ContinuousRenderer(
            cfg.continuous, hidden, d_v, patch_size=int(ip.patch_size),
            codebook_r=cfg.method.codebook_r, merge_r=int(ip.merge_size),
            render_r=cfg.continuous.render_lattice_r,
        ).float()
        model.continuous = renderer
        model.cont_cfg = cfg.continuous
        # Processor geometry defines pre-merge ordering and image reconstruction.
        model.patch_size = int(ip.patch_size)
        model.temporal_patch_size = int(ip.temporal_patch_size)
        model.merge_size = int(ip.merge_size)
        from ..utils import dist as D
        if D.is_main_process():
            n_new = sum(p.numel() for p in renderer.parameters())
            rr = cfg.continuous.render_lattice_r
            print(f"[build_model] continuous renderer enabled: C={cfg.continuous.channels} "
                  f"d={hidden} d_v={d_v} u={cfg.continuous.upsample} "
                  f"codebook_r={cfg.method.codebook_r} render_lattice_r={rr} "
                  f"(PixelShuffle_{rr} on the {rr}*h1 x {rr}*w1 render lattice; "
                  f"native Q on the {cfg.method.codebook_r}*h1 x {cfg.method.codebook_r}*w1 "
                  f"codebook lattice) -> +{n_new:,} params.")

    _enable_grad_checkpointing(model, cfg)

    model.loss_cfg = cfg.loss
    model.loss_weights = {
        "text": cfg.loss.lambda_text,
        "mask": cfg.loss.lambda_mask,
        "dice": cfg.loss.lambda_dice,
    }

    dev = model.device
    model.projector.to(dev)
    if model.new_embed_rows is not None:
        model.new_embed_rows.data = model.new_embed_rows.data.to(dev)
    if model.new_lm_rows is not None and not tie:
        model.new_lm_rows.data = model.new_lm_rows.data.to(dev)
    if model.continuous is not None:
        model.continuous.to(dev)
    model.codebook.to(dev)
    return model, processor, tokenizer, codebook


def _attach_trainable_rows(model: FIRMModel, cfg: Config,
                           new_token_ids: list[int], tie: bool, surgical: bool):
    embed_w = model._embed.weight
    lm_w = model._lm_head.weight
    init_mode = cfg.model.trainable.init_new_rows
    noise = cfg.model.trainable.init_new_rows_noise
    occupied = C.QWEN_TOKENIZER_OCCUPIED

    if surgical:
        # Snapshot initialized rows as the only trainable embedding parameters.
        with torch.no_grad():
            base_mean = embed_w[:occupied].mean(dim=0)
            rows = torch.stack([
                base_mean + noise * torch.randn_like(base_mean)
                for _ in new_token_ids
            ], dim=0).float()
        model.new_embed_rows = nn.Parameter(rows.clone(),
                                            requires_grad=cfg.model.trainable.train_seg_mask_embed)
        if tie:
            model.new_lm_rows = model.new_embed_rows
        else:
            with torch.no_grad():
                base_mean_lm = lm_w[:occupied].mean(dim=0)
                rows_lm = torch.stack([
                    base_mean_lm + noise * torch.randn_like(base_mean_lm)
                    for _ in new_token_ids
                ], dim=0).float()
            model.new_lm_rows = nn.Parameter(
                rows_lm.clone(),
                requires_grad=(cfg.model.trainable.train_code_head
                               or cfg.model.trainable.train_seg_mask_embed),
            )
        # HF generation reads the base matrices rather than the surgical parameters.
        model.sync_new_rows_to_base()
    else:
        init_new_rows(embed_w, new_token_ids, init_mode, noise)
        model._row_hooks = [apply_row_grad_mask(embed_w, new_token_ids)]
        if not tie:
            init_new_rows(lm_w, new_token_ids, init_mode, noise)
            model._row_hooks.append(apply_row_grad_mask(lm_w, new_token_ids))


def _enable_grad_checkpointing(model: FIRMModel, cfg: Config):
    if not cfg.model.gradient_checkpointing:
        return
    kw = {"use_reentrant": cfg.model.gradient_checkpointing_reentrant}
    try:
        model._qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw)
    except TypeError:
        model._qwen.gradient_checkpointing_enable()
    # Checkpointed blocks still need grad-requiring inputs with frozen embeddings.
    if hasattr(model._qwen, "enable_input_require_grads"):
        model._qwen.enable_input_require_grads()


def count_trainable_params(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
