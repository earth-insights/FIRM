"""Configuration schema and YAML loader."""

from __future__ import annotations

import math
import os
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

import yaml

@dataclass
class ExperimentCfg:
    name: str = "firm"
    output_root: str = "outputs"
    seed: int = 42
    resume_from: str = ""
    timestamp_dir: bool = True


@dataclass
class LoraCfg:
    enabled: bool = True
    r: int = 64
    alpha: int = 128
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )


@dataclass
class VisionLoraCfg:
    enabled: bool = False
    r: int = 32
    alpha: int = 64
    # PEFT exposes one dropout value for both LoRA groups.
    target_modules: list[str] = field(default_factory=lambda: ["qkv", "proj"])


@dataclass
class TrainableCfg:
    lora: LoraCfg = field(default_factory=LoraCfg)
    vision_lora: VisionLoraCfg = field(default_factory=VisionLoraCfg)
    train_wt_wv: bool = True
    wt_wv_init: str = "near_identity"
    wt_wv_init_noise: float = 1e-3
    train_code_head: bool = True
    train_seg_mask_embed: bool = True
    init_new_rows: str = "mean"
    init_new_rows_noise: float = 2e-3
    full_unfreeze_embed_lmhead: bool = False
    embed_lmhead_lr_scale: float = 0.1


@dataclass
class ModelCfg:
    base_model: str = "models/Qwen3-VL-4B-Instruct"
    model_scale: str = "4b"
    attn_implementation: str = "sdpa"
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = True
    gradient_checkpointing_reentrant: bool = False
    tie_word_embeddings: Any = None
    trainable: TrainableCfg = field(default_factory=TrainableCfg)


@dataclass
class CropPadCfg:
    max_pixels: int = 1048576
    min_pixels: int = 262144


@dataclass
class DataCfg:
    dataset: str = "lasers"
    lasers_root: str = "data/LaSeRS"
    earthreason_root: str = "data/EarthReason"
    drseg_root: str = "data/DRSeg"
    refsegrs_root: str = "data/RefSegRS"
    risbench_root: str = "data/RISBench_dataset"
    rrsis_root: str = "data/RRSIS-D/rrsis/RRSIS-D"
    refer_seg_root: str = "data/refer_seg"
    refer_seg_repeat: int = 2
    referring_repeat: int = 2
    resample_long_side: Any = None
    pixels: CropPadCfg = field(default_factory=CropPadCfg)
    num_workers: int = 16
    max_seq_len: int = 8192
    question_sampling: str = "all"
    eval_question_index: int = 0
    skip_empty_answer: bool = True
    lasers_holdout_ratio: float = 0.0
    holdout_seed: int = 42


@dataclass
class MethodCfg:
    # Connector merging and codebook output resolution are independent.
    merge_r: int = 2
    codebook_r: int = 2
    tau: float = 0.5


@dataclass
class ContinuousCfg:
    """Codebook-guided continuous mask renderer configuration."""
    enabled: bool = True
    # This lattice is independent of ``method.codebook_r``.
    render_lattice_r: int = 2
    channels: int = 256
    mixer_layers: int = 2
    stem_channels: list[int] = field(default_factory=lambda: [32, 64])
    point_mlp_hidden: list[int] = field(default_factory=lambda: [256, 128])
    upsample: int = 4
    use_image_stem: bool = True
    use_fpre: bool = True
    use_local_ensemble: bool = True
    # Disabling the gate also disables its residual regularizer.
    use_gate: bool = False
    detach_gate: bool = True
    detach_mlp_q: bool = True
    base_logit_grad: bool = True
    logit_eps: float = 1.0e-4
    lambda_pix: float = 1.0
    pix_bce_weight: float = 1.0
    pix_dice_weight: float = 1.0
    pix_dice_eps: float = 1.0
    pix_warmup_ratio: float = 0.1
    gt_resample: str = "area"
    gt_threshold: float = 0.5
    lambda_reg: float = 0.05
    boundary_bias: bool = False
    boundary_dilate: int = 5
    boundary_weight: float = 3.0
    train_max_points: int = 0
    infer_render: str = "full"


@dataclass
class AttentionCfg:
    backend: str = "sdpa"
    # Per-target forwarding keeps memory linear in the number of targets.
    per_target_forward: str = "auto"
    per_target_token_budget: int = 4096


@dataclass
class ClassWeightCfg:
    mode: str = "weight"
    background_weight: float = 0.1
    foreground_weight: float = 1.0
    focal_gamma: float = 2.0


@dataclass
class LossCfg:
    lambda_text: float = 1.0
    lambda_mask: float = 1.0
    lambda_ce: float = 1.0
    lambda_hamming: float = 1.0
    lambda_dice: float = 1.0
    dice_eps: float = 1.0
    class_weight: ClassWeightCfg = field(default_factory=ClassWeightCfg)
    loss_fp32: bool = True
    # Gathering supervised rows is equivalent to dense CE with ignored labels.
    text_ce_supervised_only: bool = True


@dataclass
class OptimCfg:
    lr: float = 2.0e-4
    weight_decay: float = 0.0
    betas: list[float] = field(default_factory=lambda: [0.9, 0.95])
    eps: float = 1.0e-8
    warmup_ratio: float = 0.03
    scheduler: str = "cosine"
    min_lr: float = 2.0e-6
    max_steps: int = 5000
    batch_size: int = 4
    grad_accum_steps: int = 8
    grad_clip: float = 1.0


@dataclass
class GenerationCfg:
    max_new_tokens: int = 1024
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0


@dataclass
class GpuCfg:
    ids: Any = field(default_factory=lambda: [0])
    multi_mode: str = "ddp"


@dataclass
class LoggingCfg:
    log_interval: int = 10
    tensorboard: bool = True
    wandb: bool = False
    wandb_project: str = "firm"


@dataclass
class CheckpointCfg:
    save_interval: int = 500
    keep_last: int = 10


@dataclass
class EvalCfg:
    interval: int = 500
    max_samples: int = 0
    batch_size: int = 1
    split: str = "all"
    threshold: float = 0.0
    iou_space: str = "model_input"
    metrics: list[str] = field(
        default_factory=lambda: ["merge", "ordered", "hungarian"]
    )
    mask_upsample: str = "continuous"
    save_predictions: bool = False
    save_visualizations: bool = False
    # Retain generation KV, answer [SEG] states and visual features for Stage 2.
    reuse_stage1_kv_cache: bool = True
    # Standalone evaluation may merge and unload the active adapter.
    merge_lora_for_inference: bool = True
    use_sam: bool = False
    sam_checkpoint: str = ""
    sam_batch_size: int = 48
    sam_sample_points: bool = True
    sam_num_points: int = 10
    sam_refine_iters: int = 3
    sam_in_training: bool = True


@dataclass
class PromptsCfg:
    system: str = ""
    earthreason_seg_suffix: str = ""
    question_template: str = ""


@dataclass
class Config:
    experiment: ExperimentCfg = field(default_factory=ExperimentCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    method: MethodCfg = field(default_factory=MethodCfg)
    continuous: ContinuousCfg = field(default_factory=ContinuousCfg)
    attention: AttentionCfg = field(default_factory=AttentionCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    generation: GenerationCfg = field(default_factory=GenerationCfg)
    gpu: GpuCfg = field(default_factory=GpuCfg)
    logging: LoggingCfg = field(default_factory=LoggingCfg)
    checkpoint: CheckpointCfg = field(default_factory=CheckpointCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    prompts: PromptsCfg = field(default_factory=PromptsCfg)


def _merge_dicts(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge_dicts(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml_with_base(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    base_ref = raw.pop("_base_", None)
    if base_ref is None:
        return raw
    base_path = base_ref if os.path.isabs(base_ref) else os.path.join(
        os.path.dirname(os.path.abspath(path)), base_ref
    )
    base = _load_yaml_with_base(base_path)
    return _merge_dicts(base, raw)


def _build_dataclass(cls, data: dict):
    if not is_dataclass(cls):
        return data
    field_map = {f.name: f for f in fields(cls)}
    # Resolve postponed annotations before detecting nested dataclasses.
    hints = typing.get_type_hints(cls)
    unknown = set(data) - set(field_map)
    if unknown:
        raise KeyError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name in field_map:
        if name not in data:
            continue
        value = data[name]
        ftype = hints.get(name)
        if is_dataclass(ftype) and isinstance(value, dict):
            kwargs[name] = _build_dataclass(ftype, value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def parse_resample_long_side(value: Any) -> int | None:
    """Normalize a positive integer resample size or return ``None``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        return int(value) if value.is_integer() and value > 0 else None
    if isinstance(value, str):
        s = value.strip()
        if s.isdigit() and int(s) > 0:
            return int(s)
    return None


def parse_gpu_ids(value: Any) -> list[int]:
    """Accept ``[5]``, ``(5, 6)``, ``"5,6"``, ``5`` -> list[int]."""
    if value is None:
        return [0]
    if isinstance(value, int):
        return [value]
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace("(", "").replace(")", "").split(",")]
        return [int(p) for p in parts if p != ""]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    raise ValueError(f"Cannot parse gpu ids from {value!r}")


def _fill_defaults_from_constants(cfg: Config) -> None:
    from . import constants as C
    if not cfg.prompts.system:
        if cfg.data.dataset in ("refsegrs", "risbench", "rrsis"):
            cfg.prompts.system = C.REFERRING_SYSTEM_PROMPT
        elif cfg.data.dataset == "refer_seg":
            cfg.prompts.system = C.REFER_SEG_SYSTEM_PROMPT
        elif cfg.data.dataset == "drseg":
            cfg.prompts.system = C.DRSEG_SYSTEM_PROMPT
        else:
            cfg.prompts.system = C.SYSTEM_PROMPT
    if not cfg.prompts.earthreason_seg_suffix:
        cfg.prompts.earthreason_seg_suffix = C.EARTHREASON_SEG_SUFFIX
    if not cfg.prompts.question_template:
        if cfg.data.dataset in ("earthreason", "drseg"):
            cfg.prompts.question_template = C.EARTHREASON_QUESTION_TEMPLATE
        else:
            cfg.prompts.question_template = C.QUESTION_TEMPLATE_DEFAULT


def _validate(cfg: Config) -> None:
    assert cfg.data.dataset in (
        "lasers", "earthreason", "drseg", "refsegrs", "risbench", "rrsis", "refer_seg"
    ), cfg.data.dataset
    assert cfg.model.attn_implementation in ("sdpa", "eager"), (
        "Stage-2 uses a custom 4D additive mask; flash_attention_2/3 cannot "
        "express it. Use sdpa or eager."
    )
    assert cfg.attention.backend in ("sdpa", "flex_attention"), cfg.attention.backend
    assert cfg.gpu.multi_mode in ("ddp", "shard"), cfg.gpu.multi_mode
    assert cfg.method.merge_r == 2, "Only r=2 is implemented (Qwen3-VL merge=2)."
    assert cfg.method.codebook_r in (1, 2, 3), (
        f"method.codebook_r must be 1, 2 or 3, got {cfg.method.codebook_r}. The "
        "codebook output resolution is independent of the connector merge_r."
    )
    assert cfg.loss.class_weight.mode in ("weight", "focal", "none")
    loss_weights = (
        cfg.loss.lambda_text,
        cfg.loss.lambda_mask,
        cfg.loss.lambda_ce,
        cfg.loss.lambda_hamming,
        cfg.loss.lambda_dice,
    )
    assert all(math.isfinite(weight) and weight >= 0.0 for weight in loss_weights), (
        "loss weights must be finite and non-negative: "
        f"text={cfg.loss.lambda_text}, mask={cfg.loss.lambda_mask}, "
        f"ce={cfg.loss.lambda_ce}, hamming={cfg.loss.lambda_hamming}, "
        f"dice={cfg.loss.lambda_dice}"
    )
    assert cfg.model.model_scale in ("2b", "4b", "8b"), cfg.model.model_scale
    for m in cfg.eval.metrics:
        assert m in ("merge", "ordered", "hungarian"), f"bad eval metric {m}"
    assert cfg.eval.mask_upsample in ("nearest", "bilinear", "continuous"), (
        cfg.eval.mask_upsample
    )
    assert type(cfg.eval.reuse_stage1_kv_cache) is bool
    assert type(cfg.eval.merge_lora_for_inference) is bool
    c = cfg.continuous
    if c.enabled:
        assert c.render_lattice_r in (1, 2, 3), (
            f"continuous.render_lattice_r must be 1, 2 or 3, got {c.render_lattice_r}. "
            "It sets the render lattice (PixelShuffle / fusion / residual grid / "
            "output density) and is independent of method.codebook_r."
        )
        assert c.channels >= 8 and c.channels % 4 == 0, (
            f"continuous.channels must be a positive multiple of 4 (the semantic "
            f"unmerger's PixelShuffle_r packs render_lattice_r**2 * channels; a "
            f"multiple of 4 keeps the fusion / GroupNorm dims clean), got {c.channels}"
        )
        assert c.upsample >= 1, "continuous.upsample (u) must be >= 1"
        assert c.mixer_layers >= 0
        assert len(c.stem_channels) >= 1 and all(x > 0 for x in c.stem_channels)
        assert len(c.point_mlp_hidden) >= 1 and all(x > 0 for x in c.point_mlp_hidden)
        assert c.pix_bce_weight >= 0.0, c.pix_bce_weight
        assert c.pix_dice_weight >= 0.0, c.pix_dice_weight
        assert c.pix_bce_weight + c.pix_dice_weight > 0.0
        assert 0.0 <= c.pix_warmup_ratio < 1.0, c.pix_warmup_ratio
        assert c.gt_resample in ("area", "bilinear"), c.gt_resample
        assert c.infer_render in ("full", "boundary"), c.infer_render
        assert c.lambda_reg >= 0.0 and c.lambda_pix >= 0.0
    if cfg.eval.mask_upsample == "continuous":
        assert c.enabled, (
            "eval.mask_upsample='continuous' requires continuous.enabled=true "
            "(the renderer must be built)."
        )
    assert cfg.eval.sam_batch_size >= 1, "eval.sam_batch_size must be >= 1"
    assert cfg.eval.sam_num_points >= 1, "eval.sam_num_points must be >= 1"
    assert cfg.eval.sam_refine_iters >= 1, "eval.sam_refine_iters must be >= 1"
    if cfg.data.dataset == "lasers":
        from .constants import LASERS_TEST_SPLITS
        assert cfg.eval.split == "all" or cfg.eval.split in LASERS_TEST_SPLITS, (
            f"eval.split={cfg.eval.split} not a LaSeRS subset"
        )
    elif cfg.data.dataset == "refer_seg":
        assert cfg.eval.split in ("all", "val", "test"), (
            f"refer_seg eval.split must be all|val|test, got {cfg.eval.split}"
        )
        assert cfg.data.refer_seg_repeat >= 1, "data.refer_seg_repeat must be >= 1"
    elif cfg.data.dataset == "drseg":
        assert cfg.eval.split in ("all", "val", "test"), (
            f"drseg eval.split must be all|val|test, got {cfg.eval.split}"
        )
    elif cfg.data.dataset in ("refsegrs", "risbench", "rrsis"):
        assert cfg.eval.split in ("val", "test"), cfg.eval.split
        assert cfg.data.referring_repeat >= 1, "data.referring_repeat must be >= 1"
    else:
        assert cfg.eval.split in ("val", "test"), cfg.eval.split


def load_config(path: str) -> Config:
    data = _load_yaml_with_base(path)
    cfg = _build_dataclass(Config, data)
    cfg.gpu.ids = parse_gpu_ids(cfg.gpu.ids)
    cfg.data.resample_long_side = parse_resample_long_side(cfg.data.resample_long_side)
    cfg.optim.betas = [float(b) for b in cfg.optim.betas]
    _fill_defaults_from_constants(cfg)
    _validate(cfg)
    return cfg


def config_to_dict(obj) -> Any:
    """Recursively turn a Config (dataclass tree) into a plain dict for dumping."""
    if is_dataclass(obj):
        return {f.name: config_to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [config_to_dict(v) for v in obj]
    return obj
