"""Fail-closed LoRA finalization for standalone inference."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any


LORA_MERGE_IMPLEMENTATION = "peft_merge_and_unload_safe_v1"
SUPPORTED_PEFT_VERSION = "0.19.1"


@dataclass(frozen=True)
class _SpecialRowSnapshot:
    token_ids: tuple[int, ...]
    embed_rows: Any
    lm_rows: Any
    embed_shape: tuple[int, ...]
    lm_shape: tuple[int, ...]
    embed_dtype: Any
    lm_dtype: Any
    embed_device: Any
    lm_device: Any
    tied: bool


def _qualified_type(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _as_name_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    return list(dict.fromkeys(str(name) for name in value))


def _adapter_names(core: Any) -> tuple[list[str], list[str]]:
    peft_config = getattr(core, "peft_config", None)
    configured = sorted(str(name) for name in peft_config) if peft_config else []

    active = getattr(core, "active_adapters", None)
    if callable(active):
        try:
            active = active()
        except (AttributeError, TypeError, ValueError):
            active = None
    return configured, _as_name_list(active)


def _peft_type_name(config: Any) -> str:
    peft_type = getattr(config, "peft_type", None)
    return str(getattr(peft_type, "value", peft_type))


def _modules_to_save(config: Any) -> list[str]:
    names = getattr(config, "modules_to_save", None)
    if not names:
        return []
    if isinstance(names, str):
        names = [names]
    return sorted(str(name) for name in names)


def _lora_parameter_stats(core: Any) -> tuple[int, int, list[str]]:
    named_parameters = getattr(core, "named_parameters", None)
    if not callable(named_parameters):
        return 0, 0, []

    count = 0
    nbytes = 0
    names: list[str] = []
    for name, parameter in named_parameters():
        if "lora_" not in name.lower():
            continue
        names.append(name)
        count += int(parameter.numel())
        nbytes += int(parameter.numel() * parameter.element_size())
    return count, nbytes, names


def _peft_module_names(core: Any) -> tuple[list[str], list[str]]:
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils.other import AuxiliaryTrainingWrapper

    tuner_layers: list[str] = []
    auxiliary_wrappers: list[str] = []
    named_modules = getattr(core, "named_modules", None)
    if not callable(named_modules):
        return tuner_layers, auxiliary_wrappers
    for name, module in named_modules():
        if isinstance(module, BaseTunerLayer):
            tuner_layers.append(name)
        if isinstance(module, AuxiliaryTrainingWrapper):
            auxiliary_wrappers.append(name)
    return tuner_layers, auxiliary_wrappers


def _special_token_ids(model: Any) -> tuple[int, ...]:
    raw_ids = getattr(model, "new_token_ids", None)
    if raw_ids is None:
        raise RuntimeError("model exposes no registered special-token rows")
    try:
        token_ids = tuple(operator.index(token_id) for token_id in raw_ids)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("special-token ids must be integers") from exc
    if not token_ids:
        raise RuntimeError("model exposes no registered special-token rows")
    if len(set(token_ids)) != len(token_ids):
        raise RuntimeError("special-token ids are not unique")
    return token_ids


def _declared_tied(model: Any) -> bool:
    tied = getattr(model, "tied", None)
    if type(tied) is not bool:
        raise RuntimeError("model does not expose a boolean tied-weight contract")

    qwen = getattr(model, "_qwen", None)
    config_tied = getattr(getattr(qwen, "config", None), "tie_word_embeddings", None)
    if config_tied is not None and bool(config_tied) != tied:
        raise RuntimeError(
            "tied-weight contract disagrees with the backbone configuration"
        )
    return tied


def _snapshot_special_rows(model: Any) -> _SpecialRowSnapshot:
    import torch

    token_ids = _special_token_ids(model)
    try:
        embed_weight = model._embed.weight
        lm_weight = model._lm_head.weight
    except AttributeError as exc:
        raise RuntimeError(
            "backbone does not expose input/output embedding weights"
        ) from exc
    if embed_weight.ndim != 2 or lm_weight.ndim != 2:
        raise RuntimeError("input/output embedding weights must be matrices")
    if min(token_ids) < 0 or max(token_ids) >= embed_weight.shape[0]:
        raise RuntimeError("special-token ids exceed the input vocabulary")
    if max(token_ids) >= lm_weight.shape[0]:
        raise RuntimeError("special-token ids exceed the output vocabulary")

    declared_tied = _declared_tied(model)
    actually_tied = embed_weight.data_ptr() == lm_weight.data_ptr()
    if actually_tied != declared_tied:
        state = "tied" if actually_tied else "untied"
        raise RuntimeError(
            f"embedding weights are {state}, contrary to model.tied={declared_tied}"
        )

    embed_ids = torch.tensor(token_ids, dtype=torch.long, device=embed_weight.device)
    lm_ids = embed_ids.to(lm_weight.device)
    return _SpecialRowSnapshot(
        token_ids=token_ids,
        embed_rows=embed_weight.detach().index_select(0, embed_ids).cpu().clone(),
        lm_rows=lm_weight.detach().index_select(0, lm_ids).cpu().clone(),
        embed_shape=tuple(embed_weight.shape),
        lm_shape=tuple(lm_weight.shape),
        embed_dtype=embed_weight.dtype,
        lm_dtype=lm_weight.dtype,
        embed_device=embed_weight.device,
        lm_device=lm_weight.device,
        tied=actually_tied,
    )


def _verify_special_rows(
    model: Any,
    before: _SpecialRowSnapshot,
) -> _SpecialRowSnapshot:
    after = _snapshot_special_rows(model)
    if after.token_ids != before.token_ids:
        raise RuntimeError("special-token ids changed during LoRA merge")
    if after.embed_shape != before.embed_shape or after.lm_shape != before.lm_shape:
        raise RuntimeError("vocabulary weight shapes changed during LoRA merge")
    if after.embed_dtype != before.embed_dtype or after.lm_dtype != before.lm_dtype:
        raise RuntimeError("vocabulary weight dtypes changed during LoRA merge")
    if after.embed_device != before.embed_device or after.lm_device != before.lm_device:
        raise RuntimeError("vocabulary weight devices changed during LoRA merge")
    if after.tied != before.tied:
        raise RuntimeError("tied-weight relationship changed during LoRA merge")
    if not before.embed_rows.equal(after.embed_rows):
        raise RuntimeError("input special-token rows changed during LoRA merge")
    if not before.lm_rows.equal(after.lm_rows):
        raise RuntimeError("output special-token rows changed during LoRA merge")
    return after


def _validate_model_status(core: Any, adapter_name: str) -> None:
    get_model_status = getattr(core, "get_model_status", None)
    if not callable(get_model_status):
        raise RuntimeError("PEFT model does not expose get_model_status")
    try:
        status = get_model_status()
    except Exception as exc:
        raise RuntimeError("PEFT adapter state is irregular") from exc

    if getattr(status, "enabled", None) is not True:
        raise RuntimeError("PEFT adapter layers are not uniformly enabled")
    if _as_name_list(getattr(status, "available_adapters", None)) != [adapter_name]:
        raise RuntimeError("PEFT layers do not expose exactly one adapter")
    if _as_name_list(getattr(status, "active_adapters", None)) != [adapter_name]:
        raise RuntimeError("PEFT layers do not share the configured active adapter")
    if _as_name_list(getattr(status, "merged_adapters", None)):
        raise RuntimeError("PEFT adapter is already partially or fully merged")
    peft_types = getattr(status, "peft_types", None) or {}
    if str(peft_types.get(adapter_name)) != "LORA":
        raise RuntimeError("PEFT model status is not uniformly LoRA")


def prepare_lora_for_inference(
    model: Any,
    *,
    merge_requested: bool,
    checkpoint_trainable_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate the runtime adapter and optionally merge it into the backbone."""
    if type(merge_requested) is not bool:
        raise TypeError("merge_requested must be a boolean")

    import peft

    if merge_requested and str(peft.__version__) != SUPPORTED_PEFT_VERSION:
        raise RuntimeError(
            "LoRA merge has been validated only with "
            f"peft=={SUPPORTED_PEFT_VERSION}; found {peft.__version__}"
        )

    from peft import PeftModel

    core = model.core
    is_peft_model = isinstance(core, PeftModel)
    configured_names, active_names = _adapter_names(core)
    peft_config = getattr(core, "peft_config", {}) or {}
    adapter_types = {
        name: _peft_type_name(peft_config[name]) for name in configured_names
    }
    saved_modules = {
        name: _modules_to_save(peft_config[name]) for name in configured_names
    }
    parameter_count, parameter_bytes, parameter_names = _lora_parameter_stats(core)
    tuner_names, auxiliary_names = _peft_module_names(core)
    report: dict[str, Any] = {
        "implementation": LORA_MERGE_IMPLEMENTATION,
        "requested": merge_requested,
        "configured": is_peft_model,
        "merged": False,
        "status": "runtime_adapter" if is_peft_model else "not_configured",
        "safe_merge": False,
        "peft_version": str(peft.__version__),
        "checkpoint_trainable_state": checkpoint_trainable_state,
        "configured_adapter_names": configured_names,
        "active_adapter_names": active_names,
        "adapter_types": adapter_types,
        "modules_to_save": saved_modules,
        "core_type_before": _qualified_type(core),
        "core_type_after": _qualified_type(core),
        "lora_parameter_count_before": parameter_count,
        "lora_parameter_bytes_before": parameter_bytes,
        "lora_parameter_tensor_count_before": len(parameter_names),
        "lora_parameter_count_after": parameter_count,
        "lora_parameter_bytes_after": parameter_bytes,
        "lora_parameter_tensor_count_after": len(parameter_names),
        "lora_tuner_layer_count_before": len(tuner_names),
        "lora_tuner_layer_count_after": len(tuner_names),
        "auxiliary_wrapper_count_before": len(auxiliary_names),
        "auxiliary_wrapper_count_after": len(auxiliary_names),
        "adapter_state_verified": False,
        "peft_wrapper_removed": False,
        "special_token_rows_verified": False,
        "weight_tying_declared": (
            model.tied if type(getattr(model, "tied", None)) is bool else None
        ),
        "weights_tied_before": None,
        "weights_tied_after": None,
        "weight_tying_contract_verified": False,
    }
    if not is_peft_model:
        if merge_requested:
            raise RuntimeError(
                "LoRA merge was requested, but model.core is not a PEFT model"
            )
        return report
    if len(configured_names) != 1:
        raise RuntimeError(
            "inference requires exactly one configured PEFT adapter; "
            f"found {configured_names}"
        )
    if len(active_names) != 1:
        raise RuntimeError(
            "inference requires exactly one active PEFT adapter; "
            f"found {active_names}"
        )
    adapter_name = active_names[0]
    if configured_names != [adapter_name]:
        raise RuntimeError("active adapter does not exactly match the configured adapter")
    if adapter_types != {adapter_name: "LORA"}:
        raise RuntimeError(f"inference supports LoRA only; found {adapter_types}")
    if not parameter_names or not tuner_names:
        raise RuntimeError("inference model has no complete LoRA parameter/module state")
    if getattr(core, "has_active_enabled_adapter", None) is not True:
        raise RuntimeError("PEFT adapter is disabled")
    _validate_model_status(core, adapter_name)
    report["adapter_state_verified"] = True

    if not merge_requested:
        return report

    if (
        not isinstance(checkpoint_trainable_state, dict)
        or checkpoint_trainable_state.get("verified") is not True
    ):
        raise RuntimeError("LoRA merge requires a verified checkpoint trainable-state restore")
    if saved_modules[adapter_name]:
        raise RuntimeError(
            "inference merge does not support PEFT modules_to_save; "
            f"found {saved_modules[adapter_name]}"
        )
    if auxiliary_names:
        raise RuntimeError(
            "inference merge found unsupported PEFT auxiliary wrappers: "
            f"{auxiliary_names[:3]}"
        )

    set_adapter = getattr(core, "set_adapter", None)
    if not callable(set_adapter):
        raise RuntimeError("PEFT model does not expose set_adapter")
    try:
        set_adapter(adapter_name, inference_mode=True)
    except Exception as exc:
        raise RuntimeError("could not activate the inference adapter") from exc
    configured_names, active_names = _adapter_names(core)
    if configured_names != [adapter_name] or active_names != [adapter_name]:
        raise RuntimeError("PEFT adapter activation did not converge")
    _validate_model_status(core, adapter_name)

    merge_and_unload = getattr(core, "merge_and_unload", None)
    if not callable(merge_and_unload):
        raise RuntimeError("model.core does not expose PEFT merge_and_unload")

    model.sync_new_rows_to_base()
    special_rows_before = _snapshot_special_rows(model)
    report["weights_tied_before"] = special_rows_before.tied
    try:
        merged_core = merge_and_unload(
            progressbar=False,
            safe_merge=True,
            adapter_names=[adapter_name],
        )
    except Exception as exc:
        raise RuntimeError("safe LoRA merge failed") from exc
    if merged_core is None:
        raise RuntimeError("PEFT merge_and_unload returned no backbone")
    if isinstance(merged_core, PeftModel):
        raise RuntimeError("LoRA merge returned a PEFT wrapper")
    if hasattr(merged_core, "peft_config"):
        raise RuntimeError("LoRA merge left peft_config on the backbone")

    remaining_count, remaining_bytes, remaining_names = _lora_parameter_stats(merged_core)
    remaining_tuners, remaining_auxiliary = _peft_module_names(merged_core)
    if remaining_names:
        raise RuntimeError(
            "LoRA merge left adapter parameters in the inference backbone: "
            f"{remaining_names[:3]}"
        )
    if remaining_tuners:
        raise RuntimeError(
            "LoRA merge left tuner layers in the inference backbone: "
            f"{remaining_tuners[:3]}"
        )
    if remaining_auxiliary:
        raise RuntimeError(
            "LoRA merge left auxiliary PEFT wrappers in the backbone: "
            f"{remaining_auxiliary[:3]}"
        )

    model.core = merged_core
    special_rows_after = _verify_special_rows(model, special_rows_before)

    report.update({
        "merged": True,
        "status": "merged",
        "safe_merge": True,
        "active_adapter_names": [adapter_name],
        "core_type_after": _qualified_type(model.core),
        "lora_parameter_count_after": remaining_count,
        "lora_parameter_bytes_after": remaining_bytes,
        "lora_parameter_tensor_count_after": len(remaining_names),
        "lora_tuner_layer_count_after": len(remaining_tuners),
        "auxiliary_wrapper_count_after": len(remaining_auxiliary),
        "peft_wrapper_removed": True,
        "special_token_rows_verified": True,
        "weights_tied_after": special_rows_after.tied,
        "weight_tying_contract_verified": True,
    })
    return report
