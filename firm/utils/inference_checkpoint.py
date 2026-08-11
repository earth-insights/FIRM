"""Strict, weights-only checkpoint restore for standalone inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


_OPTIONAL_METADATA_KEYS = {"codebook_meta", "continuous_meta"}


@dataclass(frozen=True)
class _TensorGroup:
    tensors: dict[str, Any]
    serialized_as_tensor: bool = False


def _tensor_groups(model: Any) -> dict[str, _TensorGroup]:
    from peft import PeftModel, get_peft_model_state_dict

    projector = getattr(model, "projector", None)
    if projector is None:
        raise RuntimeError("inference model exposes no placeholder projector")
    projector_state = dict(projector.state_dict())
    if not projector_state:
        raise RuntimeError("placeholder projector has no state")

    groups = {"projector": _TensorGroup(projector_state)}
    if isinstance(model.core, PeftModel):
        lora = dict(get_peft_model_state_dict(model.core))
        if not lora:
            raise RuntimeError("PEFT inference model exposes no LoRA state")
        groups["lora"] = _TensorGroup(lora)
    surgical_rows = bool(
        getattr(model, "surgical_rows", getattr(model, "new_embed_rows", None) is not None)
    )
    if surgical_rows:
        new_embed_rows = getattr(model, "new_embed_rows", None)
        if new_embed_rows is None:
            raise RuntimeError("surgical model exposes no input token rows")
        groups["new_embed_rows"] = _TensorGroup(
            {"value": new_embed_rows},
            serialized_as_tensor=True,
        )
        tied = getattr(model, "tied", None)
        if type(tied) is not bool:
            raise RuntimeError("model exposes no boolean tied-weight contract")
        if not tied:
            new_lm_rows = getattr(model, "new_lm_rows", None)
            if new_lm_rows is None:
                raise RuntimeError("untied surgical model exposes no output token rows")
            groups["new_lm_rows"] = _TensorGroup(
                {"value": new_lm_rows},
                serialized_as_tensor=True,
            )

    continuous = getattr(model, "continuous", None)
    if continuous is not None:
        continuous_state = dict(continuous.state_dict())
        if not continuous_state:
            raise RuntimeError("continuous renderer has no state")
        groups["continuous"] = _TensorGroup(continuous_state)
    return groups


def _saved_tensors(
    trainable: Mapping[str, Any],
    name: str,
    expected: _TensorGroup,
) -> dict[str, Any]:
    saved = trainable[name]
    if expected.serialized_as_tensor:
        return {"value": saved}
    if not isinstance(saved, Mapping):
        raise RuntimeError(f"checkpoint group {name!r} must be a mapping")
    return dict(saved)


def _validate_group_structure(
    name: str,
    saved: dict[str, Any],
    expected: _TensorGroup,
) -> None:
    import torch

    missing = sorted(set(expected.tensors) - set(saved))
    unexpected = sorted(set(saved) - set(expected.tensors))
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint group {name!r} has incompatible keys: "
            f"missing={missing[:3]}, unexpected={unexpected[:3]}"
        )
    for tensor_name, expected_tensor in expected.tensors.items():
        saved_tensor = saved[tensor_name]
        if not isinstance(saved_tensor, torch.Tensor):
            raise RuntimeError(
                f"checkpoint value is not a tensor: {name}.{tensor_name}"
            )
        if tuple(saved_tensor.shape) != tuple(expected_tensor.shape):
            raise RuntimeError(
                f"checkpoint shape mismatch for {name}.{tensor_name}: "
                f"{tuple(saved_tensor.shape)} != {tuple(expected_tensor.shape)}"
            )


def _verify_restored_group(
    name: str,
    saved: dict[str, Any],
    restored: _TensorGroup,
) -> None:
    import torch

    for tensor_name, restored_tensor in restored.tensors.items():
        restored_tensor = restored_tensor.detach()
        expected_tensor = saved[tensor_name].to(
            device=restored_tensor.device,
            dtype=restored_tensor.dtype,
            non_blocking=False,
        )
        if not torch.equal(restored_tensor, expected_tensor):
            raise RuntimeError(
                f"checkpoint restore mismatch for {name}.{tensor_name}"
            )


def load_inference_checkpoint(
    path: str,
    model: Any,
    *,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Restore and verify every tensor required by the configured inference model."""
    import torch

    payload = torch.load(
        path,
        map_location=map_location,
        weights_only=True,
        mmap=True,
    )
    if not isinstance(payload, Mapping):
        raise RuntimeError("checkpoint payload must be a mapping")
    trainable = payload.get("trainable")
    if not isinstance(trainable, Mapping):
        raise RuntimeError("checkpoint is missing its trainable state")
    checkpoint_step = int(payload.get("step", 0))
    del payload

    expected_groups = _tensor_groups(model)
    if "lora" not in expected_groups and "lora" in trainable:
        saved_lora = trainable["lora"]
        if not isinstance(saved_lora, Mapping) or saved_lora:
            raise RuntimeError(
                "checkpoint contains LoRA state for a non-LoRA inference model"
            )
    optional_groups = set(_OPTIONAL_METADATA_KEYS)
    if "lora" not in expected_groups:
        optional_groups.add("lora")
    missing_groups = sorted(set(expected_groups) - set(trainable))
    unexpected_groups = sorted(
        set(trainable) - set(expected_groups) - optional_groups
    )
    if missing_groups or unexpected_groups:
        raise RuntimeError(
            "checkpoint trainable groups do not match the configured model: "
            f"missing={missing_groups}, unexpected={unexpected_groups}"
        )

    saved_groups: dict[str, dict[str, Any]] = {}
    for name, expected in expected_groups.items():
        saved = _saved_tensors(trainable, name, expected)
        _validate_group_structure(name, saved, expected)
        saved_groups[name] = saved

    load_state = dict(trainable)
    if "lora" in saved_groups:
        load_state["lora"] = dict(saved_groups["lora"])
    else:
        load_state.pop("lora", None)
    model.load_trainable_state_dict(load_state)

    restored_groups = _tensor_groups(model)
    if set(restored_groups) != set(expected_groups):
        raise RuntimeError("trainable-state structure changed during restore")
    for name, restored in restored_groups.items():
        _verify_restored_group(name, saved_groups[name], restored)

    tensors = [
        tensor
        for group in saved_groups.values()
        for tensor in group.values()
    ]
    return {
        "verified": True,
        "checkpoint_step": checkpoint_step,
        "groups": sorted(saved_groups),
        "tensor_count": len(tensors),
        "parameter_count": sum(int(tensor.numel()) for tensor in tensors),
        "parameter_bytes": sum(
            int(tensor.numel() * tensor.element_size()) for tensor in tensors
        ),
    }
