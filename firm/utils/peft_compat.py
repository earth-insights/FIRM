"""Narrow PEFT/Transformers compatibility shim for DDP LoRA resume."""

from __future__ import annotations

# Match both fields so unrelated import failures still propagate.
_BROKEN_MODULE = "transformers.integrations.tensor_parallel"
_MISSING_SYMBOL = "EmbeddingParallel"


def install() -> None:
    """Idempotently patch ``_maybe_shard_state_dict_for_tp``. Call before resume."""
    import peft.utils.save_and_load as save_and_load

    original = save_and_load._maybe_shard_state_dict_for_tp
    if getattr(original, "_is_peft_compat_shim", False):
        return

    def _maybe_shard_state_dict_for_tp_or_skip(model, state_dict, adapter_name):
        try:
            return original(model, state_dict, adapter_name)
        except ImportError as e:
            if getattr(e, "name", None) != _BROKEN_MODULE or _MISSING_SYMBOL not in str(e):
                raise
            return None

    _maybe_shard_state_dict_for_tp_or_skip._is_peft_compat_shim = True
    save_and_load._maybe_shard_state_dict_for_tp = _maybe_shard_state_dict_for_tp_or_skip
