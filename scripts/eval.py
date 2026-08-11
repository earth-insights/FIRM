#!/usr/bin/env python
"""Evaluation entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from firm.config import load_config, parse_gpu_ids  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default="", help="checkpoint .pt or experiment dir")
    ap.add_argument("--split", default=None, help="override eval.split")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--out", default=None, help="where to write results json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.split is not None:
        cfg.eval.split = args.split
    if args.max_samples is not None:
        cfg.eval.max_samples = args.max_samples

    gpu_ids = parse_gpu_ids(cfg.gpu.ids)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu_ids[0]))

    from firm.models import build_model
    from firm.engine import Evaluator
    from firm.engine.generation_cache import (
        GENERATION_CACHE_IMPLEMENTATION,
        STAGE1_REPLAY_IMPLEMENTATION,
    )
    from firm.utils.checkpoint import resolve_checkpoint
    from firm.utils.inference_checkpoint import load_inference_checkpoint
    from firm.utils.lora import prepare_lora_for_inference

    model, processor, tokenizer, codebook = build_model(cfg)
    ckpt = resolve_checkpoint(args.checkpoint)
    checkpoint_receipt = None
    if ckpt:
        checkpoint_receipt = load_inference_checkpoint(ckpt, model, map_location="cpu")
        print(
            f"loaded and verified checkpoint: {ckpt} "
            f"(step {checkpoint_receipt['checkpoint_step']})"
        )
    else:
        print("no checkpoint -> evaluating the untrained baseline")

    lora_enabled = bool(cfg.model.trainable.lora.enabled)
    merge_requested = bool(
        cfg.eval.merge_lora_for_inference and lora_enabled and ckpt
    )
    merge_report = prepare_lora_for_inference(
        model,
        merge_requested=merge_requested,
        checkpoint_trainable_state=checkpoint_receipt,
    )
    if merge_report["merged"]:
        print("merged and unloaded the LoRA adapter for inference")
    elif cfg.eval.merge_lora_for_inference and not lora_enabled:
        print("LoRA merge skipped because LoRA is disabled")
    elif cfg.eval.merge_lora_for_inference and not ckpt:
        print("LoRA merge skipped because no checkpoint was provided")
    elif merge_report["configured"]:
        print("using the runtime LoRA adapter for inference")
    else:
        print("no LoRA adapter configured; using the raw backbone")

    if os.path.isdir(args.checkpoint):
        exp_dir = args.checkpoint
    elif ckpt:
        exp_dir = os.path.dirname(os.path.dirname(ckpt))
    else:
        exp_dir = os.path.join(cfg.experiment.output_root, "eval_baseline")

    evaluator = Evaluator(model, processor, tokenizer, codebook, cfg, exp_dir=exp_dir)
    results = evaluator.evaluate(cfg.eval.split, max_samples=cfg.eval.max_samples)
    from transformers import __version__ as transformers_version

    results["_inference"] = {
        "implementation": (
            GENERATION_CACHE_IMPLEMENTATION
            if cfg.eval.reuse_stage1_kv_cache
            else STAGE1_REPLAY_IMPLEMENTATION
        ),
        "checkpoint": checkpoint_receipt,
        "merge_config_enabled": bool(cfg.eval.merge_lora_for_inference),
        "merge_requested": merge_requested,
        "merge_skipped_no_checkpoint": bool(
            cfg.eval.merge_lora_for_inference and lora_enabled and not ckpt
        ),
        "merge_skipped_lora_disabled": bool(
            cfg.eval.merge_lora_for_inference and not lora_enabled
        ),
        "lora": merge_report,
        "transformers_version": transformers_version,
    }

    print(json.dumps(results, indent=2))
    out = args.out
    if out is None and ckpt:
        base = ckpt if os.path.isdir(ckpt) else os.path.dirname(os.path.dirname(ckpt))
        out = os.path.join(base, "eval", f"results_{cfg.eval.split}.json")
    if out:
        out_dir = os.path.dirname(out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"results written to {out}")


if __name__ == "__main__":
    main()
