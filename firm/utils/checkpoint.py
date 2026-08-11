"""Trainable-only checkpoint save and restore."""

from __future__ import annotations

import glob
import os

import torch

from . import dist as D


def save_checkpoint(
    ckpt_dir: str,
    step: int,
    model,
    optimizer,
    scheduler,
    keep_last: int = 10,
    tag: str | None = None,
) -> str | None:
    """Save a main-process checkpoint."""
    if not D.is_main_process():
        return None
    os.makedirs(ckpt_dir, exist_ok=True)
    name = tag or f"step_{step:07d}"
    path = os.path.join(ckpt_dir, f"{name}.pt")
    payload = {
        "step": step,
        "trainable": model.trainable_state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    torch.save(payload, path)
    last = os.path.join(ckpt_dir, "last.pt")
    torch.save(payload, last)
    _prune(ckpt_dir, keep_last)
    return path


def _prune(ckpt_dir: str, keep_last: int) -> None:
    ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "step_*.pt")))
    if keep_last > 0 and len(ckpts) > keep_last:
        for p in ckpts[:-keep_last]:
            try:
                os.remove(p)
            except OSError:
                pass


def resolve_checkpoint(path: str) -> str | None:
    """Resolve a checkpoint file or directory."""
    if not path:
        return None
    if os.path.isfile(path):
        return path
    for cand in (
        os.path.join(path, "checkpoints", "last.pt"),
        os.path.join(path, "last.pt"),
    ):
        if os.path.isfile(cand):
            return cand
    pts = sorted(glob.glob(os.path.join(path, "**", "step_*.pt"), recursive=True))
    return pts[-1] if pts else None


def load_checkpoint(path: str, model, optimizer=None, scheduler=None,
                    map_location: str = "cpu") -> int:
    """Restore trainable state and return its step."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_trainable_state_dict(payload["trainable"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    return int(payload.get("step", 0))
