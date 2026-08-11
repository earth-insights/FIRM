"""Distributed and GPU launch helpers."""

from __future__ import annotations

import datetime
import os
import subprocess
import sys

import torch
import torch.distributed as dist


def apply_gpu_env(gpu_ids: list[int]) -> None:
    """Pin devices before CUDA initialization."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_ids)


def is_torchrun() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def get_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", 0))


def get_world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", 1))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def is_main_process() -> bool:
    return get_rank() == 0


def relaunch_with_torchrun(num_gpus: int) -> None:
    """Run the current command under torchrun."""
    if is_torchrun():
        return
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={num_gpus}",
        "--master_port", os.environ.get("MASTER_PORT", "29533"),
    ] + sys.argv
    env = dict(os.environ)
    raise SystemExit(subprocess.call(cmd, env=env))


def init_distributed(timeout_hours: float = 12.0) -> None:
    if not is_torchrun():
        return
    if dist.is_initialized():
        return
    torch.cuda.set_device(get_local_rank())
    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(hours=timeout_hours),
    )


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
