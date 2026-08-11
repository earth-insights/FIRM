"""Experiment directory management."""

from __future__ import annotations

import os
import shutil
import time

import yaml

from ..config import Config, config_to_dict
from . import dist as D

_ENV_KEY = "FIRM_EXP_DIR"


def _make_dir_name(cfg: Config) -> str:
    name = cfg.experiment.name
    if cfg.experiment.timestamp_dir:
        name = f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    return name


def setup_experiment_dir(cfg: Config, source_config_path: str | None = None) -> str:
    """Create or reuse the shared experiment directory."""
    if not D.is_main_process() and _ENV_KEY in os.environ:
        exp_dir = os.environ[_ENV_KEY]
    elif _ENV_KEY in os.environ:
        exp_dir = os.environ[_ENV_KEY]
    else:
        exp_dir = os.path.join(cfg.experiment.output_root, _make_dir_name(cfg))
        os.environ[_ENV_KEY] = exp_dir

    if D.is_main_process():
        for sub in ("", "logs", "checkpoints", "eval", "tb"):
            os.makedirs(os.path.join(exp_dir, sub), exist_ok=True)
        if source_config_path and os.path.exists(source_config_path):
            shutil.copy(source_config_path, os.path.join(exp_dir, "config_source.yaml"))
        with open(os.path.join(exp_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False, allow_unicode=True)
    D.barrier()
    return exp_dir


def subdir(exp_dir: str, name: str) -> str:
    p = os.path.join(exp_dir, name)
    os.makedirs(p, exist_ok=True)
    return p
