"""Main-process logging and optional metric backends."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from . import dist as D


class Logger:
    def __init__(self, exp_dir: str, cfg=None, enable: bool | None = None):
        self.enabled = D.is_main_process() if enable is None else enable
        self.exp_dir = exp_dir
        self._tb = None
        self._wandb = None
        self._jsonl_path = os.path.join(exp_dir, "logs", "metrics.jsonl")

        self._logger = logging.getLogger("firm")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        if self.enabled and not self._logger.handlers:
            fmt = logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S")
            sh = logging.StreamHandler()
            sh.setFormatter(fmt)
            self._logger.addHandler(sh)
            fh = logging.FileHandler(os.path.join(exp_dir, "logs", "train.log"))
            fh.setFormatter(fmt)
            self._logger.addHandler(fh)

        if self.enabled and cfg is not None and cfg.logging.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb = SummaryWriter(os.path.join(exp_dir, "tb"))
            except Exception as e:  # pragma: no cover
                self.info(f"TensorBoard unavailable: {e}")
        if self.enabled and cfg is not None and cfg.logging.wandb:
            try:
                import wandb
                wandb.init(project=cfg.logging.wandb_project,
                           name=os.path.basename(exp_dir),
                           dir=exp_dir)
                self._wandb = wandb
            except Exception as e:  # pragma: no cover
                self.info(f"W&B unavailable: {e}")

    def info(self, msg: str) -> None:
        if self.enabled:
            self._logger.info(msg)

    def log_metrics(self, step: int, metrics: dict[str, Any], prefix: str = "") -> None:
        if not self.enabled:
            return
        record = {"step": step}
        record.update({f"{prefix}{k}": v for k, v in metrics.items()})
        with open(self._jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if self._tb is not None:
            for k, v in metrics.items():
                try:
                    self._tb.add_scalar(f"{prefix}{k}", float(v), step)
                except (TypeError, ValueError):
                    pass
        if self._wandb is not None:
            self._wandb.log({f"{prefix}{k}": v for k, v in metrics.items()}, step=step)

    def close(self) -> None:
        if self._tb is not None:
            self._tb.close()
        if self._wandb is not None:
            self._wandb.finish()
