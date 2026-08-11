"""Training loop."""

from __future__ import annotations

import contextlib
import os

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from ..config import Config
from ..data.builder import build_dataloader, build_dataset
from ..data.processor import SequenceBuilder
from ..models import build_model, count_trainable_params
from ..utils import dist as D
from ..utils.checkpoint import load_checkpoint, resolve_checkpoint, save_checkpoint
from ..utils.experiment import subdir
from ..utils.logging import Logger
from .evaluator import Evaluator
from .optim import build_optimizer, build_scheduler


def _infinite(loader, sampler, start_epoch: int = 0):
    epoch = start_epoch
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


class Trainer:
    def __init__(self, cfg: Config, exp_dir: str):
        self.cfg = cfg
        self.exp_dir = exp_dir
        self.logger = Logger(exp_dir, cfg)
        self.world = D.get_world_size()
        self.is_ddp = self.world > 1 and cfg.gpu.multi_mode == "ddp"

        self.model, self.processor, self.tokenizer, self.codebook = build_model(cfg)
        tr, tot = count_trainable_params(self.model)
        self.logger.info(f"trainable params: {tr:,} / {tot:,} ({100*tr/tot:.3f}%)")

        self.builder = SequenceBuilder(self.processor, self.tokenizer,
                                       cfg.prompts.system, cfg.data.max_seq_len,
                                       question_template=cfg.prompts.question_template)
        train_split = "train"
        self.dataset = build_dataset(cfg, self.builder, train_split, is_train=True)
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        self.loader, self.sampler = build_dataloader(cfg, self.dataset, pad_id, is_train=True)

        self.optimizer = build_optimizer(self.model, cfg)
        self.scheduler = build_scheduler(self.optimizer, cfg)

        self.ddp_model = self.model
        if self.is_ddp:
            self.ddp_model = DDP(self.model, device_ids=[D.get_local_rank()],
                                 find_unused_parameters=False, broadcast_buffers=False,
                                 gradient_as_bucket_view=True,)

        self.step = 0
        self.pix_warmup_steps = 0
        if cfg.continuous.enabled:
            self.pix_warmup_steps = int(cfg.continuous.pix_warmup_ratio * cfg.optim.max_steps)
        self._maybe_resume()
        self.evaluator = Evaluator(self.model, self.processor, self.tokenizer,
                                   self.codebook, cfg, exp_dir=exp_dir)
        self.best_metric = -1.0

    def _pix_loss_scale(self) -> float:
        if not self.cfg.continuous.enabled or self.pix_warmup_steps <= 0:
            return 1.0
        return min(1.0, self.step / self.pix_warmup_steps)

    def _maybe_resume(self):
        path = resolve_checkpoint(self.cfg.experiment.resume_from)
        if path:
            self.step = load_checkpoint(path, self.model, self.optimizer, self.scheduler,
                                        map_location=str(self.model.device))
            self.logger.info(f"resumed from {path} at step {self.step}")

    def train(self):
        cfg = self.cfg
        accum = cfg.optim.grad_accum_steps
        batches_done = self.step * accum
        start_epoch = batches_done // max(1, len(self.loader))
        data_iter = _infinite(self.loader, self.sampler, start_epoch=start_epoch)
        ckpt_dir = subdir(self.exp_dir, "checkpoints")
        self.ddp_model.train()

        cont_on = cfg.continuous.enabled
        while self.step < cfg.optim.max_steps:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.pix_loss_scale = self._pix_loss_scale()
            logs = {"total_loss": 0.0, "text_loss": 0.0, "mask_loss": 0.0, "dice_loss": 0.0}
            if cont_on:
                logs["pix_loss"] = 0.0
                logs["reg_loss"] = 0.0
            stats = {}
            for micro in range(accum):
                batch = next(data_iter)
                sync = (not self.is_ddp) or (micro == accum - 1)
                ctx = contextlib.nullcontext() if sync else self.ddp_model.no_sync()
                with ctx:
                    out = self.ddp_model(batch)
                    loss = out["total_loss"] / accum
                    loss.backward()
                for k in logs:
                    logs[k] += float(out[k].detach()) / accum
                stats = out.get("stats", {})

            grad_norm = torch.nn.utils.clip_grad_norm_(
                (p for p in self.model.parameters() if p.requires_grad), cfg.optim.grad_clip
            )
            self.optimizer.step()
            self.scheduler.step()
            self.step += 1

            if self.step % cfg.logging.log_interval == 0:
                logs["lr"] = self.scheduler.get_last_lr()[0]
                logs["grad_norm"] = float(grad_norm)
                if cont_on:
                    logs["pix_scale"] = self.model.pix_loss_scale
                logs.update(stats)
                msg = (
                    f"step {self.step}/{cfg.optim.max_steps} "
                    f"loss={logs['total_loss']:.4f} text={logs['text_loss']:.4f} "
                    f"mask={logs['mask_loss']:.4f} dice={logs['dice_loss']:.4f} "
                )
                if cont_on:
                    msg += (f"pix={logs['pix_loss']:.4f} reg={logs['reg_loss']:.4f} "
                            f"(w={self.model.pix_loss_scale:.2f}) ")
                msg += f"acc={stats.get('code_acc', 0):.3f} lr={logs['lr']:.2e}"
                self.logger.info(msg)
                self.logger.log_metrics(self.step, logs, prefix="train/")

            if self.step % cfg.checkpoint.save_interval == 0:
                save_checkpoint(ckpt_dir, self.step, self.model, self.optimizer,
                                self.scheduler, keep_last=cfg.checkpoint.keep_last)

            if cfg.eval.interval > 0 and self.step % cfg.eval.interval == 0:
                self._run_eval()
                self.ddp_model.train()

        save_checkpoint(ckpt_dir, self.step, self.model, self.optimizer,
                        self.scheduler, keep_last=cfg.checkpoint.keep_last, tag="final")
        self.logger.info("training complete")
        self.logger.close()

    def _run_eval(self):
        if D.is_main_process():
            res = self.evaluator.evaluate(self.cfg.eval.split,
                                          max_samples=self.cfg.eval.max_samples,
                                          logger=self.logger,
                                          artifact_subdir=f"step_{self.step:07d}",
                                          in_training=True)
            macro = res.get("_macro", {})
            flat = {}
            for proto, d in macro.items():
                flat[f"{proto}/gIoU"] = d["gIoU"]
                flat[f"{proto}/cIoU"] = d["cIoU"]
                if "gIoU_sam" in d:
                    flat[f"{proto}/gIoU_sam"] = d["gIoU_sam"]
                    flat[f"{proto}/cIoU_sam"] = d["cIoU_sam"]
            self.logger.info(f"[eval@{self.step}] " + " ".join(
                f"{k}={v:.4f}" for k, v in flat.items()))
            self.logger.log_metrics(self.step, flat, prefix="eval/")
            key = "ordered" if "ordered" in macro else next(iter(macro), None)
            if key is not None:
                metric = macro[key]["cIoU"]
                if metric > self.best_metric:
                    self.best_metric = metric
                    save_checkpoint(subdir(self.exp_dir, "checkpoints"), self.step,
                                    self.model, self.optimizer, self.scheduler,
                                    keep_last=self.cfg.checkpoint.keep_last, tag="best")
        D.barrier()
