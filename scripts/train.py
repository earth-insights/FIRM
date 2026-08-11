#!/usr/bin/env python
"""Training entry point."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from firm.config import load_config, parse_gpu_ids  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="checkpoint file or experiment dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.resume:
        cfg.experiment.resume_from = args.resume

    # Pin visible devices BEFORE importing torch / initialising CUDA.
    gpu_ids = parse_gpu_ids(cfg.gpu.ids)
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_ids)

    from firm.utils import dist as D
    from firm.utils.experiment import setup_experiment_dir

    if cfg.gpu.multi_mode == "ddp" and len(gpu_ids) > 1 and not D.is_torchrun():
        setup_experiment_dir(cfg, args.config)        # create + share dir via env
        D.relaunch_with_torchrun(len(gpu_ids))        # never returns

    D.init_distributed()
    from firm.utils.seed import set_seed
    set_seed(cfg.experiment.seed, D.get_rank())

    exp_dir = setup_experiment_dir(cfg, args.config)
    from firm.engine import Trainer
    Trainer(cfg, exp_dir).train()
    D.cleanup_distributed()


if __name__ == "__main__":
    main()
