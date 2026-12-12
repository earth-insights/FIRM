"""Dataset / DataLoader factory."""

from __future__ import annotations

from torch.utils.data import DataLoader, DistributedSampler

from ..config import Config
from ..utils import dist as D
from .collate import Collator
from .drseg import DRSegDataset
from .earthreason import EarthReasonDataset
from .lasers import LaSeRSDataset
from .processor import SequenceBuilder
from .refer_seg import ReferSegDataset
from .referring import RefSegRSDataset, RISBenchDataset, RRSISDataset

_REFERRING = {
    "refsegrs": (RefSegRSDataset, "refsegrs_root"),
    "risbench": (RISBenchDataset, "risbench_root"),
    "rrsis": (RRSISDataset, "rrsis_root"),
}


def build_dataset(cfg: Config, builder: SequenceBuilder, split: str, is_train: bool,
                  eval_raw: bool = False):
    resample_long_side = cfg.data.resample_long_side
    if cfg.data.dataset == "lasers":
        return LaSeRSDataset(
            root=cfg.data.lasers_root, split=split, builder=builder,
            tau=cfg.method.tau, r=cfg.method.merge_r, codebook_r=cfg.method.codebook_r,
            holdout_ratio=cfg.data.lasers_holdout_ratio,
            holdout_seed=cfg.data.holdout_seed,
            holdout_part="train" if is_train else "holdout",
            eval_raw=eval_raw, resample_long_side=resample_long_side,
        )
    if cfg.data.dataset in _REFERRING:
        cls, root_attr = _REFERRING[cfg.data.dataset]
        return cls(
            root=getattr(cfg.data, root_attr), split=split, builder=builder,
            tau=cfg.method.tau, r=cfg.method.merge_r, codebook_r=cfg.method.codebook_r,
            is_train=is_train, repeat=cfg.data.referring_repeat, eval_raw=eval_raw,
            resample_long_side=resample_long_side,
        )
    if cfg.data.dataset == "refer_seg":
        return ReferSegDataset(
            root=cfg.data.refer_seg_root, split=split, builder=builder,
            tau=cfg.method.tau, r=cfg.method.merge_r, codebook_r=cfg.method.codebook_r,
            is_train=is_train, repeat=cfg.data.refer_seg_repeat,
            eval_raw=eval_raw, resample_long_side=resample_long_side,
        )
    if cfg.data.dataset == "drseg":
        return DRSegDataset(
            root=cfg.data.drseg_root, split=split, builder=builder,
            tau=cfg.method.tau, r=cfg.method.merge_r, codebook_r=cfg.method.codebook_r,
            is_train=is_train, eval_raw=eval_raw, resample_long_side=resample_long_side,
        )
    return EarthReasonDataset(
        root=cfg.data.earthreason_root, split=split, builder=builder,
        tau=cfg.method.tau, r=cfg.method.merge_r, codebook_r=cfg.method.codebook_r,
        question_sampling=cfg.data.question_sampling,
        eval_question_index=cfg.data.eval_question_index,
        skip_empty_answer=cfg.data.skip_empty_answer,
        is_train=is_train,
        seg_suffix=cfg.prompts.earthreason_seg_suffix,
        eval_raw=eval_raw, resample_long_side=resample_long_side,
    )


def build_dataloader(cfg: Config, dataset, pad_token_id: int, is_train: bool,
                     batch_size: int | None = None):
    bs = batch_size or (cfg.optim.batch_size if is_train else cfg.eval.batch_size)
    collator = Collator(pad_token_id)
    world = D.get_world_size()
    sampler = None
    if world > 1:
        sampler = DistributedSampler(dataset, num_replicas=world, rank=D.get_rank(),
                                     shuffle=is_train, drop_last=is_train)
    loader = DataLoader(
        dataset,
        batch_size=bs,
        shuffle=(is_train and sampler is None),
        sampler=sampler,
        num_workers=cfg.data.num_workers,
        collate_fn=collator,
        pin_memory=True,
        drop_last=is_train,
        persistent_workers=cfg.data.num_workers > 0,
    )
    return loader, sampler
