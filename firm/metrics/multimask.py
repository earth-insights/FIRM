"""Merge, SegEarth-R2 ordered, and Hungarian multi-mask evaluation protocols."""

from __future__ import annotations

import numpy as np

from .iou import IoUMeter, area, inter_union


def _union_mask(masks: list[np.ndarray], shape) -> np.ndarray:
    out = np.zeros(shape, dtype=np.uint8)
    for m in masks:
        out |= (m > 0).astype(np.uint8)
    return out


def update_merge(meter: IoUMeter, preds: list[np.ndarray], gts: list[np.ndarray],
                 shape, ignore_index: int = 255) -> None:
    if len(gts) == 0 and len(preds) == 0:
        meter.add_empty_match()
        return
    up = _union_mask(preds, shape) if preds else np.zeros(shape, np.uint8)
    ug = _union_mask(gts, shape) if gts else np.zeros(shape, np.uint8)
    inter, union = inter_union(up, ug, ignore_index)
    meter.add_pair(inter, union)


def update_ordered(meter: IoUMeter, preds: list[np.ndarray], gts: list[np.ndarray],
                   shape, ignore_index: int = 255) -> None:
    n_gt, n_pred = len(gts), len(preds)
    if n_gt == 0:
        if n_pred == 0:
            meter.add_empty_match()
        # Ordered R2 evaluation iterates over ground-truth targets only.
        return
    if n_pred == 0:
        matched = [np.zeros(shape, np.uint8) for _ in range(n_gt)]
    elif n_pred < n_gt:
        matched = list(preds) + [preds[-1]] * (n_gt - n_pred)
    else:
        matched = list(preds[:n_gt])
    for p, g in zip(matched, gts):
        inter, union = inter_union(p, g, ignore_index)
        meter.add_pair(inter, union)


def update_hungarian(meter: IoUMeter, preds: list[np.ndarray], gts: list[np.ndarray],
                     shape, ignore_index: int = 255) -> None:
    from scipy.optimize import linear_sum_assignment

    n_pred, n_gt = len(preds), len(gts)
    if n_gt == 0 and n_pred == 0:
        meter.add_empty_match()
        return
    if n_gt == 0:
        for p in preds:
            meter.add_zero_iou(extra_union=area(p, ignore_index))
        return
    if n_pred == 0:
        for g in gts:
            meter.add_zero_iou(extra_union=area(g, ignore_index))
        return

    iou_mat = np.zeros((n_pred, n_gt), dtype=np.float64)
    iu_cache: dict[tuple[int, int], tuple[int, int]] = {}
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            inter, union = inter_union(p, g, ignore_index)
            iu_cache[(i, j)] = (inter, union)
            iou_mat[i, j] = (inter / union) if union > 0 else (1.0 if union == 0 else 0.0)
    rows, cols = linear_sum_assignment(1.0 - iou_mat)
    matched_p, matched_g = set(), set()
    for i, j in zip(rows, cols):
        inter, union = iu_cache[(i, j)]
        meter.add_pair(inter, union)
        matched_p.add(i)
        matched_g.add(j)
    for j in range(n_gt):
        if j not in matched_g:
            meter.add_zero_iou(extra_union=area(gts[j], ignore_index))
    for i in range(n_pred):
        if i not in matched_p:
            meter.add_zero_iou(extra_union=area(preds[i], ignore_index))


class MultiMaskEvaluator:
    """Holds one IoUMeter per requested protocol and updates them together."""

    _UPDATERS = {"merge": update_merge, "ordered": update_ordered,
                 "hungarian": update_hungarian}

    def __init__(self, metrics: list[str], ciou_eps: float = 1e-5, ignore_index: int = 255):
        self.metrics = list(metrics)
        self.ignore_index = ignore_index
        self.meters = {m: IoUMeter(ciou_eps) for m in self.metrics}

    def update(self, preds: list[np.ndarray], gts: list[np.ndarray], shape) -> None:
        for m in self.metrics:
            self._UPDATERS[m](self.meters[m], preds, gts, shape, self.ignore_index)

    def results(self) -> dict:
        return {m: self.meters[m].result() for m in self.metrics}
