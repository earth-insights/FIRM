"""SegEarth IoU metrics with ignored pixels excluded and empty pairs scored as 1."""

from __future__ import annotations

import numpy as np


def inter_union(pred: np.ndarray, gt: np.ndarray, ignore_index: int = 255) -> tuple[int, int]:
    pred = pred.astype(bool)
    valid = gt != ignore_index
    gt_b = (gt > 0) & valid
    pred_b = pred & valid
    inter = int(np.logical_and(pred_b, gt_b).sum())
    union = int(np.logical_or(pred_b, gt_b).sum())
    return inter, union


def area(mask: np.ndarray, ignore_index: int = 255) -> int:
    valid = mask != ignore_index
    return int(((mask > 0) & valid).sum())


class IoUMeter:
    """Accumulate intersections for cIoU and per-unit scores for gIoU."""

    def __init__(self, ciou_eps: float = 1e-5):
        self.inter_sum = 0
        self.union_sum = 0
        self.iou_sum = 0.0
        self.count = 0
        self.ciou_eps = ciou_eps

    def add_pair(self, inter: int, union: int, count_unit: bool = True) -> None:
        self.inter_sum += inter
        self.union_sum += union
        self.iou_sum += (inter / union) if union > 0 else 1.0
        if count_unit:
            self.count += 1

    def add_zero_iou(self, extra_union: int = 0) -> None:
        """Count a missed target or false positive with zero IoU."""
        self.union_sum += extra_union
        self.iou_sum += 0.0
        self.count += 1

    def add_empty_match(self) -> None:
        """Count an empty prediction/target pair as perfect."""
        self.iou_sum += 1.0
        self.count += 1

    @property
    def gIoU(self) -> float:
        return self.iou_sum / self.count if self.count > 0 else 0.0

    @property
    def cIoU(self) -> float:
        return self.inter_sum / (self.union_sum + self.ciou_eps)

    def result(self) -> dict:
        return {"gIoU": self.gIoU, "cIoU": self.cIoU, "count": self.count}
