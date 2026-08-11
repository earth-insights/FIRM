"""Segmentation loss functions."""
from .total import compute_segmentation_losses  # noqa: F401
from .pixel_loss import bce_dice_loss, boundary_weight_map, residual_reg  # noqa: F401
