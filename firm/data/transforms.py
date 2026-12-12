"""Build labels on the ``r*Hc x r*Wc`` codebook grid before folding to ``Hc x Wc``."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ..codebook import build_code_label_plane

# Pillow moved resampling filters under ``Image.Resampling`` in 9.1.
try:                                                   # Pillow >= 9.1
    _IMG_RESAMPLE = Image.Resampling.BICUBIC
except AttributeError:                                 # Pillow < 9.1
    _IMG_RESAMPLE = Image.BICUBIC


def resample_image_and_masks(
    image: Image.Image,
    masks: list[np.ndarray],
    long_side: int | None,
) -> tuple[Image.Image, list[np.ndarray]]:
    """Resize the image long edge with bicubic sampling and aligned masks with nearest."""
    if long_side is None or long_side <= 0:
        return image, masks
    w, h = image.width, image.height
    if h == 0 or w == 0:
        return image, masks
    scale = float(long_side) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if (new_w, new_h) == (w, h):
        return image, masks
    image = image.resize((new_w, new_h), _IMG_RESAMPLE)
    out_masks = [
        cv2.resize(m.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        for m in masks
    ]
    return image, out_masks


def pixel_mask_to_patch_grid(mask: np.ndarray, h: int, w: int, tau: float = 0.5) -> np.ndarray:
    """Area-resample a binary mask to occupancy cells and threshold at ``tau``."""
    m = mask.astype(np.float32)
    if m.shape[0] == 0 or m.shape[1] == 0:
        return np.zeros((h, w), dtype=np.uint8)
    a = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    return (a > tau).astype(np.uint8)


def build_targets_for_image(
    masks: list[np.ndarray],
    label_h: int,
    label_w: int,
    tau: float = 0.5,
    r: int = 2,
) -> dict:
    """Build ``y0`` on the ``r*Hc x r*Wc`` grid and folded ``code_plane`` labels."""
    y0_list, code_list = [], []
    for m in masks:
        y0 = pixel_mask_to_patch_grid(m, label_h, label_w, tau)
        y0_list.append(y0)
        code_list.append(build_code_label_plane(y0, r=r))
    return {"y0": y0_list, "code_plane": code_list}


def decode_code_plane_to_mask(code_plane: np.ndarray, decode_table: np.ndarray, r: int = 2) -> np.ndarray:
    """Decode an ``Hc x Wc`` code plane to an ``r*Hc x r*Wc`` binary mask."""
    h1, w1 = code_plane.shape
    out = np.zeros((h1 * r, w1 * r), dtype=np.uint8)
    patterns = decode_table[code_plane]
    for dy in range(r):
        for dx in range(r):
            out[dy::r, dx::r] = patterns[:, :, dy, dx]
    return out


def resize_mask_to_original(
    mask_h0w0: np.ndarray,
    orig_h: int,
    orig_w: int,
    interpolation: int = cv2.INTER_NEAREST,
) -> np.ndarray:
    """Resize a hard mask to the original image size without crop or padding."""
    if mask_h0w0.shape[0] == 0 or mask_h0w0.shape[1] == 0:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)
    return cv2.resize(
        mask_h0w0.astype(np.uint8), (orig_w, orig_h), interpolation=interpolation
    ).astype(np.uint8)


def resize_mask_to_grid(
    mask: np.ndarray, h: int, w: int, threshold: float = 0.5
) -> np.ndarray:
    """Resize a binary mask to a fixed evaluation grid and re-binarize it."""
    m = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    return (m > threshold).astype(np.uint8)
