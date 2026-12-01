"""Spatial cropping, padding, and organ foreground mask checks for 3D CT volumes."""

from typing import Tuple

import numpy as np
import torch

from .taxonomy import ORGAN_TO_MASK_ID, ORGANS


def _pad_or_crop_center(
    array: np.ndarray, target_shape: Tuple[int, int, int], pad_value: float
) -> np.ndarray:
    out = array
    current_shape = out.shape
    pad_width = []
    for current, target in zip(current_shape, target_shape):
        if current >= target:
            pad_width.append((0, 0))
        else:
            total = target - current
            before = total // 2
            after = total - before
            pad_width.append((before, after))
    if any(before or after for before, after in pad_width):
        out = np.pad(out, pad_width, mode="constant", constant_values=pad_value)

    slices = []
    for current, target in zip(out.shape, target_shape):
        if current == target:
            slices.append(slice(None))
            continue
        start = (current - target) // 2
        slices.append(slice(start, start + target))
    return out[tuple(slices)]


def _crop(
    array: np.ndarray, start: Tuple[int, int, int], crop_shape: Tuple[int, int, int]
) -> np.ndarray:
    d0, h0, w0 = start
    dd, hh, ww = crop_shape
    return array[d0 : d0 + dd, h0 : h0 + hh, w0 : w0 + ww]


def _organ_validity(mask: np.ndarray) -> torch.Tensor:
    """Indicate which target organs have foreground voxels within the cropped volume."""
    valid = torch.zeros(len(ORGANS), dtype=torch.bool)
    for organ_idx, organ in enumerate(ORGANS):
        organ_id = ORGAN_TO_MASK_ID[organ]
        valid[organ_idx] = bool(np.any(mask == organ_id))
    return valid


def _finite_image(array: np.ndarray) -> np.ndarray:
    """Ensure contiguous float32 intensities and replace non-finite voxels with zero."""
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(array, dtype=np.float32)
