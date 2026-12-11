"""Clean-up of a binary label: removal of small components and filling of holes."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from pyvane.volume import Volume, as_volume

__all__ = ["fill_holes", "remove_small_components"]


def remove_small_components(label: Volume | np.ndarray, min_size_um: float, spacing=None) -> Volume:
    """The label without its connected components smaller than ``min_size_um``.

    Components are found with face connectivity in 3D (two voxels belong to the same component
    only if they share a face) and with 8-connectivity in 2D, as in the segmentations pyvane's
    defaults were evaluated with.

    Args:
        label: The binary label, given as a Volume or as an array with ``spacing``.
        min_size_um: The volume (3D, in cubic micrometres) or area (2D, in square micrometres)
            of the smallest component kept. With 0, every component is kept.
    """
    label = as_volume(label, spacing)
    data = np.asarray(label.data, bool)
    min_voxels = min_size_um / _voxel_size(label)
    if min_voxels <= 0:
        return Volume(data, label.spacing, label.meta)
    structure = np.ones((3, 3), bool) if data.ndim == 2 else None
    parts, n = ndi.label(data, structure=structure)
    if n == 0:
        return Volume(data, label.spacing, label.meta)
    keep = np.bincount(parts.ravel(), minlength=n + 1) >= min_voxels
    keep[0] = False
    return Volume(keep[parts], label.spacing, label.meta)


def fill_holes(label: Volume | np.ndarray, max_size_um: float, spacing=None) -> Volume:
    """The label with its holes filled, where a hole is a connected region of background
    smaller than ``max_size_um``.

    With ``max_size_um`` set to ``math.inf``, every region of background except the largest one
    is filled. The largest region is taken to be the background around the vessels, and every
    other region is enclosed by the label. With 0, nothing is filled.

    Args:
        label: The binary label, given as a Volume or as an array with ``spacing``.
        max_size_um: The volume (3D, in cubic micrometres) or area (2D, in square micrometres)
            of the largest hole filled.
    """
    label = as_volume(label, spacing)
    data = np.asarray(label.data, bool)
    if max_size_um <= 0:
        return Volume(data, label.spacing, label.meta)
    background, n = ndi.label(~data)
    if n <= 1:
        return Volume(data, label.spacing, label.meta)
    sizes = np.bincount(background.ravel(), minlength=n + 1)
    if math.isinf(max_size_um):
        return Volume(background != np.argmax(sizes[1:]) + 1, label.spacing, label.meta)
    fill = sizes < max_size_um / _voxel_size(label)
    fill[0] = False
    return Volume(data | fill[background], label.spacing, label.meta)


def _voxel_size(vol: Volume) -> float:
    """The volume of one voxel (3D) or the area of one pixel (2D), in the units of the
    spacing."""
    return float(np.prod(vol.spacing))
