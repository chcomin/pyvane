"""Clean-up of a binary label: removal of small components and filling of holes."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from pyvane.volume import Volume, as_volume

__all__ = ["fill_holes", "remove_small_components"]


def remove_small_components(label: Volume | np.ndarray, min_component_size: float,
                            spacing=None) -> Volume:
    """The label without its connected components smaller than ``min_component_size``.

    Components are found with face connectivity in 3D (two voxels belong to the same component
    only if they share a face) and with 8-connectivity in 2D, as in the segmentations pyvane's
    defaults were evaluated with.

    Args:
        label: The binary label, given as a Volume or as an array with ``spacing``.
        min_component_size: The volume (3D) or area (2D) of the smallest component kept, in the
            cube or square of the spacing's unit. With 0, every component is kept.
        spacing: The pixel or voxel size, for an array.
    """
    label = as_volume(label, spacing)
    data = np.asarray(label.data, bool)
    min_voxels = min_component_size / _voxel_size(label)
    if min_voxels <= 0:
        return Volume(data, label.spacing, label.metadata)
    structure = np.ones((3, 3), bool) if data.ndim == 2 else None
    parts, n = ndi.label(data, structure=structure)
    if n == 0:
        return Volume(data, label.spacing, label.metadata)
    keep = np.bincount(parts.ravel(), minlength=n + 1) >= min_voxels
    keep[0] = False
    return Volume(keep[parts], label.spacing, label.metadata)


def fill_holes(label: Volume | np.ndarray, max_hole_size: float, spacing=None) -> Volume:
    """The label with its holes filled, where a hole is a connected region of background
    smaller than ``max_hole_size``.

    With ``max_hole_size`` set to ``math.inf``, every region of background except the largest one
    is filled. The largest region is taken to be the background around the vessels, and every
    other region is enclosed by the label. With 0, nothing is filled.

    Args:
        label: The binary label, given as a Volume or as an array with ``spacing``.
        max_hole_size: The volume (3D) or area (2D) of the largest hole filled, in the cube or
            square of the spacing's unit.
        spacing: The pixel or voxel size, for an array.
    """
    label = as_volume(label, spacing)
    data = np.asarray(label.data, bool)
    if max_hole_size <= 0:
        return Volume(data, label.spacing, label.metadata)
    background, n = ndi.label(~data)
    if n <= 1:
        return Volume(data, label.spacing, label.metadata)
    sizes = np.bincount(background.ravel(), minlength=n + 1)
    if math.isinf(max_hole_size):
        return Volume(background != np.argmax(sizes[1:]) + 1, label.spacing, label.metadata)
    fill = sizes < max_hole_size / _voxel_size(label)
    fill[0] = False
    return Volume(data | fill[background], label.spacing, label.metadata)


def _voxel_size(vol: Volume) -> float:
    """The volume of one voxel (3D) or the area of one pixel (2D), in the units of the
    spacing.
    """
    return float(np.prod(vol.spacing))
