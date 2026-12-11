"""Clean-up of a binary label: small components removed, holes filled. Sizes are in um3 for 3D
labels and um2 for 2D ones."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from pyvane.volume import Volume, as_volume

__all__ = ["fill_holes", "remove_small_components"]


def remove_small_components(label: Volume | np.ndarray, min_size_um: float, spacing=None) -> Volume:
    """The label without its components smaller than ``min_size_um`` (um3 in 3D, um2 in 2D):
    face-connected components in 3D, 8-connected in 2D (vasynth E001, E037).

    Args:
        label: The binary label, a Volume (or an array with ``spacing``).
        min_size_um: The smallest component kept; 0 keeps every component.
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
    """The label with its holes filled: the background regions smaller than ``max_size_um``
    (um3 in 3D, um2 in 2D) become label. ``math.inf`` fills every enclosed background region
    (all background but its largest region); 0 fills none.

    Args:
        label: The binary label, a Volume (or an array with ``spacing``).
        max_size_um: The largest hole filled.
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
    """The volume (3D) or area (2D) of one voxel or pixel, in the units of the spacing."""
    return float(np.prod(vol.spacing))
