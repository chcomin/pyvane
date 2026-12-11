"""Segmentation by a local threshold in noise units.

``local_threshold`` labels the image where its contrast (``local_contrast``) is above ``k``
times the contrast's noise level (``noise_level``). In 3D, with ``axial_sigma_um``, the
contrast is first sharpened along Z (``sharpen_axially``), and the label is kept only where
the contrast before sharpening is also above ``signal_floor`` times its own noise level: the
sharpening may remove label, not add it where the image has no signal (vasynth E052). Then
small components are removed and holes filled (``remove_small_components``, ``fill_holes``).

The defaults per dimension (vasynth E034, E037, E044) are a starting point, not a setting that
fits every acquisition: k 2.5 in 3D and 0.2 in 2D; components under 500 voxels of the 10x
benchmark grid removed in 3D, under 40 um2 in 2D; every hole filled in 3D, none in 2D. The
sharpening is used only when ``axial_sigma_um`` is given.
"""

from __future__ import annotations

import math

import numpy as np

from pyvane.segmentation.cleanup import fill_holes, remove_small_components
from pyvane.segmentation.contrast import local_contrast, noise_level
from pyvane.segmentation.sharpening import sharpen_axially
from pyvane.volume import Volume, as_volume

__all__ = ["DEFAULTS", "local_threshold"]

# The defaults per dimension: k (noise levels), min_component (um3 / um2), max_hole (um3 / um2)
DEFAULTS = {
    3: {"k": 2.5, "min_component": 500 * 1.0 * 0.908 * 0.908, "max_hole": math.inf},
    2: {"k": 0.2, "min_component": 40.0, "max_hole": 0.0},
}


def local_threshold(vol: Volume | np.ndarray, k: float | None = None, *, spacing=None,
                    smoothing_um: float | tuple = 1.0, background_radius_px: float = 40.0,
                    min_component: float | None = None, max_hole: float | None = None,
                    axial_sigma_um: float | None = None, sharpening_alpha: float = 2.0,
                    sharpening_blur_scale: float = 2.0, signal_floor: float = 1.0) -> Volume:
    """The boolean label of ``vol`` (module docstring), a Volume with its spacing. The settings
    used are recorded in ``meta["segmentation"]``.

    Args:
        vol: A 2D image or 3D stack, a Volume (or an array with ``spacing``).
        k: The threshold on the contrast, in noise levels (None: the dimension's default).
        smoothing_um: The pre-smoothing Gaussian's sigma, one value or one per axis, in um.
        background_radius_px: The local average's window: a Gaussian of this / 2 pixels.
        min_component: The smallest component kept, in um3 (3D) or um2 (2D) (None: the
            dimension's default).
        max_hole: The largest hole filled, in um3 / um2; ``math.inf`` fills every hole, 0 none
            (None: the dimension's default).
        axial_sigma_um: 3D only: the axial blur (``estimate_axial_sigma``); given, the contrast
            is sharpened along Z.
        sharpening_alpha, sharpening_blur_scale: The sharpening's settings (``sharpen_axially``).
        signal_floor: With the sharpening, the label is kept only where the contrast before
            sharpening is above this many of its noise levels; 0 turns the condition off.
    """
    vol = as_volume(vol, spacing)
    if vol.ndim not in DEFAULTS:
        raise ValueError(f"the image must be 2D or 3D, got {vol.ndim} dimensions")
    if axial_sigma_um is not None and vol.ndim != 3:
        raise ValueError("the axial sharpening works on 3D stacks only")
    defaults = DEFAULTS[vol.ndim]
    k = defaults["k"] if k is None else k
    min_component = defaults["min_component"] if min_component is None else min_component
    max_hole = defaults["max_hole"] if max_hole is None else max_hole

    plain = local_contrast(vol, smoothing_um, background_radius_px)
    contrast = plain
    if axial_sigma_um is not None:
        contrast = sharpen_axially(plain, vol.spacing[0], axial_sigma_um, sharpening_alpha, sharpening_blur_scale)
    label = contrast > k * noise_level(contrast)
    if axial_sigma_um is not None and signal_floor > 0:
        label &= plain > signal_floor * noise_level(plain)

    settings = {"k": k, "smoothing_um": smoothing_um, "background_radius_px": background_radius_px,
                "min_component": min_component, "max_hole": max_hole, "axial_sigma_um": axial_sigma_um,
                "sharpening_alpha": sharpening_alpha, "sharpening_blur_scale": sharpening_blur_scale,
                "signal_floor": signal_floor}
    label = Volume(label, vol.spacing, {**vol.meta, "segmentation": settings})
    return fill_holes(remove_small_components(label, min_component), max_hole)
