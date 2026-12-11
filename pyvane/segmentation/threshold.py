"""Segmentation of an image by a local threshold on its contrast."""

from __future__ import annotations

import math

import numpy as np

from pyvane.segmentation.cleanup import fill_holes, remove_small_components
from pyvane.segmentation.contrast import BACKGROUND_SIGMA_UM, local_contrast, noise_level
from pyvane.segmentation.sharpening import sharpen_axially
from pyvane.volume import Volume, as_volume

__all__ = ["DEFAULTS", "local_threshold"]

# The default settings for 3D stacks and 2D images: the threshold k in noise levels, and the
# sizes min_component and max_hole in cubic micrometres (3D) or square micrometres (2D). 
DEFAULTS = {
    3: {"k": 2.5, "min_component": 412, "max_hole": math.inf},
    2: {"k": 0.2, "min_component": 40.0, "max_hole": 0.0},
}


def local_threshold(vol: Volume | np.ndarray, k: float | None = None, *, spacing=None,
                    smoothing_sigma_um: float | tuple = 1.0,
                    background_sigma_um: float = BACKGROUND_SIGMA_UM,
                    min_component: float | None = None, max_hole: float | None = None,
                    axial_sigma_um: float | None = None, sharpening_alpha: float = 2.0,
                    sharpening_blur_scale: float = 2.0, signal_floor: float = 1.0) -> Volume:
    """Calculate the binary label of an image or a stack by a local threshold on its contrast.

    A pixel is labelled when its local contrast (``local_contrast``) is larger than ``k`` times the
    noise level of the contrast (``noise_level``). Pieces of label smaller than ``min_component``
    are then removed (``remove_small_components``) and holes up to ``max_hole`` filled
    (``fill_holes``).

    In a 3D stack, the microscope blurs the image more along z than within a slice, so the label
    of a vessel comes out taller than the vessel and two vessels at different depths can merge.
    When the width of that blur is given (``axial_sigma_um``), the contrast is sharpened along z
    before the threshold (``sharpen_axially``). Sharpening can also create contrast where there is
    no signal: where the first or last slices of a stack leave the tissue, the dark tissue between
    vessels just inside becomes a bright band just outside. A voxel is therefore labelled only if
    its contrast before sharpening is also above ``signal_floor`` noise levels, so the sharpening
    can remove label but not add it (checked on real stacks, vasynth log E052).

    The settings left as None take the defaults of ``DEFAULTS`` for the image's dimension: a
    threshold of 2.5 noise levels in 3D and 0.2 in 2D; pieces smaller than about 412 cubic
    micrometres removed in 3D and smaller than 40 square micrometres in 2D; every enclosed hole
    filled in 3D and none in 2D. They were the best values on synthetic stacks and on manually
    labelled 2D images (vasynth logs E034, E037, E044); images from other microscopes or
    objectives usually need another threshold.

    Args:
        vol: A 2D image or 3D stack, given as a Volume or as an array with ``spacing``.
        k: The threshold, as a multiple of the noise level of the contrast.
        smoothing_sigma_um: The standard deviation, in micrometres, of the Gaussian that smooths
            the image, one value or one per axis (``local_contrast``).
        background_sigma_um: The standard deviation, in micrometres, of the Gaussian that averages
            the local background (``local_contrast``).
        min_component: The volume (3D, cubic micrometres) or area (2D, square micrometres) of the
            smallest piece of label kept.
        max_hole: The size of the largest hole filled, in the same units; ``math.inf`` fills every
            enclosed hole and 0 none.
        axial_sigma_um: Only for 3D stacks: the width of the microscope's blur along z, as the
            standard deviation of a Gaussian in micrometres (``estimate_axial_sigma``). When None,
            the contrast is not sharpened.
        sharpening_alpha: The strength of the sharpening (``sharpen_axially``).
        sharpening_blur_scale: The width of the blur the sharpening subtracts, as a multiple of
            ``axial_sigma_um`` (``sharpen_axially``).
        signal_floor: With the sharpening, the contrast before sharpening a voxel must also exceed,
            in noise levels. Zero turns the condition off.

    Returns:
        The label, a boolean Volume with the spacing of ``vol``. The settings used, including the
        defaults filled in, are stored in its ``meta["segmentation"]``.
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

    plain = local_contrast(vol, smoothing_sigma_um, background_sigma_um)
    contrast = plain
    if axial_sigma_um is not None:
        contrast = sharpen_axially(plain, vol.spacing[0], axial_sigma_um, sharpening_alpha,
                                   sharpening_blur_scale)
    label = contrast > k * noise_level(contrast)
    if axial_sigma_um is not None and signal_floor > 0:
        label &= plain > signal_floor * noise_level(plain)

    settings = {"k": k, "smoothing_sigma_um": smoothing_sigma_um,
                "background_sigma_um": background_sigma_um, "min_component": min_component,
                "max_hole": max_hole, "axial_sigma_um": axial_sigma_um,
                "sharpening_alpha": sharpening_alpha,
                "sharpening_blur_scale": sharpening_blur_scale, "signal_floor": signal_floor}
    label = Volume(label, vol.spacing, {**vol.meta, "segmentation": settings})
    return fill_holes(remove_small_components(label, min_component), max_hole)
