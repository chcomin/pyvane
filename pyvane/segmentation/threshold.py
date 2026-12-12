"""Segmentation of an image by a local threshold on its contrast."""

from __future__ import annotations

import numpy as np

from pyvane.segmentation.cleanup import fill_holes, remove_small_components
from pyvane.segmentation.contrast import local_contrast, noise_level
from pyvane.segmentation.sharpening import sharpen_axially
from pyvane.volume import Volume, as_volume

__all__ = ["local_threshold"]


def local_threshold(vol: Volume | np.ndarray, *, snr_threshold: float,
                    smoothing_sigma: float | tuple, background_sigma: float,
                    min_component_size: float, max_hole_size: float,
                    axial_sigma: float | None = None, sharpening_strength: float = 2.0,
                    sharpening_blur_scale: float = 2.0, signal_floor: float = 1.0,
                    spacing=None) -> Volume:
    """Calculate the binary label of an image or a stack by a local threshold on its contrast.

    A pixel is labelled when its local contrast (``local_contrast``) is larger than
    ``snr_threshold`` times the noise level of the contrast (``noise_level``): the threshold is a
    signal-to-noise ratio. Pieces of label smaller than ``min_component_size`` are then removed
    (``remove_small_components``) and holes up to ``max_hole_size`` filled (``fill_holes``).

    In a 3D stack, the microscope blurs the image more along z than within a slice, so the label
    of a vessel comes out taller than the vessel and two vessels at different depths can merge.
    When the width of that blur is given (``axial_sigma``), the contrast is sharpened along z
    before the threshold (``sharpen_axially``). Sharpening can also create contrast where there is
    no signal: where the first or last slices of a stack leave the tissue, the dark tissue between
    vessels just inside becomes a bright band just outside. A voxel is therefore labelled only if
    its contrast before sharpening is also above ``signal_floor`` noise levels, so the sharpening
    can remove label but not add it (checked on real stacks, vasynth log E052).

    The settings that depend on the acquisition have no default. The values evaluated for several
    microscopes and objectives are kept as presets (``pyvane.presets``), and
    ``local_threshold(vol, **preset["segmentation"])`` applies one.

    Args:
        vol: A 2D image or 3D stack, given as a Volume or as an array with ``spacing``.
        snr_threshold: The threshold, as a multiple of the noise level of the contrast.
        smoothing_sigma: The standard deviation of the Gaussian that smooths the image, in the unit
            of the spacing, one value or one per axis (``local_contrast``).
        background_sigma: The standard deviation of the Gaussian that averages the local
            background, in the unit of the spacing (``local_contrast``).
        min_component_size: The volume (3D) or area (2D) of the smallest piece of label kept, in
            the cube or square of the spacing's unit.
        max_hole_size: The size of the largest hole filled, in the same units; ``math.inf`` fills
            every enclosed hole and 0 none.
        axial_sigma: Only for 3D stacks: the width of the microscope's blur along z, as the
            standard deviation of a Gaussian in the unit of the spacing (``estimate_axial_sigma``).
            When None, the contrast is not sharpened.
        sharpening_strength: The strength of the sharpening (``sharpen_axially``).
        sharpening_blur_scale: The width of the blur the sharpening subtracts, as a multiple of
            ``axial_sigma`` (``sharpen_axially``).
        signal_floor: With the sharpening, the contrast before sharpening a voxel must also exceed,
            in noise levels. Zero turns the condition off.
        spacing: The pixel or voxel size, for an array.

    Returns:
        The label, a boolean Volume with the spacing of ``vol``. The settings used are stored in its
        ``metadata["segmentation"]``.
    """
    vol = as_volume(vol, spacing)
    if axial_sigma is not None and vol.ndim != 3:
        raise ValueError("the axial sharpening works on 3D stacks only")

    plain = local_contrast(vol, smoothing_sigma=smoothing_sigma, background_sigma=background_sigma)
    contrast = plain
    if axial_sigma is not None:
        contrast = sharpen_axially(plain, vol.spacing[0], axial_sigma, sharpening_strength,
                                   sharpening_blur_scale)
    label = contrast > snr_threshold * noise_level(contrast)
    if axial_sigma is not None and signal_floor > 0:
        label &= plain > signal_floor * noise_level(plain)

    settings = {"snr_threshold": snr_threshold, "smoothing_sigma": smoothing_sigma,
                "background_sigma": background_sigma, "min_component_size": min_component_size,
                "max_hole_size": max_hole_size, "axial_sigma": axial_sigma,
                "sharpening_strength": sharpening_strength,
                "sharpening_blur_scale": sharpening_blur_scale, "signal_floor": signal_floor}
    label = Volume(label, vol.spacing, {**vol.metadata, "segmentation": settings})
    return fill_holes(remove_small_components(label, min_component_size), max_hole_size)
