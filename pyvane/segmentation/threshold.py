"""Segmentation of an image by a local threshold on its contrast."""

from __future__ import annotations

import numpy as np

from pyvane.segmentation.cleanup import fill_holes, remove_small_components
from pyvane.segmentation.contrast import local_contrast, noise_level
from pyvane.segmentation.sharpening import sharpen_axially
from pyvane.volume import Volume, as_volume

__all__ = ["local_threshold"]


def local_threshold(vol: Volume | np.ndarray, *, snr_threshold: float,
                    background_sigma: float, min_component_size: float, max_hole_size: float,
                    smoothing_sigma_vox: float | tuple | None = 1.0,
                    axial_sigma: float | None = None, sharpening_strength: float = 2.0,
                    signal_floor: float = 1.0, spacing=None) -> Volume:
    """Calculate the binary label of an image or a stack by a local threshold on its contrast.

    A voxel is labelled when its local contrast (``local_contrast``) is larger than
    ``snr_threshold`` times the noise level of the contrast (``noise_level``): the threshold is a
    signal-to-noise ratio. Pieces of label smaller than ``min_component_size`` are then removed
    (``remove_small_components``) and holes up to ``max_hole_size`` filled (``fill_holes``).

    In a 3D stack, the microscope blurs the image more along z than within a slice, so the label
    of a vessel comes out taller than the vessel and two vessels at different depths can merge.
    When the width of that blur is given (``axial_sigma``), the contrast is sharpened along z
    before the threshold (``sharpen_axially``). Sharpening can also create contrast where there is
    no signal: where the first or last slices of a stack leave the tissue, the dark tissue between
    vessels just inside becomes a bright band just outside. A voxel is therefore labelled only if
    its contrast before sharpening is also above ``signal_floor`` noise levels
    (checked on real stacks, vasynth log E052). Above that level the sharpening can both remove
    label and add it: the sharpened contrast has its own noise level, and a voxel can exceed
    ``snr_threshold`` in the sharpened contrast and not in the contrast before it.

    The sharpening favours separating vessels stacked in z over keeping vessels that run along z in
    one piece. It enhances what changes quickly along z, such as a thin vessel lying within the
    slices, but not a vessel running along z, while the noise level of the contrast rises for both.
    A faint vessel running along z can therefore be lost, and one of uneven brightness can break
    where it is dim next to a brighter part. In tissue where many vessels run along z, compare the
    label with the one made without sharpening (``axial_sigma=None``).

    The settings depend on the images and must be chosen by looking at the label. The ones used are
    recorded with the label, and ``pyvane.presets.save`` writes them to a file.

    Args:
        vol: A 2D image or 3D stack, given as a Volume or as an array with ``spacing``.
        snr_threshold: The threshold, as a multiple of the noise level of the contrast.
        background_sigma: The standard deviation of the Gaussian that averages the local
            background, in the unit of the spacing (``local_contrast``).
        min_component_size: The volume (3D) or area (2D) of the smallest piece of label kept, in
            the cube or square of the spacing's unit.
        max_hole_size: The size of the largest hole filled, in the same units (``fill_holes``);
            0 fills none.
        smoothing_sigma_vox: The standard deviation of the Gaussian that smooths the image, in
            voxels, one value or one per axis; None or zero for no smoothing (``local_contrast``).
        axial_sigma: Only for 3D stacks: the width of the microscope's blur along z, as the
            standard deviation of a Gaussian in the unit of the spacing (``estimate_axial_sigma``).
            When None, the contrast is not sharpened.
        sharpening_strength: The strength of the sharpening (``sharpen_axially``).
        signal_floor: With the sharpening, the contrast before sharpening a voxel must also exceed,
            in noise levels. Zero turns the condition off.
        spacing: The voxel size, for an array.

    Returns:
        The label, a boolean Volume with the spacing of ``vol``. The settings used are stored in its
        ``metadata["segmentation"]``.
    """
    vol = as_volume(vol, spacing)
    if axial_sigma is not None and vol.ndim != 3:
        raise ValueError("the axial sharpening works on 3D stacks only")

    plain = local_contrast(vol, smoothing_sigma_vox=smoothing_sigma_vox,
                           background_sigma=background_sigma)
    contrast = plain
    if axial_sigma is not None:
        contrast = sharpen_axially(plain, vol.spacing[0], axial_sigma, sharpening_strength)
    label = contrast > snr_threshold * noise_level(contrast)
    if axial_sigma is not None and signal_floor > 0:
        label &= plain > signal_floor * noise_level(plain)

    settings = {"snr_threshold": snr_threshold, "smoothing_sigma_vox": smoothing_sigma_vox,
                "background_sigma": background_sigma, "min_component_size": min_component_size,
                "max_hole_size": max_hole_size, "axial_sigma": axial_sigma,
                "sharpening_strength": sharpening_strength, "signal_floor": signal_floor}
    label = Volume(label, vol.spacing, {**vol.metadata, "segmentation": settings})
    return fill_holes(remove_small_components(label, min_component_size), max_hole_size)
