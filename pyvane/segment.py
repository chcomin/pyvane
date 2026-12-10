"""Segmentation by a local threshold in noise units (docs/interface_design.md, section 5.2).

``LocalThreshold`` makes the **contrast**: the image smoothed by a Gaussian of ``smoothing_um``
(per axis, in um), minus its local average (a Gaussian of ``background_radius_px`` / 2 pixels,
within each slice in 3D, on the image in 2D). With ``sharpening``, an ``AxialSharpening`` (3D
only), the contrast is sharpened along Z. The **noise level** is the robust standard deviation
of the contrast: 1.4826 times its median absolute deviation (over every third pixel in Y and X).
The label is the contrast above ``k`` times the noise level; with the sharpening, only where
the contrast before sharpening is also above ``AxialSharpening.signal_floor`` times its own
noise level (the sharpening may remove label, not add it where the image has no signal). Then:

- components smaller than ``min_component`` (um3 in 3D, um2 in 2D) are removed: face-connected
  components in 3D, 8-connected in 2D, as in the evaluated recipes (vasynth E001, E037);
- holes are filled: ``max_hole=None`` fills every enclosed background region (all background
  but its largest region), a number fills the background regions smaller than that (um3 / um2),
  0 fills none.

``default(ndim)`` gives the evaluated defaults: k 2.5 in 3D and 0.2 in 2D (vasynth E034, E037,
E044), components under 500 voxels of the 10x benchmark grid (3D) or 40 um2 (2D) removed, every
hole filled in 3D and none in 2D.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from pyvane.volume import Volume, as_volume

__all__ = ["LocalThreshold", "AxialSharpening", "default", "noise_level"]

MIN_COMPONENT_3D_UM3 = 500 * 1.0 * 0.908 * 0.908     # 500 voxels of the 10x benchmark stacks (stage um)
MIN_COMPONENT_2D_UM2 = 40.0


def noise_level(contrast: np.ndarray) -> float:
    """1.4826 times the median absolute deviation of the contrast, over every third pixel in Y
    and X: the robust standard deviation of its noise."""
    sample = contrast[..., ::3, ::3]
    return float(1.4826 * np.median(np.abs(sample - np.median(sample))))


@dataclass(frozen=True)
class AxialSharpening:
    """3D only. Unsharp masking of the contrast along Z: c + ``alpha`` (c - G_z(c)), G_z a
    Gaussian along Z of ``blur_scale`` times ``axial_sigma_um`` (the objective's axial blur, in
    the units of the stack's Z spacing). It lowers the blur above and below each vessel and
    deepens the dip between two vessels stacked in Z (vasynth E027: alpha 2, blur x2).

    Where the stack's first or last slices leave the tissue, the sharpening turns the negative
    contrast of the slices next to them (the tissue between vessels, below its local average)
    into positive values, which would be labelled. ``LocalThreshold`` therefore keeps the
    sharpened label only where the contrast before sharpening is above ``signal_floor`` times
    its own noise level (vasynth E052: this removes that false label on real stacks and changes
    nothing measurable on the synthetic windows); 0 turns the condition off."""

    axial_sigma_um: float
    alpha: float = 2.0
    blur_scale: float = 2.0
    signal_floor: float = 1.0

    def apply(self, contrast: np.ndarray, z_spacing: float) -> np.ndarray:
        blurred = ndi.gaussian_filter1d(contrast, self.blur_scale * self.axial_sigma_um / z_spacing, axis=0)
        return contrast + np.float32(self.alpha) * (contrast - blurred)


@dataclass
class LocalThreshold:
    """The local threshold of the module docstring.

    Args:
        k: The threshold on the contrast, in units of its noise level.
        smoothing_um: The pre-smoothing Gaussian's sigma, one value or one per axis, in um.
        background_radius_px: The local average's window: a Gaussian of this / 2 pixels.
        min_component: The smallest component kept, in um3 (3D) or um2 (2D).
        max_hole: The largest hole filled (um3 / um2); None fills every enclosed hole, 0 none.
        sharpening: An ``AxialSharpening`` (3D only), or None.
    """

    k: float
    smoothing_um: float | tuple = 1.0
    background_radius_px: float = 40.0
    min_component: float = 0.0
    max_hole: float | None = None
    sharpening: AxialSharpening | None = None
    last_info: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def contrast(self, vol: Volume) -> np.ndarray:
        """The (sharpened) contrast of the module docstring, float32."""
        contrast = self.plain_contrast(vol)
        if self.sharpening is not None:
            contrast = self.sharpening.apply(contrast, vol.spacing[0])
        return contrast

    def plain_contrast(self, vol: Volume) -> np.ndarray:
        """The contrast before the sharpening, float32."""
        spacing = np.asarray(vol.spacing, float)
        sigma = np.broadcast_to(np.asarray(self.smoothing_um, float), (vol.ndim,)) / spacing
        data = vol.data.astype(np.float32)
        if vol.ndim == 2:
            smooth = ndi.gaussian_filter(data, sigma) if sigma.any() else data
            return smooth - ndi.gaussian_filter(smooth, self.background_radius_px / 2.0)
        if sigma[0] > 0:                        # a zero width means no smoothing along that axis
            data = ndi.gaussian_filter1d(data, sigma[0], axis=0)
        for i in range(data.shape[0]):
            smooth = ndi.gaussian_filter(data[i], sigma[1:]) if sigma[1:].any() else data[i].copy()
            data[i] = smooth - ndi.gaussian_filter(smooth, self.background_radius_px / 2.0)
        return data

    def to_dict(self) -> dict:
        """The segmenter as plain data (``from_dict`` rebuilds it)."""
        smoothing = self.smoothing_um
        return {"k": self.k, "smoothing_um": list(smoothing) if np.ndim(smoothing) else smoothing,
                "background_radius_px": self.background_radius_px, "min_component": self.min_component,
                "max_hole": self.max_hole,
                "sharpening": None if self.sharpening is None else vars(self.sharpening).copy()}

    @classmethod
    def from_dict(cls, d: dict) -> "LocalThreshold":
        """The segmenter recorded by ``to_dict``."""
        d = dict(d)
        sharpening = d.pop("sharpening", None)
        smoothing = d.pop("smoothing_um", 1.0)
        return cls(**d, smoothing_um=tuple(smoothing) if np.ndim(smoothing) else smoothing,
                   sharpening=None if sharpening is None else AxialSharpening(**sharpening))

    def apply(self, vol: Volume | np.ndarray, spacing=None) -> Volume:
        """The boolean label of ``vol``, a Volume with its spacing. ``last_info`` then holds the
        noise level, the threshold and the contrast."""
        vol = as_volume(vol, spacing)
        if self.sharpening is not None and vol.ndim != 3:
            raise ValueError("AxialSharpening works on 3D stacks only")
        plain = self.plain_contrast(vol)
        contrast = plain if self.sharpening is None else self.sharpening.apply(plain, vol.spacing[0])
        noise = noise_level(contrast)
        threshold = self.k * noise
        label = contrast > threshold
        if self.sharpening is not None and self.sharpening.signal_floor > 0:
            label &= plain > self.sharpening.signal_floor * noise_level(plain)
        cell = float(np.prod(vol.spacing))
        label = _remove_small(label, self.min_component / cell)
        label = _fill_holes(label, None if self.max_hole is None else self.max_hole / cell)
        self.last_info = {"noise": noise, "threshold": threshold, "contrast": contrast}
        return Volume(label, vol.spacing, {**vol.meta, "segmentation": repr(self)})


def _remove_small(label: np.ndarray, min_voxels: float) -> np.ndarray:
    """The label without its components of fewer than ``min_voxels`` voxels (face-connected in
    3D, 8-connected in 2D)."""
    if min_voxels <= 0:
        return label
    structure = np.ones((3, 3), bool) if label.ndim == 2 else None
    parts, n = ndi.label(label, structure=structure)
    if n == 0:
        return label
    keep = np.bincount(parts.ravel(), minlength=n + 1) >= min_voxels
    keep[0] = False
    return keep[parts]


def _fill_holes(label: np.ndarray, max_voxels: float | None) -> np.ndarray:
    """``max_voxels`` None: every background region but the largest becomes label; 0: nothing
    changes; else the background regions smaller than that become label."""
    if max_voxels is not None and max_voxels <= 0:
        return label
    background, n = ndi.label(~label)
    if n <= 1:
        return label
    sizes = np.bincount(background.ravel(), minlength=n + 1)
    if max_voxels is None:
        return background != np.argmax(sizes[1:]) + 1
    fill = sizes < max_voxels
    fill[0] = False
    return label | fill[background]


def default(ndim: int, sharpening: AxialSharpening | None = None) -> LocalThreshold:
    """The evaluated defaults for 2D images or 3D stacks (module docstring). ``sharpening``: an
    ``AxialSharpening`` for 3D stacks (it needs the objective's axial blur)."""
    if ndim == 3:
        return LocalThreshold(k=2.5, smoothing_um=1.0, background_radius_px=40.0,
                              min_component=MIN_COMPONENT_3D_UM3, max_hole=None, sharpening=sharpening)
    if ndim == 2:
        if sharpening is not None:
            raise ValueError("AxialSharpening works on 3D stacks only")
        return LocalThreshold(k=0.2, smoothing_um=1.0, background_radius_px=40.0,
                              min_component=MIN_COMPONENT_2D_UM2, max_hole=0.0)
    raise ValueError(f"ndim must be 2 or 3, got {ndim}")
