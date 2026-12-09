"""A 2D image or a 3D stack with its pixel or voxel size (docs/interface_design.md, section 5.1)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Volume:
    """Image data and the physical size of one pixel (2D) or voxel (3D).

    Args:
        data: The array: (y, x) for a 2D image, (z, y, x) for a 3D stack.
        spacing: The size of a pixel or voxel along each axis, in um: (dy, dx) or (dz, dy, dx).
            ``None`` means unit spacing.
        meta: Anything read with the data, e.g. the optics of the microscope.
    """

    data: np.ndarray
    spacing: tuple[float, ...] | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.data = np.asarray(self.data)
        if self.data.ndim not in (2, 3):
            raise ValueError(f"a Volume is 2D or 3D, got {self.data.ndim} dimensions")
        if self.spacing is None:
            self.spacing = (1.0,) * self.data.ndim
        self.spacing = tuple(float(s) for s in self.spacing)
        if len(self.spacing) != self.data.ndim:
            raise ValueError(f"spacing {self.spacing} does not match a {self.data.ndim}D array")
        if any(s <= 0 for s in self.spacing):
            raise ValueError(f"spacing must be positive, got {self.spacing}")

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def axial_correction(self) -> float:
        """The factor the measures apply to Z distances (``meta["axial_correction"]``, 1 if
        none was set)."""
        return float(self.meta.get("axial_correction", 1.0))

    @property
    def measure_spacing(self) -> tuple[float, ...]:
        """The spacing the measures use: ``spacing`` with Z multiplied by the
        ``axial_correction``."""
        if self.ndim == 2:
            return self.spacing
        return (self.spacing[0] * self.axial_correction,) + self.spacing[1:]

    def with_axial_correction(self, factor: float) -> "Volume":
        """The same data and spacing, with Z distances in the measures multiplied by ``factor``,
        e.g. the focus shift of a mounting medium whose refractive index differs from the
        immersion's, or a correction for tissue shrinkage (``pyvane.io``). ``meta["axial_correction"]``
        holds the product of the factors applied.

        The spacing itself is left as recorded (the stage step for Z), so the graph does not
        depend on the correction: the processing works on the stack as the microscope sampled
        it, and only the lengths, radii and densities are corrected (vasynth E049)."""
        if self.ndim != 3:
            raise ValueError("an axial correction applies to 3D stacks")
        if factor <= 0:
            raise ValueError(f"the factor must be positive, got {factor}")
        return Volume(self.data, self.spacing, {**self.meta, "axial_correction": self.axial_correction * factor})


def as_volume(data, spacing=None) -> Volume:
    """``data`` if it is a Volume (``spacing`` must then be None or equal), else a Volume of it."""
    if isinstance(data, Volume):
        if spacing is not None and tuple(float(s) for s in spacing) != data.spacing:
            raise ValueError(f"spacing {spacing} given for a Volume with spacing {data.spacing}")
        return data
    return Volume(data, spacing)


def resample(vol: Volume, z_spacing: float | None = None) -> Volume:
    """The stack interpolated linearly along Z to slices ``z_spacing`` apart (default: the X
    spacing, so the voxels become cubes in the units of the recorded spacing, the stage step for
    Z, whatever the ``axial_correction``). The first slice is kept; the
    last new slice is the last one within the stack. Done before the segmentation, so the label
    is made on the finer grid with no information thrown away (docs/interface_design.md, 9c).
    The result is float32; ``meta["resampled_from"]`` keeps the original spacing.

    Args:
        vol: A 3D Volume.
        z_spacing: The new slice spacing, in the units of ``vol.spacing``.
    """
    if vol.ndim != 3:
        raise ValueError("resample works on 3D stacks; a 2D image needs none")
    dz, dy, dx = vol.spacing
    step = dx if z_spacing is None else float(z_spacing)
    data = vol.data.astype(np.float32)
    positions = np.arange(0, (data.shape[0] - 1) * dz + 1e-9, step) / dz
    out = np.empty((len(positions),) + data.shape[1:], np.float32)
    for i, z in enumerate(positions):
        j = min(int(z), data.shape[0] - 2)
        w = np.float32(z - j)
        out[i] = (1 - w) * data[j] + w * data[j + 1]
    return Volume(out, (step, dy, dx), {**vol.meta, "resampled_from": vol.spacing})
