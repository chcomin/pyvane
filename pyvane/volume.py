"""The ``Volume`` class, an image together with the physical size of its voxels, and the
function ``resample_z``, which interpolates a 3D stack along z.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Volume:
    """An image or a stack together with the physical size of one voxel. pyvane calls the elements
    of 2D images voxels too, so that the same names hold in 2D and 3D.

    Every stage of pyvane reads the voxel size from the Volume it is given, or from the
    graph built from it. Physical settings and measures are in the unit of the spacing: lengths and
    radii in that unit, areas and volumes in its square and cube, and a physical setting means the
    same on images of different resolution. 

    A Volume can also carry an axial correction, a factor by which the measures multiply distances
    along z (``with_axial_correction``).

    Args:
        data: The array, indexed (y, x) for a 2D image and (z, y, x) for a 3D stack.
        spacing: The size of a voxel along each axis, (dy, dx) or (dz, dy, dx). ``None``
            means a size of 1 along every axis.
        metadata: Information read with the data, such as the file's path, the optics of the
            microscope, the unit of the spacing (``"unit"``) and the axial correction.
    """

    data: np.ndarray
    spacing: tuple[float, ...] | None = None
    metadata: dict = field(default_factory=dict)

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
    def unit(self) -> str | None:
        """The unit of the spacing, such as "um", stored in ``metadata["unit"]``; None when it is
        not known. pyvane records it with the results and does not convert it.
        """
        return self.metadata.get("unit")

    @property
    def axial_correction(self) -> float:
        """The factor by which the measures multiply distances along z
        (``with_axial_correction``), stored in ``metadata["axial_correction"]``; 1 when no
        correction was set.
        """
        return float(self.metadata.get("axial_correction", 1.0))

    @property
    def corrected_spacing(self) -> tuple[float, ...]:
        """The voxel size used by the measures: ``spacing`` with its z component multiplied by
        the axial correction. For a 2D image it is ``spacing``.
        """
        if self.ndim == 2:
            return self.spacing
        return (self.spacing[0] * self.axial_correction,) + self.spacing[1:]

    def with_axial_correction(self, factor: float) -> Volume:
        """A copy of the stack whose measures multiply distances along z by ``factor``.

        The z spacing stored in a microscope file is the step of the microscope's stage, which can
        differ from the distance in the sample. When the refractive index of the mounting medium
        differs from that of the objective's immersion medium, the focus moves farther or less far
        than the stage: about 1.4 times farther for an air objective imaging into a medium of index
        1.4. The tissue may also have shrunk. These factors are often unknown, so they are applied
        to the measures only: the data and the spacing are unchanged, and the segmentation, skeleton
        and graph are the same with or without the correction, while lengths along z, tortuosities,
        volumes and densities change; radii, measured within a slice, do not. Applying several
        corrections multiplies them; their product is stored in ``metadata["axial_correction"]``.
        """
        if self.ndim != 3:
            raise ValueError("an axial correction applies to 3D stacks")
        if factor <= 0:
            raise ValueError(f"the factor must be positive, got {factor}")
        return Volume(self.data, self.spacing,
                      {**self.metadata, "axial_correction": self.axial_correction * factor})


def as_volume(data, spacing=None) -> Volume:
    """``data`` itself if it is already a Volume, and otherwise a new Volume of the array
    ``data`` with ``spacing``. Functions that accept either a Volume or an array with its spacing
    use it. Giving a ``spacing`` different from that of a Volume raises an error.
    """
    if isinstance(data, Volume):
        if spacing is not None and tuple(float(s) for s in spacing) != data.spacing:
            raise ValueError(f"spacing {spacing} given for a Volume with spacing {data.spacing}")
        return data
    return Volume(data, spacing)


def resample_z(vol: Volume, z_spacing: float | None = None) -> Volume:
    """The stack interpolated linearly along z to slices ``z_spacing`` apart.

    Microscope stacks are usually sampled more coarsely along z, the optical axis, than within a
    slice. By default the new slices are as far apart as the voxels along x, so that the voxels
    become cubes in the units of the stored spacing, whatever the axial correction. The first slice
    is kept, and new slices are added at regular steps up to the last position within the stack.
    Resampling before the segmentation makes the label on the finer grid; pyvane's 3D settings
    were evaluated on stacks resampled this way.

    Args:
        vol: A 3D Volume.
        z_spacing: The distance between the new slices, in the units of ``vol.spacing``.

    Returns:
        A float32 Volume whose ``metadata["resampled_from"]`` holds the original spacing.
    """
    if vol.ndim != 3:
        raise ValueError("resample_z works on 3D stacks; a 2D image needs none")
    dz, dy, dx = vol.spacing
    step = dx if z_spacing is None else float(z_spacing)
    data = vol.data.astype(np.float32)
    positions = np.arange(0, (data.shape[0] - 1) * dz + 1e-9, step) / dz
    out = np.empty((len(positions),) + data.shape[1:], np.float32)
    for i, z in enumerate(positions):
        j = min(int(z), data.shape[0] - 2)
        w = np.float32(z - j)
        out[i] = (1 - w) * data[j] + w * data[j + 1]
    return Volume(out, (step, dy, dx), {**vol.metadata, "resampled_from": vol.spacing})


# Relative difference allowed between the sides of a voxel that counts as a cube, for spacings
# rounded in the file's metadata
CUBIC_TOLERANCE = 1e-3


def require_cubic_voxels(spacing) -> None:
    """Raises a ValueError unless the voxels are cubes (squares in 2D), within ``CUBIC_TOLERANCE``.

    The skeleton's graph, its refinement and the geometry of the edge measurement work in voxels and
    assume the same length along every axis, as on a stack resampled along z (``resample_z``). The
    physical measures can still use a different z scale (``Volume.with_axial_correction``).
    """
    spacing = np.asarray(spacing, float)
    if not np.allclose(spacing, spacing[-1], rtol=CUBIC_TOLERANCE, atol=0.0):
        raise ValueError(f"pyvane needs cubic voxels, but the spacing is "
                         f"{tuple(spacing.tolist())}; resample a stack along z with "
                         "pyvane.resample_z first")
