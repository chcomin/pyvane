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


def as_volume(data, spacing=None) -> Volume:
    """``data`` if it is a Volume (``spacing`` must then be None or equal), else a Volume of it."""
    if isinstance(data, Volume):
        if spacing is not None and tuple(float(s) for s in spacing) != data.spacing:
            raise ValueError(f"spacing {spacing} given for a Volume with spacing {data.spacing}")
        return data
    return Volume(data, spacing)
