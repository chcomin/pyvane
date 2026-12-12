"""Label measurements of pyvane.label_geometry."""

import numpy as np
import pytest

from pyvane.label_geometry import inplane_distance_to_background, label_elongation, vessel_radius_map


def _tubes_along_x(elongation, radius=4, shape=(80, 40, 90)):
    """Two tubes along x, ``elongation`` times taller than wide, and their axis voxels."""
    z, y, x = np.indices(shape).astype(float)
    xc = np.clip(x, 10, 80)
    img = np.zeros(shape, bool)
    axes = []
    for z0, y0 in ((25, 12), (55, 28)):
        img |= ((z - z0) / elongation) ** 2 + (y - y0) ** 2 + (x - xc) ** 2 <= radius ** 2
        axes += [(z0, y0, xi) for xi in range(15, 76)]
    return img, np.array(axes)


@pytest.mark.parametrize("elongation", [1, 2, 4])
def test_elongation_of_tubes_along_x(elongation):
    img, axes = _tubes_along_x(elongation)
    assert label_elongation(img, inplane_distance_to_background(img), axes) == pytest.approx(elongation, rel=0.25)


def test_vessel_radius_map_is_in_plane_in_3d():
    img, _ = _tubes_along_x(4)
    radius = vessel_radius_map(img)
    assert radius[25, 12, 40] == pytest.approx(4, abs=1)            # not the 16-voxel half-height
    assert radius[0, 0, 0] == 0
