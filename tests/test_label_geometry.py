"""Label measurements of pyvane.label_geometry."""

import networkx as nx
import numpy as np
import pytest

from pyvane.label_geometry import (
    inplane_distance_to_background,
    junction_radius,
    label_elongation,
    vessel_radius_map,
)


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


def test_junction_radius_needs_the_center_in_the_label():
    label = np.zeros((20, 20), bool)
    label[8:13, 2:18] = True
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([10, 10]))
    graph.add_node(1, center=np.array([2, 10]))
    radius_map = vessel_radius_map(label)
    assert junction_radius(graph, 0, radius_map) == 3.0
    with pytest.raises(ValueError, match="outside the label"):
        junction_radius(graph, 1, radius_map)
