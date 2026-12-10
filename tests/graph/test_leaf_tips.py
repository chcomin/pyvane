"""Placement of the leaf tips in labels taller than wide (guided.place_leaf_tips)."""

import networkx as nx
import numpy as np
import pytest

from pyvane.graph.creation import create_graph
from pyvane.graph.guided import ProjectionGuide, place_leaf_tips
from pyvane.graph.util import calculate_edge_lengths
from pyvane.skeletonization import skeletonize

AXIS_Z, AXIS_Y = 20, 20


def _tall_tube(bump_gap):
    """A tube along x (x 10-90 on its axis, radius 3) whose cross-section is 4 times taller
    than wide, with balls on its top and bottom surfaces ``bump_gap`` voxels from its left
    end (None: no balls)."""
    zz, yy, xx = np.indices((41, 40, 100)).astype(float)
    along = np.clip(xx, 10, 90)
    img = ((zz - AXIS_Z) / 4) ** 2 + (yy - AXIS_Y) ** 2 + (xx - along) ** 2 <= 9
    if bump_gap is not None:
        x = 10 + bump_gap
        z_label = np.nonzero(img[:, AXIS_Y, x])[0]
        for z in (z_label[0], z_label[-1]):
            img |= (zz - z) ** 2 + (yy - AXIS_Y) ** 2 + (xx - x) ** 2 <= 4
    return img


@pytest.mark.parametrize("bump_gap", [None, 2, 6])
def test_tips_are_on_the_axis_at_the_vessel_ends(bump_gap):
    img = _tall_tube(bump_gap)
    graph = create_graph(skeletonize(img), img)
    tips = sorted((graph.nodes[n]["center"] for n in graph.nodes if graph.degree(n) == 1),
                  key=lambda center: center[2])
    assert len(tips) == 2
    label_x = np.nonzero(img.any(axis=(0, 1)))[0]
    for tip, label_end in zip(tips, [label_x[0], label_x[-1]], strict=True):
        assert abs(tip[0] - AXIS_Z) <= 4          # not on the end cap or a bump
        assert abs(tip[2] - label_end) <= 4       # at the vessel end in XY


def test_cut_leaf_whose_path_starts_at_the_parent_center_keeps_a_length():
    """A junction merge can leave a leaf whose path starts with the parent center. When the
    whole leaf is off the axis and on the end cap, the cut must still leave two distinct
    points."""
    radius_map = np.zeros((30, 20, 20))
    radius_map[0:23, 8:13, 2:18] = 2.0            # label z run 0-22: axis at z 11
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([11, 10, 6]))
    graph.add_node(1, center=np.array([18, 10, 8]))
    for n in (2, 3, 4):                           # parent of degree 4
        graph.add_node(n, center=np.array([11, 10 + n - 3, 5]))
        graph.add_edge(0, n, path=np.zeros((0, 3), np.int32))
    # within one leaf radius (2) of the tip in XY: all on the end cap
    path = np.array([[11, 10, 6], [15, 10, 7], [16, 10, 7], [17, 10, 8]], np.int32)
    graph.add_edge(0, 1, path=path)
    calculate_edge_lengths(graph)
    no_tips = ProjectionGuide(np.zeros((0, 2)), np.zeros((0, 2)))

    place_leaf_tips(graph, radius_map, no_tips, elongation=6.0)

    assert graph[0][1][0]["length"] > 0
    assert not np.array_equal(graph.nodes[1]["center"], graph.nodes[0]["center"])
    # cut back to the first point after the parent, then moved in XY to the old tip's XY
    assert list(graph.nodes[1]["center"]) == [15, 10, 8]


def test_tips_of_a_tall_tube_are_at_the_axis_depth():
    """The end cap's climb is cut to the middle of the label run (within half a pixel), and
    the tip keeps its XY position at the vessel end."""
    img = _tall_tube(None)
    graph = create_graph(skeletonize(img), img)
    tips = [graph.nodes[n]["center"] for n in graph.nodes if graph.degree(n) == 1]
    assert len(tips) == 2
    for tip in tips:
        assert abs(tip[0] - AXIS_Z) <= 0.5
        assert tip[2] <= 12 or tip[2] >= 88


def test_branch_leaving_through_the_top_face_is_kept():
    """A vertical branch cut by the top face reaches far out of its parent along z: kept,
    although its reach in XY is small. A short bump on the parent is still pruned."""
    from conftest import draw_tubes as draw
    from pyvane import refine as ref
    from pyvane.graph.creation import build
    segments = [((16, 32, 10), (16, 32, 86)),          # parent, radius 3
                ((16, 32, 24), (40, 32, 24)),          # cut by the top face (z 32)
                ((16, 32, 60), (20, 32, 60))]          # a bump, inside the parent's body + 1
    img = draw((33, 64, 96), segments[:1], 3) | draw((33, 64, 96), segments[1:], 2)
    graph = ref.default(3).run(build(skeletonize(img)), img).graph
    tips = [graph.nodes[n]["center"] for n in graph.nodes if graph.degree(n) == 1]
    assert len(tips) == 3                                 # the two parent ends and the branch
    assert max(tip[0] for tip in tips) >= 26
