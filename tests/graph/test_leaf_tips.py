"""Placement of the leaf tips in labels taller than wide (PlaceLeafTips)."""

import networkx as nx
import numpy as np
import pytest
from conftest import pyvane2_graph

from pyvane import refinement as ref
from pyvane.graph.edit import set_edge_lengths
from pyvane.refinement.projection import ProjectionGuide
from pyvane.refinement.tips import _place_leaf_tips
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
    graph = pyvane2_graph(skeletonize(img), img)
    tips = sorted((graph.nodes[n]["center"] for n in graph.nodes if graph.degree(n) == 1),
                  key=lambda center: center[2])
    assert len(tips) == 2
    label_x = np.nonzero(img.any(axis=(0, 1)))[0]
    for tip, label_end in zip(tips, [label_x[0], label_x[-1]], strict=True):
        assert abs(tip[0] - AXIS_Z) <= 4          # not on the end cap or a bump
        assert abs(tip[2] - label_end) <= 4       # at the vessel end in XY


def test_cut_leaf_whose_path_starts_at_the_parent_center_keeps_a_length():
    """A junction merge can leave a leaf whose path starts with the parent center. When the
    whole leaf is off the axis, the cut must still leave two distinct points."""
    radius_map = np.zeros((30, 20, 20))
    radius_map[0:23, 8:13, 2:18] = 2.0            # label z run 0-22: axis at z 11
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([11, 10, 4]))
    graph.add_node(1, center=np.array([18, 10, 8]))
    for n in (2, 3, 4):                           # parent of degree 4
        graph.add_node(n, center=np.array([11, 10 + n - 3, 3]))
        graph.add_edge(0, n, skeleton_path=np.zeros((0, 3), np.int32))
    path = np.array([[11, 10, 4], [15, 10, 5], [16, 10, 6], [17, 10, 7]], np.int32)
    graph.add_edge(0, 1, skeleton_path=path)
    set_edge_lengths(graph)
    no_tips = ProjectionGuide(np.zeros((0, 2)), np.zeros((0, 2)))

    _place_leaf_tips(graph, radius_map, no_tips)

    assert graph[0][1][0]["skeleton_length_vox"] > 0
    assert not np.array_equal(graph.nodes[1]["center"], graph.nodes[0]["center"])
    assert len(graph[0][1][0]["skeleton_path"]) == 0       # cut back to the first point after the parent


def _junction_with_z_leaf():
    """A tube along x, 5 voxels tall and 2 wide around its axis (z 10, y 20), with a junction at
    x 20 whose third edge climbs straight up along z to the top of the label."""
    label = np.zeros((21, 41, 41), bool)
    label[5:16, 18:23, 2:39] = True
    graph = nx.MultiGraph()
    for node, center in enumerate([(10, 20, 20), (10, 20, 3), (10, 20, 37), (15, 20, 20)]):
        graph.add_node(node, center=np.array(center))
    graph.add_edge(0, 1, skeleton_path=np.array([(10, 20, x) for x in range(19, 3, -1)]))
    graph.add_edge(0, 2, skeleton_path=np.array([(10, 20, x) for x in range(21, 37)]))
    graph.add_edge(0, 3, skeleton_path=np.array([(z, 20, 20) for z in range(11, 15)]))
    set_edge_lengths(graph)
    return label, graph


NO_GUIDE = ProjectionGuide(np.zeros((0, 2)), np.zeros((0, 2)))


def test_a_leaf_cut_to_its_junction_is_removed():
    label, graph = _junction_with_z_leaf()
    radius_map = np.where(label, 2.0, 0.0).astype(np.float32)
    moves, removed = _place_leaf_tips(graph, radius_map, NO_GUIDE)
    assert [tip for tip, _ in removed] == [3] and 3 not in graph and not moves
    # through the step: the leaf's removal and the merge are recorded, and one edge is left
    label, graph = _junction_with_z_leaf()
    context = ref.Context(label, (1.0, 1.0, 1.0))
    step = ref.PlaceLeafTips()
    context.extras[("tips_guide", id(step))] = NO_GUIDE
    decisions = step(graph, context)
    assert [d.action for d in decisions] == ["remove_leaf", "merge_degree_two"]
    assert graph.number_of_edges() == 1 and graph.number_of_nodes() == 2
