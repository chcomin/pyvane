"""Vessels cut by the XY faces of the image (pyvane.refinement.border)."""

import networkx as nx
import numpy as np
import pytest
from conftest import draw_tubes as draw
from conftest import pyvane2_graph

from pyvane.graph.build import build
from pyvane.graph.edit import set_edge_lengths
from pyvane.graph.validate import find_inconsistent_edges, find_repeated_voxels
from pyvane.label_geometry import vessel_radius_map
from pyvane.refinement import MergeDegreeTwo, Refiner
from pyvane.refinement.border import _crossing_owner, _cut_by_side, _extend_to_face, crossing_owner_tips
from pyvane.refinement.bulges import _prune_bulges
from pyvane.skeletonization import skeletonize


def _graph(img):
    return pyvane2_graph(skeletonize(img), img)


def _leaves(graph):
    return [n for n in graph.nodes if graph.degree(n) == 1]


@pytest.mark.parametrize("two_d", [False, True])
def test_vessel_crossing_the_border_is_marked(two_d):
    img = draw((17, 40, 80), [((8, 20, -10), (8, 20, 60))], 3)     # cut by x = 0
    if two_d:
        img = img[8]
    graph = _graph(img)
    (border_tip,) = [n for n in _leaves(graph) if graph.nodes[n]["border"]]
    # in 3D, PlaceLeafTips moves the tip to the tip of the projection guide, which lies on the
    # face; in 2D, the tip stays where the thinning stopped, since MarkBorder moves no tip
    if two_d:
        assert 0 < graph.nodes[border_tip]["center"][-1] <= 3
    else:
        assert graph.nodes[border_tip]["center"][-1] == 0
    (inner_tip,) = [n for n in _leaves(graph) if not graph.nodes[n]["border"]]
    assert graph.nodes[inner_tip]["center"][-1] > 50
    (edge,) = list(graph.edges(data=True))
    # the vessel spans x 0-63
    assert edge[2]["skeleton_length_vox"] == pytest.approx(60, abs=4)


def _t_with_short_branch(branch_end_y):
    """A vessel along x at y = 12 with a short side branch towards y = 0."""
    segments = [((8, 12, 5), (8, 12, 75)), ((8, 12, 40), (8, branch_end_y, 40))]
    return draw((17, 40, 80), segments, 3)


@pytest.mark.parametrize("two_d", [False, True])
def test_short_branch_cut_by_the_border_is_kept(two_d):
    cut = _t_with_short_branch(-5)          # crosses y = 0
    if two_d:
        cut = cut[8]
    graph = _graph(cut)
    border_tips = [n for n in _leaves(graph) if graph.nodes[n]["border"]]
    # the marked tip is the branch's, at y = 0 in 3D (PlaceLeafTips) and where the thinning stopped
    # in 2D
    assert len(border_tips) == 1 and graph.nodes[border_tips[0]]["center"][-2] <= 3
    assert sum(d >= 3 for _, d in graph.degree()) == 1


def test_short_branch_ending_inside_is_pruned_in_2d():
    # in 3D the same branch is kept by the projection guide (it is a branch of the projected
    # label), so the contrast with the border branch is checked in 2D
    graph = _graph(_t_with_short_branch(6)[8])
    assert sum(d >= 3 for _, d in graph.degree()) == 0


def test_z_spurs_on_a_vessel_touching_the_border_are_still_pruned():
    # an axially blurred vessel (4x taller than wide) along x whose label touches y = 0, with
    # bumps on its top and bottom surfaces that make the skeleton grow spurs along z
    base = draw((17, 40, 80), [((8, 3, 5), (8, 3, 75))], 3)
    img = np.repeat(base, 4, axis=0)
    zz, yy, xx = np.indices(img.shape)
    for x in (20, 40, 60):
        for z in (19, 48):
            img |= (zz - z) ** 2 + (yy - 3) ** 2 + (xx - x) ** 2 <= 9
    graph = _graph(img)
    assert len(_leaves(graph)) == 2 and graph.number_of_edges() == 1


def test_a_leaf_pointing_away_from_the_face_is_not_cut_by_it():
    # an isolated edge from y = 3 to y = 6 in a label touching the y = 0 face: the end at y = 3
    # points to the face; the end at y = 6 points away from it
    radius_map = np.zeros((40, 40))
    radius_map[0:12, 10:30] = 3.0
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([3, 20]))
    graph.add_node(1, center=np.array([6, 20]))
    graph.add_edge(0, 1, skeleton_path=np.array([[4, 20], [5, 20]]))
    set_edge_lengths(graph)
    assert _cut_by_side(graph, 0, radius_map)
    assert not _cut_by_side(graph, 1, radius_map)



def test_extension_to_the_face_does_not_step_back_over_the_path():
    """A leaf whose path overshoots towards the side and comes back to its tip: the segment from
    the tip to the side would run over the path again."""
    label = np.zeros((20, 20), bool)
    label[8:13, 2:20] = True
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([10, 4]))
    graph.add_node(1, center=np.array([10, 17]))
    path = [(10, x) for x in range(5, 19)] + [(11, 17)]
    graph.add_edge(0, 1, skeleton_path=np.array(path))
    set_edge_lengths(graph)
    radius_map = np.where(label, 2.0, 0.0)
    _extend_to_face(graph, 1, radius_map)
    assert tuple(graph.nodes[1]["center"]) == (10, 19)
    assert not find_repeated_voxels(graph)
    assert not find_inconsistent_edges(graph)


def _manual_graph(centers, paths):
    graph = nx.MultiGraph()
    for node, center in centers.items():
        graph.add_node(node, center=np.array(center))
    for (u, v), path in paths.items():
        graph.add_edge(u, v, skeleton_path=np.array(path))
    set_edge_lengths(graph)
    return graph


def _fork_at_a_cut_end():
    """A vessel 10 voxels wide (columns 20-29) cut by the top side, whose skeleton ends with a fork
    at row 8: arm 2 goes to column 21, arm 3 to column 27, and edge 0-1 runs down the vessel."""
    label = np.zeros((40, 50), bool)
    label[0:31, 20:30] = True
    graph = _manual_graph({0: (8, 24), 1: (29, 24), 2: (1, 21), 3: (1, 27)},
                          {(0, 1): [(r, 24) for r in range(9, 29)],
                           (0, 2): [(7, 23), (6, 23), (5, 22), (4, 22), (3, 21), (2, 21)],
                           (0, 3): [(7, 25), (6, 25), (5, 26), (4, 26), (3, 27), (2, 27)]})
    return graph, label


def test_one_arm_of_a_fork_at_a_cut_end_owns_the_crossing():
    # the label map gives columns 20-23 of the top row to arm 2 and 24-29 to arm 3
    graph, label = _fork_at_a_cut_end()
    assert crossing_owner_tips(graph, label) == {3}


def test_a_spur_sharing_the_crossing_of_a_vessel_is_not_marked():
    # the vessel's own leaf (tip 2, along column 24) holds columns 20-27 of the top row; a spur
    # into a bump on its right (tip 3) holds columns 28-33
    label = np.zeros((40, 50), bool)
    label[0:31, 20:30] = True
    label[0:5, 30:34] = True
    graph = _manual_graph({0: (8, 24), 1: (29, 24), 2: (1, 24), 3: (3, 32)},
                          {(0, 1): [(r, 24) for r in range(9, 29)],
                           (0, 2): [(r, 24) for r in range(7, 1, -1)],
                           (0, 3): [(7, 25), (6, 26), (5, 27), (4, 28), (4, 29), (3, 30), (3, 31)]})
    assert crossing_owner_tips(graph, label) == {2}


def test_two_arms_leaving_through_separate_crossings_are_both_marked():
    img = draw((1, 60, 80), [((0, 30, 40), (0, -5, 25)), ((0, 30, 40), (0, -5, 55)),
                             ((0, 30, 40), (0, 55, 40))], 3)[0]
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(img)), img).graph
    tips = crossing_owner_tips(graph, img)
    leaves = {n: graph.nodes[n]["center"] for n in _leaves(graph)}
    assert {n for n in leaves if leaves[n][0] < 10} == tips       # the two arms, not the stem
    assert len(tips) == 2


def test_a_crossing_goes_to_the_edge_holding_most_of_it_then_to_the_longer_path():
    lengths = {1: 9.0, 2: 4.0, 3: 6.0}
    assert _crossing_owner(np.array([0, 3, 5, 4]), lengths.get) == 2
    assert _crossing_owner(np.array([0, 3, 5, 5]), lengths.get) == 3
    assert _crossing_owner(np.array([0, 3, 5, 5]), {2: 6.0, 3: 6.0}.get) == 2


def test_prune_bulges_does_not_judge_the_marked_leaves():
    # unmarked, the fork's arm 2 is a blunt bulge (bulge size 0.97) and is removed
    graph, label = _fork_at_a_cut_end()
    radius_map = vessel_radius_map(label)
    for marked, removed_tips in (((), [2]), ((2, 3), [])):
        marked_graph = graph.copy()
        nx.set_node_attributes(marked_graph, {tip: True for tip in marked}, "border")
        report = []
        _prune_bulges(marked_graph, label, radius_map, 1.5, 1.0, 6, True, report, 1.0, set())
        assert [tip for _, tip, *_ in report] == removed_tips
