"""The graph lies in the label: node centers and the path voxels that join edges to them are
taken from the skeleton or the label, not drawn as straight lines."""

import networkx as nx
import numpy as np
import pytest
from conftest import draw_tubes as draw

from pyvane.graph.build import _graph_from_skeleton, _remove_clusters
from pyvane.graph.edit import set_edge_lengths
from pyvane.graph.paths import (
    arc_length,
    cumulative_lengths,
    index_back_along,
    without_retracing,
    path_length,
    shortest_voxel_path,
    step_lengths,
)
from pyvane.graph.validate import find_inconsistent_edges, find_repeated_voxels
from pyvane.refinement.junctions import _collapse_junctions
from pyvane.skeletonization import skeletonize


def _graph_voxels(graph):
    """Node centers and path voxels of a graph."""
    n_dims = len(next(iter(graph.nodes(data="center")))[1])
    parts = [np.atleast_2d(c) for _, c in graph.nodes(data="center")]
    parts += [np.asarray(d["skeleton_path"]).reshape(-1, n_dims) for *_, d in graph.edges(data=True)]
    return np.vstack(parts).astype(int)


def test_shortest_voxel_path_goes_around_a_wall():
    wall = {(y, 5) for y in range(0, 9)}
    path = shortest_voxel_path((4, 0), lambda p: p == (4, 10),
                               lambda p: 0 <= p[0] < 12 and 0 <= p[1] < 12 and p not in wall)
    assert tuple(path[0]) == (4, 0) and tuple(path[-1]) == (4, 10)
    assert not {tuple(p) for p in path} & wall
    assert (np.abs(np.diff(path, axis=0)).max(axis=1) == 1).all()


def test_shortest_voxel_path_without_a_way():
    assert shortest_voxel_path((0, 0), lambda p: p == (0, 3), lambda p: p == (0, 1)) is None


def test_without_retracing_drops_a_way_out_and_back():
    # x c1 c2 n c2 c1 y: the path walks into a cluster and back out the same way
    points = np.array([(0, 0), (0, 1), (1, 1), (2, 1), (1, 1), (0, 1), (0, 2)])
    assert without_retracing(points).tolist() == [[0, 0], [0, 1], [0, 2]]


def test_without_retracing_drops_a_repeated_voxel():
    points = np.array([(0, 0), (0, 1), (0, 1), (0, 2)])
    assert without_retracing(points).tolist() == [[0, 0], [0, 1], [0, 2]]


def test_without_retracing_drops_a_corner_cut_back():
    # the path overshoots and comes back diagonally: three voxels adjacent to each other
    points = np.array([(0, 0), (0, 1), (0, 2), (1, 1), (0, 1), (0, 2), (0, 3)])
    assert without_retracing(points).tolist() == [[0, 0], [0, 1], [0, 2], [0, 3]]


def test_without_retracing_keeps_a_ring():
    # a ring around a hole that closes on the voxel it started from
    ring = [(1, 0), (0, 1), (0, 2), (1, 3), (2, 2), (2, 1), (1, 0)]
    assert without_retracing(np.array(ring)).tolist() == [list(p) for p in ring]


def test_cluster_removal_keeps_the_graph_on_the_skeleton():
    """Crossing and branching tubes: junction clusters of several voxels, whose mean is not
    always one of them."""
    img = draw((24, 80, 80), [((12, 40, 8), (12, 40, 72)), ((12, 17, 17), (12, 63, 63)),
                              ((4, 10, 60), (20, 70, 30))], 3)
    skel = skeletonize(img)
    graph = _remove_clusters(_graph_from_skeleton(skel))
    voxels = _graph_voxels(graph)
    assert skel[tuple(voxels.T)].all()
    assert not find_inconsistent_edges(graph)
    assert not find_repeated_voxels(graph)


def test_collapse_merges_at_the_middle_of_a_bent_bridge():
    """Two junctions joined by an L-shaped bridge: the midpoint of their centers is outside
    the label; the merged node is the corner of the bridge, halfway along it."""
    centers = {0: (5, 10, 10), 1: (5, 20, 20), 2: (5, 0, 10), 3: (5, 10, 0),
               4: (5, 30, 20), 5: (5, 20, 30)}
    bridge = [(5, 10, x) for x in range(11, 21)] + [(5, y, 20) for y in range(11, 20)]
    graph = nx.MultiGraph()
    graph.graph["is_2d"] = False
    for n, c in centers.items():
        graph.add_node(n, center=np.array(c, np.int32))
    graph.add_edge(0, 1, skeleton_path=np.array(bridge, np.int32))
    for u, v in [(0, 2), (0, 3), (1, 4), (1, 5)]:
        a, b = np.array(centers[u]), np.array(centers[v])
        steps = np.abs(b - a).max()
        line = [a + (b - a) * t // steps for t in range(1, steps)]
        path = np.array(line if u < v else line[::-1], np.int32)
        graph.add_edge(u, v, skeleton_path=path)
    set_edge_lengths(graph)
    label = np.zeros((10, 32, 32), bool)
    label[tuple(_graph_voxels(graph).T)] = True
    radius_map = np.where(label, 10.0, 0.0)

    assert _collapse_junctions(graph, radius_map)
    assert 1 not in graph
    assert tuple(graph.nodes[0]["center"]) == (5, 10, 20)
    assert label[tuple(_graph_voxels(graph).T)].all()
    assert not find_inconsistent_edges(graph)
    assert not find_repeated_voxels(graph)


def test_index_back_along_measures_the_arc_length():
    straight = np.array([(0, x) for x in range(10)])
    diagonal = np.array([(i, i) for i in range(10)])
    assert index_back_along(straight, 4) == 5
    assert index_back_along(diagonal, 4) == 6       # two diagonal steps are 2.83, three 4.24
    assert index_back_along(diagonal, 100) == 0
    assert index_back_along(straight, 0) == 9


def test_one_polyline_length_for_voxels_and_points():
    points = np.array([(0, 0, 0), (0, 1, 1), (2, 1, 1)])
    assert np.allclose(step_lengths(points), [2 ** 0.5, 2.0])
    assert path_length(points, (0.5, 1.0, 1.0)) == pytest.approx(2 ** 0.5 + 1.0)
    assert path_length(points) == path_length(points.astype(float))
    assert np.allclose(cumulative_lengths(points), [0.0, 2 ** 0.5, 2 ** 0.5 + 2.0])
    assert cumulative_lengths(points)[-1] == path_length(points)
    graph = nx.MultiGraph()
    graph.add_node(0, center=points[0])
    graph.add_node(1, center=np.array([2.0, 1.0, 1.5]))      # a center between voxels is kept as is
    assert arc_length(graph, points[1:2], 1, 0) == pytest.approx(2 ** 0.5 + 4.25 ** 0.5)
