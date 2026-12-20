"""MergeJunctionClusters: junctions joined by edges of a single path voxel are merged into one node,
in 2D only, and a junction made by a merge is not linked again."""

import networkx as nx
import numpy as np
import pytest

from pyvane import refinement as ref
from pyvane.graph.edit import add_path_edge
from pyvane.graph.validate import find_inconsistent_edges
from pyvane.refinement.junctions import _merge_junction_clusters, junction_clusters


def _diagonal(start, end):
    """The voxels strictly between two points on a diagonal or a straight line."""
    start, end = np.asarray(start), np.asarray(end)
    steps = int(np.abs(end - start).max())
    return np.array([start + (end - start) * i // steps for i in range(1, steps)])


def split_crossing(gap):
    """An X whose crossing the thinning split into two junctions, 0 at (10, 10) and 1 at
    (10, 10 + gap), joined by a straight edge; each junction has two arms to an end."""
    graph = nx.MultiGraph()
    centers = {0: (10, 10), 1: (10, 10 + gap), 2: (2, 2), 3: (18, 2), 4: (2, 10 + gap + 8),
               5: (18, 10 + gap + 8)}
    for node, center in centers.items():
        graph.add_node(node, center=np.array(center), skeleton_voxels=np.array([center]))
    add_path_edge(graph, 0, 1, _diagonal(centers[0], centers[1]))
    for junction, ends in ((0, (2, 3)), (1, (4, 5))):
        for end in ends:
            add_path_edge(graph, junction, end, _diagonal(centers[junction], centers[end]))
    return graph


def test_a_split_crossing_becomes_one_node_of_degree_four():
    graph = split_crossing(gap=2)
    assert _merge_junction_clusters(graph)
    (merged,) = [n for n in graph if graph.degree(n) >= 3]
    assert merged == 0 and graph.degree(0) == 4 and graph.nodes[0]["merged"]
    assert tuple(graph.nodes[0]["center"]) == (10, 11)       # the middle of the cluster's voxels
    assert not find_inconsistent_edges(graph)


def test_junctions_farther_apart_than_one_path_voxel_are_kept():
    graph = split_crossing(gap=3)                            # the edge is 3 voxels long
    assert not _merge_junction_clusters(graph)
    assert sum(graph.degree(n) >= 3 for n in graph) == 2


def test_the_link_length_includes_one_straight_and_one_diagonal_step():
    graph = split_crossing(gap=2)
    graph.nodes[1]["center"] = np.array([11, 12])               # one step from (10, 11) is diagonal
    clusters = junction_clusters(graph)
    assert len(clusters) == 1 and clusters[0]["nodes"] == {0, 1}
    assert clusters[0]["links"][0][3] == pytest.approx(1 + np.sqrt(2))


def test_another_edge_between_the_two_junctions_becomes_a_loop():
    graph = split_crossing(gap=2)
    add_path_edge(graph, 0, 1, np.array([[9, 10], [8, 11], [9, 12]]))   # around (9, 11)
    _merge_junction_clusters(graph)
    assert graph.number_of_edges(0, 0) == 1 and graph.degree(0) == 6
    assert not find_inconsistent_edges(graph)


def test_a_junction_made_by_a_merge_is_not_linked_again():
    graph = split_crossing(gap=2)
    graph.nodes[1]["merged"] = True
    assert junction_clusters(graph) == []


def test_the_step_is_2d_and_collapse_junctions_3d():
    ref.default(2).insert(ref.MergeJunctionClusters(), before="BridgeGaps").check(2)
    with pytest.raises(ValueError):
        ref.default(3).add_final(ref.MergeJunctionClusters()).check(3)
    with pytest.raises(ValueError):
        ref.default(2).add_final(ref.CollapseJunctions()).check(2)
