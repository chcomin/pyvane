"""A ring that leaves a junction and comes back to it through a node of degree two is kept whole
when that node is merged, also when the two paths leave the junction through the same voxel of its
cluster (found on a real 2D projection, where the merge left a self-loop of one voxel).
"""

import networkx as nx
import numpy as np

from pyvane.graph.edit import merge_degree_two_nodes, set_edge_lengths
from pyvane.graph.validate import find_inconsistent_edges


def ring_graph() -> nx.MultiGraph:
    """Junction 0 (cluster of two voxels, center (5, 6)) with two vessels (to nodes 2 and 3) and a
    ring around a hole through node 1 (center (5, 0)); both ring paths leave the junction through
    its cluster voxel (5, 5).
    """
    graph = nx.MultiGraph(image_shape=(12, 14))
    graph.add_node(0, center=np.array([5, 6]), skeleton_voxels=np.array([[5, 6], [5, 5]]))
    graph.add_node(1, center=np.array([5, 0]), skeleton_voxels=np.array([[5, 0]]))
    graph.add_node(2, center=np.array([5, 12]), skeleton_voxels=np.array([[5, 12]]))
    graph.add_node(3, center=np.array([10, 6]), skeleton_voxels=np.array([[10, 6]]))
    graph.add_edge(0, 1, skeleton_path=np.array([[5, 5], [4, 4], [3, 3], [3, 2], [4, 1]]))
    graph.add_edge(0, 1, skeleton_path=np.array([[5, 5], [6, 4], [7, 3], [7, 2], [6, 1]]))
    graph.add_edge(0, 2, skeleton_path=np.array([[5, x] for x in range(7, 12)]))
    graph.add_edge(0, 3, skeleton_path=np.array([[y, 6] for y in range(6, 10)]))
    set_edge_lengths(graph)
    return graph


def test_merged_ring_is_kept_whole():
    graph = ring_graph()
    merge_degree_two_nodes(graph)
    assert 1 not in graph and graph.number_of_edges(0, 0) == 1
    path = {tuple(p) for p in np.asarray(graph[0][0][0]["skeleton_path"]).tolist()}
    ring = {(4, 4), (3, 3), (3, 2), (4, 1), (5, 0), (6, 1), (7, 2), (7, 3), (6, 4)}
    assert ring <= path
    assert not find_inconsistent_edges(graph)


def test_paths_leaving_the_merged_node_the_same_way_are_joined_without_the_return():
    # node 1 between nodes 0 and 2; both paths reach it through its cluster voxel (0, 5)
    graph = nx.MultiGraph(image_shape=(3, 12))
    graph.add_node(0, center=np.array([1, 0]), skeleton_voxels=np.array([[1, 0]]))
    graph.add_node(1, center=np.array([0, 6]), skeleton_voxels=np.array([[0, 6], [1, 5]]))
    graph.add_node(2, center=np.array([1, 11]), skeleton_voxels=np.array([[1, 11]]))
    graph.add_edge(0, 1, skeleton_path=np.array([[1, x] for x in range(1, 6)]))
    graph.add_edge(1, 2, skeleton_path=np.array([[1, x] for x in range(5, 11)]))
    set_edge_lengths(graph)
    merge_degree_two_nodes(graph)
    path = np.asarray(graph[0][2][0]["skeleton_path"]).tolist()
    assert path == [[1, x] for x in range(1, 11)]
