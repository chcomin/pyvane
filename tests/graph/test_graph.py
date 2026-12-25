from pathlib import Path

import networkx as nx
import numpy as np
from conftest import pyvane2_refiner
from PIL import Image

from pyvane import metrics
from pyvane.graph import build, map_label_to_centerline, to_simple_graph
from pyvane.skeletonization import skeletonize


def check_graph_artifacts(graph, return_ids=True):
    stats = {
        "is_multigraph_class": graph.is_multigraph(),
        "self_loop_count": nx.number_of_selfloops(graph),
        "multi_edge_count": graph.number_of_edges() - len(set(graph.edges())),
        "zero_degree_count": sum(1 for node in graph.nodes() if graph.degree(node) == 0)
    }

    if not return_ids:
        return stats
    
    self_loop_ids = list(nx.selfloop_edges(graph, keys=True))
    
    # 1. Identify pairs (u, v) that have more than one edge
    parallel_pairs = [(u, v) for u, v in graph.edges(keys=False) if graph.number_of_edges(u, v) > 1]

    # 2. Get the unique set of these pairs (to avoid duplicates from the edge list)
    unique_parallel_pairs = {tuple(sorted(pair)) for pair in parallel_pairs}

    # 3. Get the full (u, v, key) IDs for every parallel edge
    parallel_edge_ids = []
    for u, v in unique_parallel_pairs:
        for key in graph[u][v]:
            parallel_edge_ids.append((u, v, key))

    stats = {**stats, "parallel_edge_ids": parallel_edge_ids, "self_loop_ids": self_loop_ids}

    return stats

def test_graph():

    bin_img = np.array(Image.open(Path(__file__).parent / "12749_segmented.png"))
    skel_img = skeletonize(bin_img, method="skimage")

    result = pyvane2_refiner(2).run(build(skel_img, keep_rings=False), bin_img)
    simple_graph = result.graph
    to_simple_graph(simple_graph)

    labeled_volume, centerline_of_id, _ = map_label_to_centerline(simple_graph, bin_img)
    assert centerline_of_id and (labeled_volume[bin_img > 0] > 0).mean() > 0.8
    metrics.measure_edges(simple_graph, bin_img > 0)

    stats = check_graph_artifacts(simple_graph, return_ids=False)
    
    has_degree_2 = any(d==2 for d in dict(simple_graph.degree()).values())
    assert not has_degree_2, "Graph should not have degree-2 nodes"

    assert stats["self_loop_count"] == 0, "Graph should not have self-loops"
    assert stats["multi_edge_count"] == 0, "Graph should not have multi-edges"
    assert stats["zero_degree_count"] == 0, "Graph should not have zero-degree nodes"

    for node in simple_graph.nodes():
        assert simple_graph.nodes[node]["radius"] > 0.0, f"Node {node} has non-positive radius"

    for u, v, key, data in simple_graph.edges(keys=True, data=True):
        assert len(data["skeleton_path"]) > 0, f"Edge ({u}, {v}, {key}) has empty path"
        assert data["skeleton_length_vox"] > 0.0, f"Edge ({u}, {v}, {key}) has non-positive length"
        # NaN inside the junction regions at the edge's ends; positive elsewhere
        radii = np.asarray(data["radii"], float)
        assert (radii[np.isfinite(radii)] > 0.0).all(), f"Edge ({u}, {v}, {key}) has non-positive radius"

if __name__ == "__main__":
    test_graph()
    print("All tests passed!")