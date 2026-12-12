"""The two optional refinement steps: BridgeGaps (2D and 3D) and SplitCrossings (2D only)."""

import networkx as nx
import numpy as np
import pytest

from pyvane import refinement as ref
from pyvane.graph import build
from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.graph.validate import check_graph
from pyvane.skeletonization import skeletonize


def band(shape, a, b, half_width):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    p, a, b = np.stack([yy, xx], -1).astype(float), np.asarray(a, float), np.asarray(b, float)
    t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * (b - a)), axis=-1) <= half_width


def refined(label, refiner, spacing=None):
    return refiner.run(build(skeletonize(label, method="lee")), label, spacing=spacing)


def no_path_errors(graph, label):
    return [p for p in check_graph(graph, label, min_fraction_inside=0.5) if "degree" not in p[1]]


def test_bridge_gaps_joins_facing_tips_in_2d():
    label = band((41, 121), (20, 2), (20, 52), 3) | band((41, 121), (20, 66), (20, 118), 3)
    result = refined(label, ref.default(2))
    assert nx.number_connected_components(result.graph) == 1
    joins = [d for d in result.decisions if d.action == "join_tips"]
    assert len(joins) == 1 and joins[0].value <= joins[0].threshold == 6.0
    # the bridge is merged with the two vessels into one edge, which keeps the mark
    ((*_, data),) = result.graph.edges(data=True)
    assert data["bridge"] and not label[tuple(data["skeleton_path"].T)].all()
    assert not [p for p in check_graph(result.graph, label) if "degree" not in p[1]]


def test_merged_edges_keep_the_flags():
    graph = nx.MultiGraph()
    for node, x in enumerate([0, 4, 8, 12]):
        graph.add_node(node, center=np.array([0, x]))
    graph.add_edge(0, 1, skeleton_path=np.array([(0, 1), (0, 2), (0, 3)]), bridge=True)
    graph.add_edge(1, 2, skeleton_path=np.array([(0, 5), (0, 6), (0, 7)]))
    graph.add_edge(2, 3, skeleton_path=np.array([(0, 9), (0, 10), (0, 11)]), crossing=True)
    merge_degree_two_nodes(graph)
    ((*_, data),) = graph.edges(data=True)
    assert data["bridge"] and data["crossing"]


def test_bridge_gaps_joins_facing_tips_in_3d(draw):
    label = draw((20, 40, 120), [((10, 20, 4), (10, 20, 50)), ((10, 20, 64), (10, 20, 114))], 3)
    result = refined(label, ref.default(3), spacing=(1.3, 0.9, 0.9))
    assert nx.number_connected_components(result.graph) == 1


def test_bridge_gaps_leaves_tips_that_do_not_face_each_other():
    label = band((81, 121), (20, 2), (20, 52), 3) | band((81, 121), (60, 66), (60, 118), 3)
    result = refined(label, ref.default(2))
    assert nx.number_connected_components(result.graph) == 2


def test_split_crossings_splits_an_x_into_two_vessels():
    label = band((81, 81), (40, 2), (40, 78), 3) | band((81, 81), (2, 30), (78, 50), 3)
    plain = refined(label, ref.default(2)).graph
    assert any(plain.degree(n) >= 3 for n in plain.nodes)
    result = refined(label, ref.default(2).insert(ref.SplitCrossings(), before="BridgeGaps"))
    graph = result.graph
    assert not any(graph.degree(n) >= 3 for n in graph.nodes)
    assert nx.number_connected_components(graph) == 2
    assert sum(d.get("crossing", False) for *_, d in graph.edges(data=True)) == 2
    assert [d.action for d in result.decisions if d.step == "SplitCrossings"] == ["split_crossing"]
    assert not no_path_errors(graph, label)


def test_split_crossings_leaves_a_t_junction():
    label = band((81, 81), (40, 2), (40, 78), 3) | band((81, 81), (40, 40), (78, 40), 3)
    result = refined(label, ref.default(2).insert(ref.SplitCrossings(), before="BridgeGaps"))
    assert not [d for d in result.decisions if d.step == "SplitCrossings"]
    assert any(result.graph.degree(n) == 3 for n in result.graph.nodes)


def test_split_crossings_raises_in_3d(draw):
    label = draw((20, 40, 40), [((10, 20, 4), (10, 20, 36))], 3)
    with pytest.raises(ValueError, match="SplitCrossings"):
        refined(label, ref.default(3).add_final(ref.SplitCrossings()))
