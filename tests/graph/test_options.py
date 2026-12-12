"""The two optional refinement steps: BridgeGaps (2D and 3D) and SplitCrossings (2D only)."""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from PIL import Image

from pyvane import refinement as ref
from pyvane.graph import build
from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.graph.validate import check_graph
from pyvane.refinement.crossings import _center_voxel, _join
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
    result = refined(label, ref.default(3), spacing=(0.9, 0.9, 0.9))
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


def test_crossing_joins_keep_to_the_label():
    """A straight join that would cut the corner of an L goes around it through the label."""
    label = np.zeros((12, 12), bool)
    label[2:5, 2:10] = True
    label[2:10, 7:10] = True
    joined = _join(np.array([3, 2]), np.array([9, 8]), label).astype(int)
    assert label[tuple(joined.T)].all()
    assert tuple(joined[0]) == (3, 2) and tuple(joined[-1]) == (9, 8)
    assert (np.abs(np.diff(joined, axis=0)).max(axis=1) == 1).all()
    straight = _join(np.array([3, 2]), np.array([3, 9]), label)
    assert (straight == [(3, x) for x in range(2, 10)]).all()
    assert tuple(_center_voxel(np.array([6.0, 4.0]), label, 3.0)) == (4, 4)   # outside: nearest
    assert tuple(_center_voxel(np.array([3.2, 4.4]), label, 3.0)) == (3, 4)   # inside: rounded


def test_split_crossings_keeps_the_graph_in_the_label():
    label = np.asarray(Image.open(Path(__file__).parent / "test_image_large_3.png"))
    label = (label[..., 0] if label.ndim == 3 else label) > 0
    result = refined(label, ref.default(2).insert(ref.SplitCrossings(), before="BridgeGaps"))
    assert any(d.action == "split_crossing" for d in result.decisions)
    assert not [p for p in check_graph(result.graph, label) if "degree" not in p[1]]
