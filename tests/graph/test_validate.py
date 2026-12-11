"""The refiner's callback and the invariants of check_graph."""

from pathlib import Path

import networkx as nx
import numpy as np
from conftest import knob_refiner
from PIL import Image

from pyvane.graph import build
from pyvane.graph.validate import check_graph, find_repeated_voxels
from pyvane.skeletonization import skeletonize

STEPS = ["MergeDegreeTwo", "RemoveContacts", "PruneSpurs", "CollapseJunctions", "MergeTunnels"]


def _raw():
    bin_img = np.array(Image.open(Path(__file__).parent / "12749_segmented.png")) > 0
    return bin_img, build(skeletonize(bin_img, method="skimage"))


def test_callback_reports_every_step_and_the_graph_stays_valid():
    bin_img, raw = _raw()
    calls = []

    def cb(step, graph, decisions):
        calls.append((step, bool(decisions)))
        # between steps degree-2 nodes may exist (they are merged at the start of each pass)
        assert check_graph(graph, bin_img, allow_degree_two=True, min_inside=0.0) == []

    result = knob_refiner(2).run(raw, bin_img, callback=cb)
    names = [c[0] for c in calls]
    assert names == STEPS * result.passes + ["MarkBorder"] and result.passes >= 2
    # the last pass changes nothing
    assert not any(c[1] for c in calls[-len(STEPS) - 1:-1])
    assert check_graph(result.graph, bin_img, min_inside=0.0) == []


def test_callback_does_not_change_the_result():
    bin_img, raw = _raw()
    a = knob_refiner(2).run(raw, bin_img).graph
    b = knob_refiner(2).run(raw, bin_img, callback=lambda *args: None).graph

    def summary(g):
        nodes = {n: tuple(c) for n, c in g.nodes(data="center")}
        edges = sorted((min(u, v), max(u, v), round(d["length"], 6), tuple(map(tuple, d["path"])))
                       for u, v, d in g.edges(data=True))
        return nodes, edges

    assert summary(a) == summary(b)


def test_check_graph_finds_violations():
    g = nx.MultiGraph()
    g.add_node(0, center=np.array([1, 1, 1]))
    g.add_node(1, center=np.array([1, 1, 5]))
    g.add_node(2, center=np.array([1, 5, 5]))
    g.add_node(3, center=np.array([9, 9, 9]))
    path = np.array([[1, 1, 2], [1, 1, 3], [1, 1, 4]])
    g.add_edge(0, 1, path=path, length=4.0)
    g.add_edge(1, 2, path=np.array([[1, 2, 5], [1, 3, 5], [1, 4, 5]]), length=-1.0)
    img = np.zeros((10, 10, 10), bool)
    img[1, 1, 1:6] = True
    msgs = [m for _, m in check_graph(g, img)]
    assert "isolated node" in msgs
    assert "degree-2 node" in msgs
    assert any(m.startswith("invalid length") for m in msgs)
    assert any("stored length" in m for m in msgs)
    assert "node center outside the mask" in msgs
    assert any("of the path is foreground" in m for m in msgs)
    # a pure ring anchor is allowed
    r = nx.MultiGraph()
    r.add_node(0, center=np.array([0, 0, 0]))
    ring = np.array([[0, 1, 0], [1, 1, 0], [1, 0, 0]])
    from pyvane.graph.paths import compute_arc_length
    r.add_edge(0, 0, path=ring, length=0.0)
    r[0][0][0]["length"] = compute_arc_length(ring, 0, 0, r)
    assert check_graph(r) == []


def test_find_repeated_voxels():
    g = nx.MultiGraph()
    for n, c in enumerate([(1, 1, 1), (1, 1, 5), (1, 5, 5), (1, 5, 5), (5, 5, 5)]):
        g.add_node(n, center=np.array(c))
    g.add_edge(0, 1, path=np.array([[1, 1, 2], [1, 1, 3], [1, 1, 4]]))              # valid
    g.add_edge(1, 2, path=np.array([[1, 2, 5], [1, 3, 5], [1, 2, 5], [1, 3, 5], [1, 4, 5]]))
    g.add_edge(2, 3, path=np.zeros((0, 3), int))                                     # same center
    g.add_edge(4, 3, path=np.array([[5, 5, 5], [4, 5, 5], [3, 5, 5], [2, 5, 5]]))    # has 4's center
    g.add_edge(0, 0, path=np.array([[0, 1, 1], [0, 0, 1], [1, 0, 1]]))               # ring: valid
    assert sorted(edge for edge, _ in find_repeated_voxels(g)) == [(1, 2, 0), (2, 3, 0),
                                                                    (3, 4, 0)]
