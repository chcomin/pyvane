"""Nodes formed by merging junctions are marked ``merged`` (max_bridge_length)."""

from conftest import draw_tubes as draw
from conftest import pyvane2_graph

from pyvane.skeletonization import skeletonize


def _oblique_crossing():
    """Two vessels crossing at 45 degrees in the same plane: the thinning splits the crossing
    into two junctions joined by a short edge."""
    return draw((24, 80, 80), [((12, 40, 8), (12, 40, 72)), ((12, 17, 17), (12, 63, 63))], 3)


def _junctions(graph):
    return [n for n in graph.nodes if graph.degree(n) >= 3]


def test_merged_crossing_is_marked():
    img = _oblique_crossing()
    graph = pyvane2_graph(skeletonize(img), img)
    (junction,) = _junctions(graph)
    assert graph.nodes[junction]["merged"] is True
    assert all(graph.nodes[n]["merged"] is False for n in graph.nodes if n != junction)


def test_no_merge_marks_nothing():
    img = _oblique_crossing()
    graph = pyvane2_graph(skeletonize(img), img, max_bridge_length=0)
    assert len(_junctions(graph)) == 2
    assert not any(merged for _, merged in graph.nodes(data="merged"))
