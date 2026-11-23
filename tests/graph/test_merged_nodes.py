"""Nodes formed by merging junctions are marked ``merged`` (junction_reach)."""

import pytest
from conftest import draw_tubes as draw

from pyvane.graph.creation import create_graph
from pyvane.skeletonization import lee


def _oblique_crossing():
    """Two vessels crossing at 45 degrees in the same plane: the thinning splits the crossing
    into two junctions joined by a short edge."""
    return draw((24, 80, 80), [((12, 40, 8), (12, 40, 72)), ((12, 17, 17), (12, 63, 63))], 3)


def _junctions(graph):
    return [n for n in graph.nodes if graph.degree(n) >= 3]


@pytest.mark.parametrize("method", ["refine", "scaled"])
def test_merged_crossing_is_marked(method):
    img = _oblique_crossing()
    graph = create_graph(lee.skeletonize(img, method="fixed"), img, method=method)
    (junction,) = _junctions(graph)
    assert graph.nodes[junction]["merged"] is True
    assert all(graph.nodes[n]["merged"] is False for n in graph.nodes if n != junction)


def test_no_merge_marks_nothing():
    img = _oblique_crossing()
    graph = create_graph(lee.skeletonize(img, method="fixed"), img, junction_reach=0)
    assert len(_junctions(graph)) == 2
    assert not any(merged for _, merged in graph.nodes(data="merged"))
