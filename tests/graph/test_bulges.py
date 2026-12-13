import networkx as nx
import numpy as np
import pytest

from pyvane.graph.build import build
from pyvane.metrics.surface import measure_surface
from pyvane.refinement import MergeDegreeTwo, PruneBulges, Refiner
from pyvane.refinement.bulges import bulge_size
from pyvane.refinement.projection import junction_leaves
from pyvane.skeletonization.lee import skeletonize


def _leaf_graph(parent, tip):
    """A leaf from node ``parent`` at (0, 0) to node ``tip`` at (0, 6), path (0, 1)..(0, 5)."""
    graph = nx.MultiGraph()
    graph.add_node(parent, center=np.array([0, 0]))
    graph.add_node(tip, center=np.array([0, 6]))
    path = np.array([(0, x) for x in range(1, 6)])
    stored = path if parent < tip else path[::-1]      # stored from the node of smaller index
    graph.add_edge(parent, tip, skeleton_path=stored)
    return graph, graph[parent][tip][0]


@pytest.mark.parametrize("parent,tip", [(0, 1), (1, 0)])
def test_bulge_size_formula(parent, tip):
    graph, data = _leaf_graph(parent, tip)
    # per point, from the parent side (0, 1) to the tip side (0, 5)
    inner = np.array([True, True, False, False, False])
    measures = {"min_radius_vox": np.array([9, 9, 9, 9, 2.0]),
                "mean_radius_vox": np.array([3, 3, 2, 2, 2.0]),
                "inner": inner, "surface_count": np.ones(5, int)}
    if parent > tip:
        measures = {k: v[::-1] for k, v in measures.items()}
    # length 6; the first inner point from the tip is (0, 2): inner length 2; tip radius 2;
    # mean radius 12 / 5
    assert bulge_size(graph, tip, parent, data, measures) == pytest.approx((6 - 2 + 2) / 2.4)


def test_bulge_size_counts_the_whole_leaf_as_inner_when_the_point_next_to_the_tip_is_inner():
    graph, data = _leaf_graph(0, 1)
    measures = {"min_radius_vox": np.full(5, 1.5), "mean_radius_vox": np.full(5, 2.0),
                "inner": np.array([False, False, False, False, True]),
                "surface_count": np.ones(5, int)}
    assert bulge_size(graph, 1, 0, data, measures) == pytest.approx(1.5 / 2.0)


def test_a_leaf_without_surface_voxels_has_bulge_minus_one():
    graph, data = _leaf_graph(0, 1)
    measures = {"min_radius_vox": np.full(5, np.nan), "mean_radius_vox": np.full(5, np.nan),
                "inner": np.zeros(5, bool), "surface_count": np.zeros(5, int)}
    assert bulge_size(graph, 1, 0, data, measures) == -1.0


def _capsule(shape, start, end, radius):
    rows, cols = np.indices(shape)
    p = np.stack([rows, cols], -1).astype(float)
    a, b = np.asarray(start, float), np.asarray(end, float)
    t = np.clip(((p - a) @ (b - a)) / max((b - a) @ (b - a), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * (b - a)), axis=-1) <= radius


def _loop_with_bump(bump_height):
    """A closed rectangular loop of vessels of radius 4 with a bump of radius 3 on its top side,
    reaching ``bump_height`` voxels beyond the vessel's surface."""
    shape = (170, 170)
    corners = [(60, 20), (60, 150), (150, 150), (150, 20), (60, 20)]
    label = np.zeros(shape, bool)
    for a, b in zip(corners[:-1], corners[1:]):
        label |= _capsule(shape, a, b, 4)
    label |= _capsule(shape, (60, 85), (60 - 4 - bump_height + 3, 85), 3)
    return label


def _leaf_bulges(label):
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(label)), label).graph
    measures = measure_surface(graph, label)
    sizes = {}
    for tip, parent, data in junction_leaves(graph):
        key = next(k for k, d in graph[tip][parent].items() if d is data)
        tip_center = tuple(int(c) for c in graph.nodes[tip]["center"])
        sizes[tip_center] = bulge_size(graph, tip, parent, data,
                                       measures[(min(tip, parent), max(tip, parent), key)])
    return sizes


def test_bulge_sizes_of_bumps_grow_with_their_height_and_match_voreen():
    # Voreen (Drees et al.) on the same shapes: the 6 voxel bump is removed at 1.0, the 10 voxel
    # one kept at 1.5 and removed at 3, the 18 voxel one kept at 3; corner spurs removed at 1.0
    by_height = {}
    for height in (6, 10, 18):
        sizes = _leaf_bulges(_loop_with_bump(height))
        bump = [s for tip, s in sizes.items() if tip[0] < 60]
        corner = [s for tip, s in sizes.items() if tip[0] > 140]
        assert len(bump) == 1 and len(corner) == 1
        by_height[height] = bump[0]
        assert corner[0] < 1
    assert by_height[6] < 1 < 1.5 < by_height[10] < 3 < by_height[18]


def test_prune_bulges_removes_the_small_bumps_and_records_their_size():
    label = _loop_with_bump(10)
    raw = build(skeletonize(label))
    for threshold, bump_kept in ((1.5, True), (3.0, False)):
        refiner = Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges(threshold)), final_steps=())
        result = refiner.run(raw.copy(), label)
        tips = [tuple(result.graph.nodes[n]["center"]) for n in result.graph.nodes
                if result.graph.degree(n) == 1]
        assert any(t[0] < 60 for t in tips) == bump_kept
        assert not any(t[0] > 140 for t in tips)          # the corner spur goes
        removed = [d for d in result.decisions if d.step == "PruneBulges" and d.action == "remove_leaf"]
        assert removed and all(d.value < threshold == d.threshold for d in removed)


def test_a_spur_on_a_lone_loop_is_removed():
    # the loop is a single edge from the spur's node back to it: the node has degree 3
    label = _loop_with_bump(0)
    refiner = Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges(1.0)), final_steps=())
    graph = refiner.run(build(skeletonize(label)), label).graph
    assert not [n for n in graph.nodes if graph.degree(n) == 1]
    assert graph.number_of_edges() == 1
