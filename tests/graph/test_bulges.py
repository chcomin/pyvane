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


def _t_junction(branch_length, branch_radius=3, vessel_radius=4):
    """A horizontal vessel with a vertical branch going up from its middle, the branch's end
    ``branch_length`` voxels above the vessel's axis."""
    shape = (120, 121)
    label = _capsule(shape, (90, 10), (90, 110), vessel_radius)
    label |= _capsule(shape, (90, 60), (90 - branch_length, 60), branch_radius)
    return label


def _cut_bulges(label, corner_edges="any"):
    from pyvane.refinement.bulges import LeafMaps, cut_bulge
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(label)), label).graph
    maps = LeafMaps(graph, label)
    found = {}
    for tip, parent, data in junction_leaves(graph):
        key = next(k for k, d in graph[tip][parent].items() if d is data)
        found[tuple(int(c) for c in graph.nodes[tip]["center"])] = cut_bulge(
            graph, tip, parent, key, maps, corner_edges)
    return found


def test_cut_bulge_of_a_branch_is_measured_beyond_the_vessel_wall():
    # the branch leaves the vessel's wall at row 90 - 4 = 86; its label ends at row 90 - 30 - 3
    parts = _cut_bulges(_t_junction(30))
    (tip, branch), = [(t, p) for t, p in parts.items() if t[0] < 80]
    assert len(branch["corners"]) == 2
    # the corners are where the branch meets the vessel's wall, on each side of the branch
    assert all(abs(c[0] - 86) <= 2 for c in branch["corners"])
    assert abs(branch["cut_point"][0] - 86) <= 2
    # the length from the cut to the tip plus the tip stretch is the branch's height above the wall
    assert branch["length"] + branch["stretch"] == pytest.approx(90 - 4 - (90 - 30 - 3), abs=2)
    # the radius is the branch's, not inflated by the junction
    assert branch["radius"] == pytest.approx(3, abs=1)
    assert branch["bulge"] == pytest.approx((86 - 57) / 3, rel=0.2)


def test_cut_bulge_grows_with_the_branch_and_ranks_a_bump_below_a_branch():
    short = [p for t, p in _cut_bulges(_t_junction(8)).items() if t[0] < 85][0]["bulge"]
    long = [p for t, p in _cut_bulges(_t_junction(20)).items() if t[0] < 85][0]["bulge"]
    assert short < 2 < long


def test_cut_bulge_with_junction_corners_ignores_an_edge_away_from_the_junction():
    # both options agree on an isolated T junction
    any_edges = [p for t, p in _cut_bulges(_t_junction(20)).items() if t[0] < 85][0]
    junction = [p for t, p in _cut_bulges(_t_junction(20), "junction").items() if t[0] < 85][0]
    assert any_edges["bulge"] == pytest.approx(junction["bulge"])


def test_prune_bulges_with_the_cut_measure_keeps_the_branch_and_removes_the_bump():
    for length, kept in ((8, False), (30, True)):
        label = _t_junction(length)
        refiner = Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges(3.0, measure="cut")),
                          final_steps=())
        graph = refiner.run(build(skeletonize(label)), label).graph
        tips = [graph.nodes[n]["center"] for n in graph.nodes if graph.degree(n) == 1]
        assert any(t[0] < 85 for t in tips) == kept


def test_the_cut_measure_is_2d_only():
    from pyvane.refinement.bulges import LeafMaps, cut_bulge
    label = np.zeros((5, 20, 20), bool)
    label[2, 5:15, 10] = True
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([2, 5, 10]))
    graph.add_node(1, center=np.array([2, 14, 10]))
    graph.add_edge(0, 1, skeleton_path=np.array([(2, y, 10) for y in range(6, 14)]))
    with pytest.raises(ValueError):
        cut_bulge(graph, 1, 0, 0, None)


def test_cut_bulge_without_crossing_is_measured_from_the_cut_line():
    # the branch's centerline is cut short inside the vessel, so it never crosses the line between
    # the corners: the bulge is then the label's reach beyond that line
    from pyvane.refinement.bulges import LeafMaps, cut_bulge
    label = _t_junction(30)
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(label)), label).graph
    (tip, parent, data), = [leaf for leaf in junction_leaves(graph)
                            if graph.nodes[leaf[0]]["center"][0] < 80]
    key = next(k for k, d in graph[tip][parent].items() if d is data)
    path = np.asarray(data["skeleton_path"]).reshape(-1, 2)
    kept = path[path[:, 0] >= 87]        # the parent is at row 88, inside the vessel
    data["skeleton_path"] = kept if parent < tip else kept[::-1]
    graph.nodes[tip]["center"] = np.array([86, 60])
    parts = cut_bulge(graph, tip, parent, key, LeafMaps(graph, label))
    assert not parts["crossed"]
    assert parts["length"] == 0
    # the corners lie on the vessel's wall, near row 85; the branch's label ends at row 57
    assert parts["stretch"] == pytest.approx(85 - 57 + 0.5, abs=2)
    # no centerline point lies beyond the line: the radius is the half width of the bulge's mouth,
    # the branch's radius
    assert parts["radius"] == pytest.approx(3.5, abs=0.6)


def test_nearest_inside_goes_around_the_background():
    from pyvane.refinement.bulges import _nearest_inside
    # a U of one-voxel walls: the tops of its arms are 6 voxels apart in a straight line and
    # about 24 apart inside
    region = np.zeros((12, 7), bool)
    region[:, 0] = region[:, 6] = region[-1, :] = True
    sources = np.array([(0, 0), (11, 3)])
    distance, nearest = _nearest_inside(region, sources)
    assert nearest[0, 6] == 1                     # the bottom source is nearer inside the U
    # from (11, 3): two steps along the bottom, one diagonal, ten up the right arm
    assert distance[0, 6] == pytest.approx(2 + np.sqrt(2) + 10)
    assert distance[0, 0] == 0 and nearest[0, 0] == 0
    assert np.isinf(distance[5, 3]) and nearest[5, 3] == -1      # background
    # a source outside the image is ignored
    distance, nearest = _nearest_inside(region, np.array([(0, 0), (40, 40)]))
    assert nearest[0, 6] == 0


def test_cut_bulge_stretch_counts_only_the_label_beyond_the_tip():
    # the branch's centerline is extended to the end of its label, so the tip lies on the surface:
    # nothing of the label goes on beyond it, and the voxels beside the tip must not count
    from pyvane.refinement.bulges import LeafMaps, cut_bulge
    label = _t_junction(30)
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(label)), label).graph
    (tip, parent, data), = [leaf for leaf in junction_leaves(graph)
                            if graph.nodes[leaf[0]]["center"][0] < 80]
    key = next(k for k, d in graph[tip][parent].items() if d is data)
    path = np.asarray(data["skeleton_path"]).reshape(-1, 2)
    from_parent = path if parent < tip else path[::-1]
    end = int(graph.nodes[tip]["center"][0])
    extended = np.vstack([from_parent, [(row, 60) for row in range(end, 57, -1)]])
    data["skeleton_path"] = extended if parent < tip else extended[::-1]
    graph.nodes[tip]["center"] = np.array([57, 60])          # the label's top row
    parts = cut_bulge(graph, tip, parent, key, LeafMaps(graph, label))
    assert parts["stretch"] == pytest.approx(0.5)


def test_cut_bulge_stretch_ignores_voxels_nearer_the_line_than_the_tip():
    # the voxels given to the tip include some beside it; the top of the bulge must be one beyond
    # it (no farther from the tip than from the cut line), here straight ahead at the label's end
    from pyvane.refinement.bulges import LeafMaps, cut_bulge
    label = _t_junction(30)
    graph = Refiner(repeated_steps=(MergeDegreeTwo(),), final_steps=(),
                    record_decisions=False).run(build(skeletonize(label)), label).graph
    (tip, parent, data), = [leaf for leaf in junction_leaves(graph)
                            if graph.nodes[leaf[0]]["center"][0] < 80]
    key = next(k for k, d in graph[tip][parent].items() if d is data)
    parts = cut_bulge(graph, tip, parent, key, LeafMaps(graph, label))
    # with the tip at row 61 and the label's end at row 57, the top is straight beyond the tip
    assert parts["stretch"] == pytest.approx(61 - 57 + 0.5, abs=0.6)


def test_typical_radius_of_a_strip_is_its_half_width():
    from pyvane.refinement.bulges import typical_radius
    strip = np.zeros((40, 200), bool)
    strip[10:19, :] = True                  # 9 voxels wide: the surface lies 4.5 voxels from the axis
    assert typical_radius(strip) == pytest.approx(4.5, abs=0.1)
    assert typical_radius(np.zeros((5, 5), bool)) == 0


def test_prune_bulges_keeps_a_wide_bulge_that_is_tall_compared_with_the_vessels():
    # a short, wide branch (radius 7) on a vessel of radius 4: its bulge size is low (about 1.3),
    # but its height (about 9.5) is more than 1.5 typical radii of the label (about 5)
    from pyvane.refinement.bulges import MIN_CUT_BULGE_SIZE, MIN_SALIENT_HEIGHT
    label = _t_junction(10, branch_radius=7)
    for salient, kept in ((None, False), (MIN_SALIENT_HEIGHT, True)):
        step = PruneBulges(MIN_CUT_BULGE_SIZE, measure="cut", min_salient_height=salient)
        graph = Refiner(repeated_steps=(MergeDegreeTwo(), step), final_steps=()).run(
            build(skeletonize(label)), label).graph
        tips = [graph.nodes[n]["center"] for n in graph.nodes if graph.degree(n) == 1]
        assert any(t[0] < 85 for t in tips) == kept
