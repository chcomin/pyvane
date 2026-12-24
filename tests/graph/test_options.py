"""The steps BridgeGaps (2D and 3D) and SplitCrossings (2D only, optional)."""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from PIL import Image

from pyvane import refinement as ref
from pyvane.graph import build
from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.graph.validate import check_graph
from pyvane.refinement import gaps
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


def two_bands(second_start, half_width=2):
    """Two collinear bands along row 20, the first from the left side to column 52, the second from
    ``second_start`` to near the right side; with a half-width of 2 the thinning ends them on the
    axis, and the typical radius is 2.53 voxels."""
    return band((41, 121), (20, 2), (20, 52), half_width) | band((41, 121), (20, second_start), (20, 118), half_width)


def test_bridge_gaps_joins_facing_tips_in_2d():
    label = two_bands(60)                                   # a gap of 1.19 typical radii
    result = refined(label, ref.default(2))
    assert nx.number_connected_components(result.graph) == 1
    joins = [d for d in result.decisions if d.action == "join_tips"]
    assert len(joins) == 1 and joins[0].value <= joins[0].threshold == 2.0
    # the bridge is merged with the two vessels into one edge, which keeps the mark
    ((u, v, key, data),) = result.graph.edges(keys=True, data=True)
    assert data["bridge"] and not data.get("crossing") and not label[tuple(data["skeleton_path"].T)].all()
    # the bridge's background voxels are added, the label is not changed, and the path lies in both
    added = result.added_voxels
    assert added.any() and not (added & label).any()
    assert set(map(tuple, np.argwhere(added))) == set(map(tuple, joins[0].added_voxels))
    assert (label | added)[tuple(data["skeleton_path"].T)].all()
    ((start, stop),) = ref.bridge_runs(result.graph, added)[(min(u, v), max(u, v), key)]
    run = data["skeleton_path"][start:stop]
    assert not label[tuple(run.T)].any() and label[tuple(data["skeleton_path"][[start - 1, stop]].T)].all()
    assert not [p for p in check_graph(result.graph, label, added_voxels=added) if "degree" not in p[1]]


def test_bridge_gaps_leaves_gaps_above_max_gap_in_2d():
    assert nx.number_connected_components(refined(two_bands(62), ref.default(2)).graph) == 1   # 1.98 R
    assert nx.number_connected_components(refined(two_bands(64), ref.default(2)).graph) == 2   # 2.4 R


def test_bridge_gaps_needs_a_line_of_sight_in_2d():
    on_the_line = two_bands(60)
    on_the_line[5:36, 56] = True                            # a vessel across the gap
    assert not [d for d in refined(on_the_line, ref.default(2)).decisions if d.action == "join_tips"]
    beside = two_bands(60)
    beside[22:25, 56] = True                                # a piece 2 voxels from the segment
    assert not [d for d in refined(beside, ref.default(2)).decisions if d.action == "join_tips"]


def test_bridge_gaps_does_not_cross_a_leaf_bending_back_in_2d():
    """A vessel from the left side turns up and back, and its tip points down across its own first
    stretch at a vessel below, 1.56 typical radii of background away: the first stretch, part of the
    leaf's own region, crosses the segment as a second piece of the leaf inside the tube."""
    shape = (81, 121)
    label = (band(shape, (40, 2), (40, 80), 2) | band(shape, (40, 80), (20, 80), 2)
             | band(shape, (20, 80), (20, 50), 2) | band(shape, (20, 50), (33, 50), 2)
             | band(shape, (47, 50), (78, 50), 2))
    assert not [d for d in refined(label, ref.default(2)).decisions if d.action == "join_tips"]


def test_bridge_gap_line_of_sight():
    label = np.zeros((9, 20), bool)
    edge_image = np.zeros((9, 20), int)
    label[3:6, 0:4], edge_image[3:6, 0:4] = True, 1           # leaf 1
    label[3:6, 16:20], edge_image[3:6, 16:20] = True, 2       # leaf 2
    start, end = np.array([4.0, 3.0]), np.array([4.0, 16.0])

    def gap(label, edge_image, start=start, end=end, parents=([], [])):
        return gaps._gap_in_sight(label, edge_image, start, end, (1, 2), parents, 1.0)
    assert gap(label, edge_image) == pytest.approx(12.0, abs=0.5)
    assert gap(label, edge_image, end, start) is None          # the tips are not in their leaves
    assert len(gaps._tube_voxels(label, start, end, 1.0)) == 12 * 3
    grazed, grazed_ids = label.copy(), edge_image.copy()
    grazed[[3, 4], [15, 14]], grazed_ids[[3, 4], [15, 14]] = True, 2   # a staircase step of leaf 2
    assert gap(grazed, grazed_ids) == pytest.approx(11.0, abs=0.5)     # the segment grazes it
    crossed, crossed_ids = label.copy(), edge_image.copy()
    crossed[:, 9] = True                                       # a vessel across the gap
    assert gap(crossed, crossed_ids) is None
    crossed_ids[:, 9] = 1                                      # the same vessel, as part of leaf 1
    assert gap(crossed, crossed_ids) is None
    bump, bump_ids = label.copy(), edge_image.copy()
    bump[3, 7], bump_ids[3, 7] = True, 1                       # a piece of leaf 1 in the tube, off the segment
    assert gap(bump, bump_ids) is None
    bump_ids[3, 7] = 3                                         # an edge at the parent of a leaf
    assert gap(bump, bump_ids, parents=([3], [])) == pytest.approx(12.0, abs=0.5)
    away, away_ids = label.copy(), edge_image.copy()
    away[1, 7], away_ids[1, 7] = True, 1                       # the same piece outside the tube
    assert gap(away, away_ids) == pytest.approx(12.0, abs=0.5)
    thin, thin_ids = np.zeros((9, 20), bool), np.zeros((9, 20), int)
    thin[4, 0:4], thin_ids[4, 0:4] = True, 1                   # leaf 1, one voxel wide
    thin[4, 16:20], thin_ids[4, 16:20] = True, 2
    thin[2, 2], thin_ids[2, 2] = True, 1                       # a piece of leaf 1 in the cap behind its tip
    assert gaps._gap_in_sight(thin, thin_ids, start, end, (1, 2), ([], []), 2.5) == pytest.approx(12.0, abs=0.5)
    thin[2, 6], thin_ids[2, 6] = True, 1                       # and one between the tips
    assert gaps._gap_in_sight(thin, thin_ids, start, end, (1, 2), ([], []), 2.5) is None


def test_bridge_gaps_needs_elongated_leaves_in_2d():
    label = band((41, 121), (20, 2), (20, 52), 2)
    label[17:24, 58:70] = True                              # 12 x 7, elongation 1.83
    assert not [d for d in refined(label, ref.default(2)).decisions if d.action == "join_tips"]
    one = ref.default(2).replace(ref.BridgeGaps(both_elongated=False))
    assert len([d for d in refined(label, one).decisions if d.action == "join_tips"]) == 1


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
