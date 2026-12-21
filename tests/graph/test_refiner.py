"""pyvane.refinement: the refiner checks the data's dimension, its defaults per dimension, the
z lengths, the variations of a refiner, and the decisions it records."""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from conftest import pyvane2_refiner
from PIL import Image

import pyvane as pv
from pyvane import metrics
from pyvane import refinement as ref
from pyvane.graph import build
from pyvane.graph.edit import add_path_edge
from pyvane.skeletonization import skeletonize

HERE = Path(__file__).parent
IMAGES_2D = sorted(HERE.glob("test_image_*.png")) + [HERE / "12749_segmented.png"]


def label_2d(path):
    img = np.asarray(Image.open(path))
    if img.ndim == 3:
        img = img[..., 0]
    return img > 0


def labels_3d(draw):
    yield draw((24, 64, 64), [((12, 32, 4), (12, 32, 60)), ((12, 4, 30), (12, 60, 34))], 3)      # a crossing


def test_a_3d_only_step_raises_on_2d_data():
    label = label_2d(IMAGES_2D[0])
    graph = build(skeletonize(label, method="lee"))
    with pytest.raises(ValueError, match="PlaceLeafTips"):
        ref.default(ndim=3).run(graph, label)
    ref.default(ndim=2).run(graph, label)


def test_defaults_per_dimension():
    spurs = lambda r: next(s for s in r.steps if isinstance(s, ref.PruneSpurs)).min_reach
    assert spurs(ref.default(3)) == 2.0
    # in 2D the leaves are pruned by their bulge instead
    assert not any(isinstance(s, ref.PruneSpurs) for s in ref.default(2).steps)
    assert ref.PruneBulges() in ref.default(2).repeated_steps
    assert ref.from_dict(ref.default(2).to_dict()) == ref.default(2)
    assert [s.name for s in ref.default(3).final_steps] == ["PlaceLeafTips", "MarkBorder", "BridgeGaps"]
    assert [s.name for s in ref.default(2).final_steps] == ["MarkBorder", "BridgeGaps"]


def test_z_lengths(draw):
    """The default refiner divides lengths along z by the label's elongation; pyvane 2's refiner
    counts them in voxels. Both round-trip through plain data."""
    assert ref.default(3).z_length_scaling == "elongation" and pyvane2_refiner(3).z_length_scaling == "none"
    collapse = next(s for s in ref.default(3).steps if isinstance(s, ref.CollapseJunctions))
    assert collapse.max_bridge_length == 1.0
    for refiner in (ref.default(3), pyvane2_refiner(3)):
        assert ref.from_dict(refiner.to_dict()) == refiner
    with pytest.raises(ValueError, match="z_length_scaling"):
        ref.Refiner(z_length_scaling="um")
    # a label several times taller than wide
    label = np.zeros((40, 30, 60), bool)
    label[5:35, 12:18, 5:55] = True
    graph = build(skeletonize(label, method="lee"))
    context = ref.Context(label, (1.0, 1.0, 1.0))
    context.measure_elongation(graph)
    assert context.elongation > 1
    assert context.z_scale == pytest.approx(1.0 / context.elongation)
    assert ref.Context(label, (1.0, 1.0, 1.0), z_length_scaling="none").z_scale == 1.0


def test_refinement_and_measures_need_cubic_voxels(draw):
    label = draw((20, 40, 60), [((10, 20, 4), (10, 20, 56))], 3)
    graph = build(skeletonize(label, method="lee"))
    with pytest.raises(ValueError, match="cubic voxels"):
        ref.default(3).run(graph, pv.Volume(label, (2.0, 1.0, 1.0)))
    refined = ref.default(3).run(graph, pv.Volume(label, (1.0005, 1.0, 1.0))).graph   # rounding
    with pytest.raises(ValueError, match="cubic voxels"):
        metrics.measure_edges(refined, pv.Volume(label, (1.0, 1.0, 2.0)))
    metrics.measure_edges(refined, pv.Volume(label, (1.0, 1.0, 1.0)).with_axial_correction(1.4))


def test_arc_length_with_scaled_z_steps():
    import networkx as nx

    from pyvane.graph.paths import arc_length
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([0, 0, 0]))
    graph.add_node(1, center=np.array([3, 0, 4]))
    path = np.array([[1, 0, 1], [2, 0, 3]])
    steps = ((1, 1), (1, 2), (1, 1))                                 # (dz, dx) from 0's center to 1's
    assert arc_length(graph, path, 0, 1) == pytest.approx(sum(np.hypot(dz, dx) for dz, dx in steps))
    expected = sum(np.hypot(2 * dz, dx) for dz, dx in steps)
    assert arc_length(graph, path, 1, 0, z_scale=2.0) == pytest.approx(expected)


def test_variations_and_decisions(draw):
    label = next(labels_3d(draw))
    graph = build(skeletonize(label, method="lee"))
    refiner = ref.default(3).replace(ref.PruneSpurs(min_reach=3.0)).without(ref.CollapseJunctions)
    assert [s.name for s in refiner.repeated_steps] == ["MergeDegreeTwo", "PruneSpurs"]
    result = refiner.run(graph, label, spacing=(1.0, 1.0, 1.0))
    assert result.n_passes >= 1
    assert all(isinstance(d, ref.Decision) and d.step in {s.name for s in refiner.steps}
               for d in result.decisions)
    assert graph.number_of_nodes() >= result.graph.number_of_nodes()       # the input is not changed
    assert result.graph.graph["refinement"]["repeated_steps"][1] == ["PruneSpurs", {"min_reach": 3.0}]


MEASURED = {("PruneSpurs", "remove_leaf"), ("PruneSpurs", "remove_edge"), ("PruneBulges", "remove_leaf"),
            ("PruneBulges", "remove_edge"),
            ("CollapseJunctions", "merge_junctions"), ("CollapseJunctions", "remove_edge"),
            ("MergeJunctionClusters", "merge_junctions"), ("MergeJunctionClusters", "remove_edge"),
            ("BridgeGaps", "join_tips")}


@pytest.mark.parametrize("path", IMAGES_2D, ids=lambda p: p.name)
def test_decisions_carry_their_measured_value(path):
    """Each removal's value lies on the removing side of its threshold; the changes made as
    consequences (degree-2 merges after a leaf removal, edges moved onto a merged junction)
    have their own actions and no value."""
    label = label_2d(path)
    refiner = ref.default(2).insert(ref.MergeJunctionClusters(), before="BridgeGaps")
    result = refiner.run(build(skeletonize(label, method="lee")), label)
    for d in result.decisions:
        if d.action in ("merge_degree_two", "merge_edge", "move_edge") or d.step == "MergeDegreeTwo":
            assert np.isnan(d.value)
        if not np.isfinite(d.value):
            continue
        assert (d.step, d.action) in MEASURED
        if d.step in ("MergeJunctionClusters", "BridgeGaps"):          # at most the threshold
            assert d.value <= d.threshold
        else:
            assert d.value < d.threshold
    # a leaf with two corners is judged by its bulge size against 2.5; one with one corner, by its
    # length, and a stub, by 0, against the salient height
    leaves = [d for d in result.decisions if (d.step, d.action) == ("PruneBulges", "remove_leaf")]
    assert leaves and all(np.isfinite(d.value) for d in leaves)
    assert all(d.threshold == 2.5 or 0 < d.threshold < np.inf for d in leaves)


def test_nodes_with_no_edge_are_removed_before_the_steps():
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([5, 5]), skeleton_voxels=np.array([[5, 5]]))
    graph.add_node(1, center=np.array([5, 15]), skeleton_voxels=np.array([[5, 15]]))
    graph.add_node(2, center=np.array([12, 12]), skeleton_voxels=np.array([[12, 12], [12, 13]]))
    add_path_edge(graph, 0, 1, np.array([[5, x] for x in range(6, 15)]))
    label = np.zeros((20, 20), bool)
    label[4:7, 4:17] = label[12, 12:14] = True
    result = ref.default(2).run(graph, label)
    assert 2 not in result.graph and list(result.graph.edges(0)) == [(0, 1)]
    (decision,) = [d for d in result.decisions if d.step == "Refiner"]
    assert decision.action == "remove_isolated_node" and decision.nodes == (2,)
