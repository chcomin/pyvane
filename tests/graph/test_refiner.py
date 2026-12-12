"""pyvane.refinement: the refiner checks the data's dimension, its defaults per dimension, the
z lengths, the variations of a refiner, and the decisions it records."""

from pathlib import Path

import numpy as np
import pytest
from conftest import pyvane2_refiner
from PIL import Image

from pyvane import refinement as ref
from pyvane.graph import build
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
    assert spurs(ref.default(3)) == 2.0 and spurs(ref.default(2)) == 2.5
    assert [s.name for s in ref.default(3).final_steps] == ["PlaceLeafTips", "MarkBorder", "BridgeGaps"]
    assert [s.name for s in ref.default(2).final_steps] == ["MarkBorder", "BridgeGaps"]


def test_z_lengths(draw):
    """The default refiner divides lengths along z by the label's elongation; pyvane 2's refiner
    counts them in pixels. Both round-trip through plain data."""
    assert ref.default(3).z_length_scaling == "elongation" and pyvane2_refiner(3).z_length_scaling == "none"
    collapse = next(s for s in ref.default(3).steps if isinstance(s, ref.CollapseJunctions))
    assert collapse.max_bridge_length == 1.0
    for refiner in (ref.default(3), pyvane2_refiner(3)):
        assert ref.from_dict(refiner.to_dict()) == refiner
    with pytest.raises(ValueError, match="z_length_scaling"):
        ref.Refiner(z_length_scaling="um")
    # a label three times taller than wide, on slices twice the pixel size apart
    label = np.zeros((40, 30, 60), bool)
    label[5:35, 12:18, 5:55] = True
    graph = build(skeletonize(label, method="lee"))
    context = ref.Context(label, (2.0, 1.0, 1.0))
    context.measure_elongation(graph)
    assert context.z_step_pixels == 2.0
    assert context.z_scale == pytest.approx(2.0 / (context.elongation * 2.0))
    assert ref.Context(label, (2.0, 1.0, 1.0), z_length_scaling="none").z_scale == 2.0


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
    refiner = ref.default(3).replace(ref.PruneSpurs(min_reach=3.0)).without(ref.MergeHoleLoops)
    assert [s.name for s in refiner.repeated_steps] == ["MergeDegreeTwo", "RemoveContacts", "PruneSpurs", "CollapseJunctions"]
    result = refiner.run(graph, label, spacing=(1.0, 1.0, 1.0))
    assert result.n_passes >= 1
    assert all(isinstance(d, ref.Decision) and d.step in {s.name for s in refiner.steps}
               for d in result.decisions)
    assert graph.number_of_nodes() >= result.graph.number_of_nodes()       # the input is not changed
    assert result.graph.graph["refinement"]["repeated_steps"][2] == ["PruneSpurs", {"min_reach": 3.0}]


MEASURED = {("PruneSpurs", "remove_leaf"), ("PruneSpurs", "remove_edge"), ("RemoveContacts", "remove_contact"),
            ("CollapseJunctions", "merge_junctions"), ("CollapseJunctions", "remove_edge"),
            ("MergeHoleLoops", "merge_hole_loop"), ("BridgeGaps", "join_tips")}


@pytest.mark.parametrize("path", IMAGES_2D, ids=lambda p: p.name)
def test_decisions_carry_their_measured_value(path):
    """Each removal's value lies on the removing side of its threshold; the changes made as
    consequences (degree-2 merges after a leaf removal, edges moved onto a merged junction)
    have their own actions and no value."""
    label = label_2d(path)
    result = ref.default(2).run(build(skeletonize(label, method="lee")), label)
    for d in result.decisions:
        if d.action in ("merge_degree_two", "merge_edge", "move_edge") or d.step == "MergeDegreeTwo":
            assert np.isnan(d.value)
        if not np.isfinite(d.value):
            continue
        assert (d.step, d.action) in MEASURED
        if d.step in ("MergeHoleLoops", "BridgeGaps"):          # at most the threshold
            assert d.value <= d.threshold
        else:
            assert d.value < d.threshold
    leaves = [d for d in result.decisions if (d.step, d.action) == ("PruneSpurs", "remove_leaf")]
    assert all(np.isfinite(d.value) and d.threshold == 2.5 for d in leaves)
