"""pyvane.refine: the step-based refiner reproduces refine_graph's loop (the implementation of
create_graph before pyvane 3) exactly in 2D and 3D, checks the data's dimension, and records the
changes as decisions."""

from pathlib import Path

import numpy as np
import pytest

from pyvane import refine as ref
from pyvane.graph import build
from pyvane.graph.creation import assign_node_radii_and_outer_props, create_graph
from pyvane.graph.refinement import refine_graph
from pyvane.skeletonization import skeletonize
from PIL import Image

HERE = Path(__file__).parent
IMAGES_2D = sorted(HERE.glob("test_image_*.png")) + [HERE / "12749_segmented.png"]


def signature(graph):
    """Node centers with their flags, and every edge as its two centers and its path."""
    center = {n: tuple(np.round(np.asarray(graph.nodes[n]["center"], float), 3).tolist()) for n in graph.nodes}
    nodes = sorted((center[n], bool(graph.nodes[n].get("border")), bool(graph.nodes[n].get("merged")))
                   for n in graph.nodes)
    edges = sorted((sorted((center[u], center[v])), np.asarray(d.get("path", [])).reshape(-1, len(center[u])).tolist())
                   for u, v, d in graph.edges(data=True))
    return nodes, edges


def loop_graph(skeleton, label, **knobs):
    """The graph of refine_graph's loop, as create_graph built it before pyvane 3."""
    graph, edt_bg, _ = refine_graph(build(skeleton), label, **knobs)
    assign_node_radii_and_outer_props(graph, edt_bg)
    return graph


def label_2d(path):
    img = np.asarray(Image.open(path))
    if img.ndim == 3:
        img = img[..., 0]
    return img > 0


def labels_3d(draw):
    yield draw((24, 64, 64), [((12, 32, 4), (12, 32, 60)), ((12, 4, 30), (12, 60, 34))], 3)      # a crossing
    yield draw((24, 64, 64), [((12, 32, 4), (12, 32, 60)), ((12, 32, 30), (12, 60, 30)),          # a T, a spur,
                              ((12, 10, 10), (12, 16, 12)), ((6, 50, 50), (18, 50, 52))], 3)      # a short piece
    yield draw((30, 70, 70), [((15, 10, 10), (15, 60, 60)), ((15, 10, 60), (15, 60, 10)),
                              ((5, 35, 35), (25, 35, 35))], 4)


KNOBS = [dict(), dict(spur_reach=2.0), dict(spur_reach=0, junction_reach=1.0), dict(tunnel_width=2.0)]


@pytest.mark.parametrize("path", IMAGES_2D, ids=lambda p: p.name)
@pytest.mark.parametrize("knobs", KNOBS, ids=str)
def test_refiner_equals_the_loop_in_2d(path, knobs):
    label = label_2d(path)
    skeleton = skeletonize(label, method="lee")
    expected = loop_graph(skeleton, label, **knobs)
    assert signature(ref.from_knobs(2, **knobs).run(build(skeleton), label).graph) == signature(expected)
    assert signature(create_graph(skeleton, label, **knobs)) == signature(expected)


@pytest.mark.parametrize("knobs", KNOBS, ids=str)
def test_refiner_equals_the_loop_in_3d(draw, knobs):
    for label in labels_3d(draw):
        skeleton = skeletonize(label, method="lee")
        expected = loop_graph(skeleton, label, **knobs)
        assert signature(ref.from_knobs(3, **knobs).run(build(skeleton), label).graph) == signature(expected)
        assert signature(create_graph(skeleton, label, **knobs)) == signature(expected)


def test_a_3d_only_step_raises_on_2d_data():
    label = label_2d(IMAGES_2D[0])
    graph = build(skeletonize(label, method="lee"))
    with pytest.raises(ValueError, match="PlaceLeafTips"):
        ref.default(ndim=3).run(graph, label)
    ref.default(ndim=2).run(graph, label)


def test_defaults_per_dimension():
    spurs = lambda r: next(s for s in r.steps if isinstance(s, ref.PruneSpurs)).reach
    assert spurs(ref.default(3)) == 2.0 and spurs(ref.default(2)) == 2.5
    assert [s.name for s in ref.default(3).then] == ["PlaceLeafTips", "MarkBorder", "BridgeGaps"]
    assert [s.name for s in ref.default(2).then] == ["MarkBorder", "BridgeGaps"]


def test_z_lengths(draw):
    """The default refiner divides lengths along z by the label's elongation; create_graph's
    refiner counts them in pixels. Both round-trip through plain data."""
    assert ref.default(3).z_lengths == "elongation" and ref.from_knobs(3).z_lengths == "pixels"
    collapse = next(s for s in ref.default(3).steps if isinstance(s, ref.CollapseJunctions))
    assert collapse.reach == 1.0
    for refiner in (ref.default(3), ref.from_knobs(3)):
        assert ref.from_dict(refiner.to_dict()) == refiner
    with pytest.raises(ValueError, match="z_lengths"):
        ref.Refiner(z_lengths="um")
    # a label three times taller than wide, on slices twice the pixel size apart
    label = np.zeros((40, 30, 60), bool)
    label[5:35, 12:18, 5:55] = True
    graph = build(skeletonize(label, method="lee"))
    ctx = ref.Context(label, (2.0, 1.0, 1.0))
    ctx.measure_elongation(graph)
    assert ctx.z_step_pixels == 2.0
    assert ctx.z_scale == pytest.approx(2.0 / (ctx.elongation * 2.0))
    assert ref.Context(label, (2.0, 1.0, 1.0), z_lengths="pixels").z_scale == 2.0


def test_edge_length_in_pixels():
    import networkx as nx
    from pyvane.graph.util import edge_length_in_pixels
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array([0, 0, 0]))
    graph.add_node(1, center=np.array([3, 0, 4]))
    key = graph.add_edge(0, 1, path=np.array([[1, 0, 1], [2, 0, 3]]), length=-1.0)
    assert edge_length_in_pixels(graph, 0, 1, key) == -1.0          # z_scale 1: the stored length
    expected = sum(np.hypot(2 * dz, dx) for dz, dx in ((1, 1), (1, 2), (1, 1)))
    assert edge_length_in_pixels(graph, 1, 0, key, z_scale=2.0) == pytest.approx(expected)


def test_variations_and_decisions(draw):
    label = next(labels_3d(draw))
    graph = build(skeletonize(label, method="lee"))
    refiner = ref.default(3).replace(ref.PruneSpurs(reach=3.0)).without(ref.MergeTunnels)
    assert [s.name for s in refiner.steps] == ["MergeDegreeTwo", "RemoveContacts", "PruneSpurs", "CollapseJunctions"]
    result = refiner.run(graph, label, spacing=(1.0, 1.0, 1.0))
    assert result.passes >= 1
    assert all(isinstance(d, ref.Decision) and d.step in {s.name for s in refiner.steps + refiner.then}
               for d in result.decisions)
    assert graph.number_of_nodes() >= result.graph.number_of_nodes()       # the input is not changed
    assert result.graph.graph["params"]["steps"][2] == ["PruneSpurs", {"reach": 3.0}]


MEASURED = {("PruneSpurs", "remove_leaf"), ("PruneSpurs", "remove_edge"), ("RemoveContacts", "remove_contact"),
            ("CollapseJunctions", "merge_junctions"), ("CollapseJunctions", "remove_edge"),
            ("MergeTunnels", "merge_tunnel"), ("BridgeGaps", "join_tips")}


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
        if d.step in ("MergeTunnels", "BridgeGaps"):          # at most the threshold
            assert d.value <= d.threshold
        else:
            assert d.value < d.threshold
    leaves = [d for d in result.decisions if (d.step, d.action) == ("PruneSpurs", "remove_leaf")]
    assert all(np.isfinite(d.value) and d.threshold == 2.5 for d in leaves)
