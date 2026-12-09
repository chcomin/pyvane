"""The measures on 2D graphs (docs/interface_design.md, section 5.5): the "smoothed" estimator
through the one-slice lift on drawn bands and rings of known length and radius (vasynth E044),
the "voxel" estimator in 2D, and the spacing and image shape read from the graph."""

import numpy as np
import pytest

import pyvane as pv
from pyvane.graph.creation import build, create_graph
from pyvane.metrics import metrics
from pyvane.skeletonization import skeletonize

PIXEL = 0.908


def band(shape, start, end, half_width):
    """Pixels within ``half_width`` of the segment from ``start`` to ``end`` (y, x)."""
    yy, xx = np.indices(shape)
    pixels = np.stack([yy, xx], -1).astype(float)
    start, end = np.asarray(start, float), np.asarray(end, float)
    axis = end - start
    t = np.clip(((pixels - start) @ axis) / (axis @ axis), 0, 1)
    return np.linalg.norm(pixels - (start + t[..., None] * axis), axis=-1) <= half_width


def ring(shape, center, ring_radius, half_width):
    """Pixels within ``half_width`` of a circle."""
    yy, xx = np.indices(shape)
    return np.abs(np.hypot(yy - center[0], xx - center[1]) - ring_radius) <= half_width


def inclined_band(angle_deg, length, half_width):
    a = np.radians(angle_deg)
    end = (20 + length * np.sin(a), 20 + length * np.cos(a))
    shape = (int(end[0]) + 21, int(end[1]) + 21)
    return band(shape, (20, 20), end, half_width)


# name, label, label length (the axis plus a radius at each end for bands), radius, in pixels;
# the radius tolerance is loose for bands along the pixel axes and diagonals (module docstring
# of pyvane.metrics.smoothed)
SHAPES = [
    ("band 0 deg", inclined_band(0, 260, 3), 266, 3, 0.35),
    ("band 30 deg", inclined_band(30, 260, 3), 266, 3, 0.025),
    ("band 45 deg", inclined_band(45, 260, 2), 264, 2, 0.15),
    ("ring R 60", ring((160, 160), (80, 80), 60, 3), 2 * np.pi * 60, 3, 0.025),
    ("ring R 40", ring((120, 120), (60, 60), 40, 5), 2 * np.pi * 40, 5, 0.025),
]


def refined_graph(label: pv.Volume):
    return pv.refine.default(2).run(build(skeletonize(label.data)), label).graph


def totals(graph):
    edges = [d for *_, d in graph.edges(data=True)]
    length = sum(d["measured_length"] for d in edges)
    radius = np.average([d["mean_radius"] for d in edges], weights=[d["measured_length"] for d in edges])
    return length, radius


@pytest.mark.parametrize("name,label,true_length,true_radius,radius_tolerance", SHAPES,
                         ids=[s[0] for s in SHAPES])
def test_smoothed_2d_on_drawn_shapes(name, label, true_length, true_radius, radius_tolerance):
    label = pv.Volume(label, (PIXEL, PIXEL))
    graph = refined_graph(label)
    metrics.measure_edges(graph, label)
    assert graph.graph["geometry"] == "smoothed"
    length, radius = totals(graph)
    assert length == pytest.approx(true_length * PIXEL, rel=0.02)
    assert radius == pytest.approx(true_radius * PIXEL, rel=radius_tolerance)
    for *_, data in graph.edges(data=True):
        assert data["points"].shape[1] == 2
        assert len(data["radii"]) == len(data["path"])


def test_voxel_2d_runs_and_is_long_on_inclined_bands():
    label = pv.Volume(inclined_band(30, 260, 3), (PIXEL, PIXEL))
    graph = refined_graph(label)
    metrics.measure_edges(graph, label, method="voxel")
    length, radius = totals(graph)
    # staircase path, and no tip extension: still about 6% long (vasynth E044)
    assert 1.03 * 266 * PIXEL < length < 1.10 * 266 * PIXEL
    assert radius == pytest.approx(3 * PIXEL, rel=0.03)


def test_spacing_and_shape_come_from_the_graph():
    label = pv.Volume(inclined_band(30, 120, 3), (PIXEL, PIXEL))
    graph = refined_graph(label)
    assert graph.graph["spacing"] == (PIXEL, PIXEL) and graph.graph["ndim"] == 2
    assert graph.graph["img_shape"] == label.shape
    metrics.measure_edges(graph, label.data)        # a plain array: the graph's spacing
    from_graph = totals(graph)
    metrics.measure_edges(graph, label)
    assert totals(graph) == pytest.approx(from_graph)
    metrics.measure_edges(graph, label.data, pix_size=(1.0, 1.0))
    assert totals(graph)[0] == pytest.approx(from_graph[0] / PIXEL)
    # densities per area, in the units of the spacing
    metrics.measure_edges(graph, label)
    area = np.prod(np.array(label.shape) * PIXEL)
    assert metrics.vessel_density(graph) == pytest.approx(from_graph[0] / area)
    assert metrics.branch_point_density(graph) == 0


def test_create_graph_leaves_the_spacing_unset():
    label = inclined_band(30, 120, 3)
    graph = create_graph(skeletonize(label), label)
    assert "spacing" not in graph.graph
    graph.graph["pix_size"] = (2.0, 2.0)
    metrics.measure_edges(graph, label)
    two = totals(graph)[0]
    metrics.measure_edges(graph, label, pix_size=(1.0, 1.0))
    assert two == pytest.approx(2 * totals(graph)[0])


def test_spacing_must_match_the_dimension():
    label = inclined_band(30, 120, 3)
    graph = refined_graph(pv.Volume(label))
    with pytest.raises(ValueError):
        metrics.measure_edges(graph, label, pix_size=(1.0, 1.0, 1.0))
