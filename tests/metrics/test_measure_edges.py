"""Tests of the edge measurement (``measure_edges``) and of the network measures that read it:
densities, ROI, the line-fit tortuosity."""

import numpy as np
import pytest
from conftest import draw_tubes as draw
from conftest import pyvane2_graph

import pyvane as pv
from pyvane import metrics
from pyvane.graph import build
from pyvane.metrics.edges import smooth_path
from pyvane.skeletonization import skeletonize

MEASURED_ATTRIBUTES = {"mean_radius", "min_radius", "max_radius", "radii", "smoothed_path",
                       "length", "length_outside_junctions", "junction_trim", "tortuosity"}
T_SEGMENTS = [((8, 20, 5), (8, 20, 75)), ((8, 20, 40), (8, 55, 40))]


def graph_of(img, spacing=(1.0, 1.0, 1.0)):
    graph = pyvane2_graph(skeletonize(img), img)
    graph.graph["spacing"] = spacing
    return graph


def test_smooth_path_keeps_ends_and_straight_lines():
    x = np.arange(41, dtype=float)
    stair = np.c_[np.zeros(41), np.floor(x / 2) + (x % 2), x]
    out = smooth_path(stair, 2.0)
    np.testing.assert_allclose(out[[0, -1]], stair[[0, -1]])
    new = np.linalg.norm(np.diff(out, axis=0), axis=1).sum()
    assert new == pytest.approx(np.linalg.norm(stair[-1] - stair[0]), rel=0.03)
    line = np.c_[np.zeros(10), np.zeros(10), np.arange(10.0)]
    np.testing.assert_allclose(smooth_path(line, 2.0), line, atol=1e-9)


def test_measure_edges_writes_its_attributes():
    img = draw((17, 60, 80), T_SEGMENTS, 3)
    graph = graph_of(img)
    metrics.measure_edges(graph, pv.Volume(img, (2.0, 2.0, 2.0)))
    for *_, data in graph.edges(data=True):
        assert MEASURED_ATTRIBUTES <= set(data)
        assert len(data["radii"]) == len(data["skeleton_path"])
        assert np.asarray(data["smoothed_path"]).shape[1] == 3


@pytest.mark.parametrize("seg", [((8, 20, 5), (8, 20, 75)),       # along x
                                 ((2, 20, 10), (14, 20, 70)),      # tilted in z
                                 ((8, 5, 5), (8, 35, 75))])        # diagonal in plane
def test_tube_length_radius_and_tortuosity(seg):
    img = draw((17, 40, 80), [seg], 3)
    graph = graph_of(img)
    metrics.measure_edges(graph, img)
    (_, _, data), = list(graph.edges(data=True))
    true_length = np.linalg.norm(np.subtract(seg[1], seg[0]))
    # the label of a tube with round caps is 2 radii longer than its axis
    assert data["length"] == pytest.approx(true_length + 6, abs=2.0)
    # the distance to the nearest background voxel center is within a voxel of r
    assert 3.0 - 0.5 <= data["mean_radius"] <= 3.0 + 1.0
    assert data["min_radius"] <= data["mean_radius"] <= data["max_radius"]
    # raw voxel paths give up to 1.23; the thinned skeleton of an oblique tube also wobbles
    # at longer wavelengths than the smoothing removes
    assert data["tortuosity"] == pytest.approx(1.0, abs=0.07)


def test_spacing_scales_lengths_and_radii():
    img = draw((17, 40, 80), [((8, 20, 5), (8, 20, 75))], 3)
    values = []
    for size in (1.0, 2.0):
        graph = graph_of(img)
        metrics.measure_edges(graph, pv.Volume(img, (size,) * 3))
        (_, _, data), = list(graph.edges(data=True))
        values.append((data["length"], data["mean_radius"]))
    np.testing.assert_allclose(values[1], 2 * np.asarray(values[0]), rtol=1e-6)


def test_network_measures_and_roi():
    img = draw((17, 60, 80), T_SEGMENTS, 3)
    graph = graph_of(img)
    with pytest.raises(ValueError, match="measure_edges"):     # no measured points yet
        metrics.total_length(graph)
    metrics.measure_edges(graph, img)
    total = metrics.total_length(graph)
    assert total == pytest.approx(sum(d["length"] for *_, d in graph.edges(data=True)))
    assert metrics.image_size(graph) == img.size
    assert metrics.length_density(graph) == pytest.approx(total / img.size)      # in the spacing's unit
    assert metrics.branch_points(graph) == 1
    roi = np.zeros(img.shape, bool)
    roi[:, :, :40] = True
    assert metrics.image_size(graph, roi) == roi.sum()
    assert 0 < metrics.total_length(graph, roi) < total
    # a 2D ROI applies to every slice
    assert metrics.total_length(graph, roi[0]) == pytest.approx(metrics.total_length(graph, roi))
    assert metrics.image_size(graph, roi[0]) == roi.sum()
    with pytest.raises(ValueError, match="shape"):
        metrics.total_length(graph, roi[:, :10])
    summary = metrics.summary(graph)
    assert set(summary) == {"image_size", "total_length", "length_density", "branch_points",
                            "branch_point_density", "mean_radius", "mean_tortuosity", "unit"}


def test_measure_rois_measures_each_region():
    img = draw((17, 60, 80), T_SEGMENTS, 3)
    graph = graph_of(img)
    metrics.measure_edges(graph, img)
    rois = np.zeros(img.shape, bool)
    rois[:, :, :30] = True
    rois[:, :, 50:] = True
    by_region = metrics.measure_rois(graph, rois, metrics.total_length)
    assert sorted(by_region) == [1, 2]
    left = np.zeros(img.shape, bool)
    left[:, :, :30] = True
    assert by_region[1] == pytest.approx(metrics.total_length(graph, left))
    labels = np.where(rois, 7, 0)                  # integer regions keep their ids
    assert list(metrics.measure_rois(graph, labels, metrics.total_length)) == [7]


def test_line_fit_tortuosity_without_long_enough_edges_is_nan():
    img = draw((17, 60, 80), T_SEGMENTS, 3)
    graph = graph_of(img)
    metrics.measure_edges(graph, img)
    assert np.isfinite(metrics.line_fit_tortuosity(graph, scale=5))
    assert np.isnan(metrics.line_fit_tortuosity(graph, scale=1000))


def test_smoothing_lowers_the_line_fit_tortuosity_of_a_straight_diagonal_tube():
    img = draw((17, 60, 80), [((8, 5, 5), (8, 35, 75))], 3)
    graph = graph_of(img)
    with pytest.raises(ValueError, match="measure_edges"):
        metrics.line_fit_tortuosity(graph, scale=5)
    metrics.measure_edges(graph, img)
    # the same measure on the voxel path (a staircase)
    from pyvane.metrics.line_fit_tortuosity import _mean, _tortuosity
    on_voxels = _tortuosity(graph, 5, 5 / 2**0.5, graph_reduction_func=_mean, path_reduction_func=_mean,
                            spacing=(1.0, 1.0, 1.0), path_attr="skeleton_path")
    assert 0 <= metrics.line_fit_tortuosity(graph, scale=5) < 0.5 * on_voxels


def test_3d_spacing_comes_from_the_refined_graph():
    img = draw((17, 60, 80), T_SEGMENTS, 3)
    label = pv.Volume(img, (0.5, 0.5, 0.5)).with_axial_correction(4.0)   # measured as (2, 0.5, 0.5)
    graph = pv.refinement.default(3).without(pv.refinement.BridgeGaps).run(build(skeletonize(img)), label).graph
    assert graph.graph["spacing"] == (0.5, 0.5, 0.5) and graph.graph["axial_correction"] == 4.0
    assert graph.graph["image_shape"] == img.shape
    metrics.measure_edges(graph, img)               # a plain array: the graph's spacing
    from_graph = [d["length"] for *_, d in graph.edges(data=True)]
    metrics.measure_edges(graph, label)
    assert [d["length"] for *_, d in graph.edges(data=True)] == pytest.approx(from_graph)
    assert metrics.image_size(graph) == pytest.approx(np.prod(np.array(img.shape) * (2.0, 0.5, 0.5)))


def test_junction_regions_are_measured_once():
    """One definition of the junction regions (label_geometry): the node radius, the trim of each
    skeleton path and the length outside the junctions agree with each other, and the label map
    uses the same trims, measured or not."""
    img = draw((17, 60, 80), T_SEGMENTS, 3)
    graph = graph_of(img, (2.0, 2.0, 2.0))
    metrics.measure_edges(graph, pv.Volume(img, (2.0, 2.0, 2.0)))
    (junction,) = [n for n in graph.nodes if graph.degree(n) == 3]
    assert 2 * 3 <= graph.nodes[junction]["radius"] <= 2 * 6     # tubes of 3 voxels of 2 um; wider where they meet
    for u, v, data in graph.edges(data=True):
        start_is_junction = min(u, v) == junction
        trim_start, trim_end = data["junction_trim"]
        assert (trim_start > 0) == start_is_junction and (trim_end > 0) == (not start_is_junction)
        trimmed = trim_start + trim_end
        assert 0 < trimmed < len(data["skeleton_path"])
        assert 0 < data["length_outside_junctions"] < data["length"]
    labeled, centerline_of_id, node_of_id = pv.graph.map_label_to_centerline(graph, img, junctions=True)
    assert set(node_of_id.values()) == {junction}
    for entry in centerline_of_id.values():
        u, v, key = entry["edge"]
        trim_start, trim_end = graph[u][v][key]["junction_trim"]
        path_len = len(graph[u][v][key]["skeleton_path"])
        assert trim_start <= entry["path_index"] < path_len - trim_end
    # the label map computes the same regions on a graph that was not measured
    unmeasured_map = pv.graph.map_label_to_centerline(graph_of(img), img, junctions=True)
    assert np.array_equal(unmeasured_map[0], labeled) and unmeasured_map[1] == centerline_of_id
