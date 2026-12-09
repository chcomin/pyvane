"""pyvane.extract: the stages in order with the defaults per dimension, the configuration's
round trip through plain data, the checks against the data's dimension, and the summary
measures."""

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import draw_tubes

import pyvane as pv
from pyvane.graph.creation import build
from pyvane.metrics import metrics
from pyvane.skeletonization import skeletonize

DATA = Path(__file__).parents[1] / "data"


@pytest.fixture(scope="module")
def image_2d():
    vol = pv.io.read_image(DATA / "vessmap_examples" / "images" / "12749.tiff")
    return pv.Volume(vol.data, (0.454, 0.454))          # a 20x VessMAP crop


@pytest.fixture(scope="module")
def stack_3d():
    return pv.io.read_image(DATA / "3d_image.tiff")


def signature(graph):
    nodes = sorted(tuple(np.asarray(d["center"]).tolist()) for _, d in graph.nodes(data=True))
    edges = sorted(np.asarray(d["path"]).tolist() for *_, d in graph.edges(data=True))
    return nodes, edges


def test_2d_defaults_and_stages(image_2d):
    net = pv.extract(image_2d)
    assert net.config.segmentation == pv.segment.default(2)
    assert net.config.refinement == pv.refine.default(2)
    assert not net.config.resample and net.config.measure == "smoothed"
    # the same stages called one by one
    label = pv.segment.default(2).apply(image_2d)
    graph = pv.refine.default(2).run(build(skeletonize(label.data)), label).graph
    assert np.array_equal(net.label.data, label.data)
    assert signature(net.graph) == signature(graph)
    assert net.graph.graph["geometry"] == "smoothed"
    assert net.graph.graph["params"] == net.config.to_dict()


def test_3d_defaults_estimate_the_blur_and_resample(stack_3d):
    vol = pv.Volume(stack_3d.data, (2.0, 1.0, 1.0))
    net = pv.extract(vol)
    sharpening = net.config.segmentation.sharpening
    assert sharpening is not None
    assert sharpening.axial_sigma_um == pytest.approx(pv.optics.estimate_axial_sigma(vol))
    assert net.config.resample and net.label.spacing == (1.0, 1.0, 1.0)
    assert net.label.shape[0] == 2 * (vol.shape[0] - 1) + 1
    assert net.config.refinement == pv.refine.default(3)


def test_too_few_peaks_leaves_the_sharpening_out():
    tube = draw_tubes((20, 40, 40), [((10, 20, 5), (10, 20, 35))], 2).astype(np.float32) * 100
    with pytest.warns(UserWarning, match="no axial sharpening"):
        net = pv.extract(pv.Volume(tube + np.random.default_rng(0).normal(0, 1, tube.shape)))
    assert net.config.segmentation.sharpening is None


@pytest.mark.parametrize("which", ["2d", "3d"])
def test_config_round_trip(which, image_2d, stack_3d):
    vol = image_2d if which == "2d" else stack_3d
    net = pv.extract(vol)
    record = json.loads(json.dumps(net.config.to_dict()))       # plain data
    again = pv.extract(vol, **pv.config_from_dict(record))
    assert again.config == net.config
    assert signature(again.graph) == signature(net.graph)
    assert again.measures() == net.measures()


def test_options_and_custom_steps(image_2d):
    refiner = pv.refine.default(2).append(pv.refine.SplitCrossings(), pv.refine.BridgeGaps())
    net = pv.extract(image_2d, refinement=refiner, measure="voxel")
    assert net.graph.graph["geometry"] == "voxel"
    assert [name for name, _ in net.config.to_dict()["refinement"]["then"]] == \
        ["MarkBorder", "SplitCrossings", "BridgeGaps"]
    unmeasured = pv.extract(image_2d, measure=None)
    assert "measured_length" not in next(iter(unmeasured.graph.edges(data=True)))[2]
    assert unmeasured.measures()["total_length_um"] > 0
    with pytest.raises(ValueError, match="unknown steps"):
        pv.refine.from_dict({"steps": [["MyStep", {}]], "then": []})


def test_stages_are_checked_against_the_dimension(image_2d):
    with pytest.raises(ValueError, match="PlaceLeafTips"):
        pv.extract(image_2d, refinement=pv.refine.default(3))
    with pytest.raises(ValueError, match="3D stacks only"):
        pv.extract(image_2d, segmentation=pv.segment.default(3, pv.segment.AxialSharpening(2.0)))
    with pytest.raises(ValueError, match="resample"):
        pv.extract(image_2d, resample=True)
    with pytest.raises(ValueError, match="skeleton"):
        pv.extract(image_2d, skeleton="nope")


def test_axial_correction_changes_the_measures_not_the_graph(stack_3d):
    vol = pv.Volume(stack_3d.data, (2.0, 1.0, 1.0))
    plain, corrected = pv.extract(vol), pv.extract(vol.with_axial_correction(1.4))
    assert signature(corrected.graph) == signature(plain.graph)
    assert corrected.measures()["region"] == pytest.approx(1.4 * plain.measures()["region"])
    # a length grows by at most 1.4 (all along z) and at least 1 (all in the plane)
    ratio = corrected.measures()["total_length_um"] / plain.measures()["total_length_um"]
    assert 1.0 < ratio < 1.4


def test_summary_measures(image_2d):
    net = pv.extract(image_2d)
    m = net.measures()
    area_um2 = np.prod(np.array(image_2d.shape) * 0.454)
    assert m["region"] == pytest.approx(area_um2)
    # mm / mm2 from the graph's own density (um / um2)
    assert m["length_density"] == pytest.approx(metrics.vessel_density(net.graph) * 1e3)
    assert m["branch_point_density"] == pytest.approx(metrics.branch_point_density(net.graph) * 1e6)
    assert 0 < m["mean_radius_um"] < 10 and m["mean_tortuosity"] >= 1
