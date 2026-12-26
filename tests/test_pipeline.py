"""pyvane.extract: the stages from the label in order (a 2D label regularized first), with the
default refiner of the label's dimension; the refinement recorded as plain data; the checks
against the label's dimension; the axial correction in the measures only."""

import json
from pathlib import Path

import numpy as np
import pytest

import pyvane as pv
from pyvane import metrics
from pyvane.graph import build
from pyvane.skeletonization import skeletonize

DATA = Path(__file__).parents[1] / "data"


@pytest.fixture(scope="module")
def label_2d():
    vol = pv.io.read_image(DATA / "vessmap_examples" / "images" / "12749.tiff")
    vol = pv.Volume(vol.data, (0.454, 0.454), {"unit": "um"})                         # a 20x VessMAP crop
    return pv.segmentation.local_threshold(vol, snr_threshold=0.2, background_sigma=18.16,
                                           min_component_size=40.0, max_hole_size=0.0)


@pytest.fixture(scope="module")
def label_3d():
    vol = pv.Volume(pv.io.read_image(DATA / "3d_image.tiff").data, (2.0, 1.0, 1.0))
    return pv.segmentation.local_threshold(pv.resample_z(vol), snr_threshold=2.5, background_sigma=18.16,
                                           min_component_size=412, max_hole_size=412)


def signature(graph):
    nodes = sorted(tuple(np.asarray(d["center"]).tolist()) for _, d in graph.nodes(data=True))
    edges = sorted(np.asarray(d["skeleton_path"]).tolist() for *_, d in graph.edges(data=True))
    return nodes, edges


@pytest.mark.parametrize("which", ["2d", "3d"])
def test_extract_runs_the_stages_with_the_default_refiner(which, label_2d, label_3d):
    label = label_2d if which == "2d" else label_3d
    result = pv.extract(label)
    if which == "2d":                                    # 3D labels are not regularized yet
        label = pv.segmentation.regularize_label(label)
    assert np.array_equal(result.label.data, label.data)
    assert result.graph.graph["regularized"] == (which == "2d")
    skeleton = skeletonize(label.data, method="lee")
    raw = build(pv.Volume(skeleton, label.spacing))
    refined = pv.refinement.default(label.ndim).run(raw, label)
    assert np.array_equal(result.skeleton.data, skeleton) and result.skeleton.spacing == label.spacing
    assert signature(result.raw_graph) == signature(raw)
    assert signature(result.graph) == signature(refined.graph)
    assert len(result.decisions) == len(refined.decisions)
    assert len(result.removed_paths) == len(refined.removed_paths)
    assert np.array_equal(result.removed_voxels, refined.removed_voxels)
    assert np.array_equal(result.added_voxels, refined.added_voxels)
    assert all("length" in d for *_, d in result.graph.edges(data=True))
    assert result.graph.graph["skeleton_method"] == "lee"


def test_refinement_round_trip_through_plain_data(label_2d):
    refiner = pv.refinement.default(2).insert(pv.refinement.SplitCrossings(), before="BridgeGaps")
    result = pv.extract(label_2d, refiner=refiner)
    record = json.loads(json.dumps(result.graph.graph["refinement"]))       # plain data
    again = pv.extract(label_2d, refiner=pv.refinement.from_dict(record))
    assert signature(again.graph) == signature(result.graph)
    assert [name for name, _ in record["final_steps"]] == ["SplitCrossings", "BridgeGaps"]
    with pytest.raises(ValueError, match="MyStep"):
        pv.refinement.from_dict({"repeated_steps": [["MyStep", {}]], "final_steps": []})


def test_regularization_can_be_skipped(label_2d, label_3d):
    result = pv.extract(label_2d, regularize=False)
    assert np.array_equal(result.label.data, label_2d.data)
    assert result.graph.graph["regularized"] is False
    with pytest.raises(NotImplementedError, match="2D"):
        pv.extract(label_3d, regularize=True)


def test_voxels_that_are_not_cubes_are_refused_before_thinning(monkeypatch):
    def thinning(*args, **kwargs):
        raise AssertionError("the label was thinned")

    monkeypatch.setattr("pyvane.pipeline.skeletonize", thinning)
    for shape, spacing in (((8, 8, 8), (2.0, 1.0, 1.0)), ((8, 8), (2.0, 1.0))):
        with pytest.raises(ValueError, match="cubic"):
            pv.extract(np.ones(shape, bool), spacing=spacing)


def test_unmeasured_extraction(label_2d):
    result = pv.extract(label_2d, measure_edges=False)
    assert not any("length" in d for *_, d in result.graph.edges(data=True))
    with pytest.raises(ValueError, match="measure_edges"):
        metrics.summary(result.graph)


def test_checks_against_the_dimension(label_2d):
    with pytest.raises(ValueError, match="PlaceLeafTips"):
        pv.extract(label_2d, refiner=pv.refinement.default(3))
    with pytest.raises(ValueError, match="skeleton"):
        pv.extract(label_2d, skeleton_method="nope")


def test_axial_correction_changes_the_measures_not_the_graph(label_3d):
    plain, corrected = pv.extract(label_3d), pv.extract(label_3d.with_axial_correction(1.4))
    assert signature(corrected.graph) == signature(plain.graph)
    before, after = metrics.summary(plain.graph), metrics.summary(corrected.graph)
    assert after["image_size"] == pytest.approx(1.4 * before["image_size"])
    # a length grows by at most 1.4 (all along z) and at least 1 (all in the plane)
    assert 1.0 < after["total_length"] / before["total_length"] < 1.4


def test_summary_measures(label_2d):
    graph = pv.extract(label_2d).graph
    m = metrics.summary(graph)
    area_um2 = np.prod(np.array(label_2d.shape) * 0.454)
    assert m["image_size"] == pytest.approx(area_um2)
    assert m["length_density"] == pytest.approx(m["total_length"] / area_um2)
    assert m["branch_point_density"] == pytest.approx(m["branch_points"] / area_um2)
    assert m["unit"] == "um"
    assert 0 < m["mean_radius"] < 10 and m["mean_tortuosity"] >= 1
