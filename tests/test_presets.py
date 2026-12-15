"""Presets: the settings of the shipped acquisitions, checked when loaded, and the record of a run
read back as a preset (pyvane.presets)."""

import numpy as np
import pytest
import yaml
from conftest import draw_tubes as draw

import pyvane as pv


def test_every_shipped_preset_loads_and_fits_its_functions():
    assert {"generic_2d", "generic_3d", "apotome_20x_3d", "confocal_10x_3d"} <= set(pv.presets.names())
    for name in pv.presets.names():
        preset = pv.presets.load(name, unit="um")
        assert preset["ndim"] in (2, 3) and preset["description"]
        assert ("axial_blur" in preset) == (preset["ndim"] == 3)


def test_a_preset_is_checked_when_loaded(tmp_path):
    good = pv.presets.load("generic_2d")
    with pytest.raises(ValueError, match="'mm'"):
        pv.presets.load("generic_2d", unit="mm")
    for broken, message in [({"k": 0.2}, "unknown"), ({}, "missing")]:
        path = tmp_path / "broken.yaml"
        segmentation = {key: value for key, value in good["segmentation"].items() if key != "snr_threshold"}
        path.write_text(yaml.safe_dump({**good, "segmentation": {**segmentation, **broken}}))
        with pytest.raises(ValueError, match=message):
            pv.presets.load(path)
    with pytest.raises(ValueError, match="no preset"):
        pv.presets.load("no_such_preset")


def test_a_run_saved_as_a_preset_repeats_the_run(tmp_path):
    rng = np.random.default_rng(0)
    tube = draw((1, 60, 120), [((0, 30, 5), (0, 30, 115)), ((0, 30, 60), (0, 55, 60))], 4)[0]
    vol = pv.Volume(tube + rng.normal(0, 0.05, tube.shape), (0.5, 0.5), {"unit": "um"})
    preset = pv.presets.load("generic_2d", unit=vol.unit)
    label = pv.segmentation.local_threshold(vol, **preset["segmentation"])
    refiner = pv.refinement.default(2).replace(pv.refinement.PruneBulges(min_bulge_size=3.0))
    result = pv.extract(label, refiner=refiner)
    path = tmp_path / "run.yaml"
    pv.presets.save(path, label, result.graph, description="a test run")
    record = pv.presets.load(path, unit="um")
    assert record["refinement"] == result.graph.graph["refinement"]
    again = pv.extract(pv.segmentation.local_threshold(vol, **record["segmentation"]),
                       refiner=pv.refinement.from_dict(record["refinement"]))
    assert pv.metrics.summary(again.graph) == pv.metrics.summary(result.graph)
