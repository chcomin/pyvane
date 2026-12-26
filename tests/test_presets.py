"""Presets: the record of a run, checked when loaded and read back to repeat the run
(pyvane.presets)."""

import numpy as np
import pytest
import yaml
from conftest import draw_tubes as draw

import pyvane as pv

SETTINGS = {"snr_threshold": 0.2, "background_sigma": 18.16, "min_component_size": 40.0, "max_hole_size": 0.0}


def test_a_preset_is_checked_when_loaded(tmp_path):
    path = tmp_path / "preset.yaml"
    good = {"description": "a test", "unit": "um", "ndim": 2, "segmentation": SETTINGS}
    path.write_text(yaml.safe_dump(good))
    assert pv.presets.load(path, unit="um") == good
    with pytest.raises(ValueError, match="'mm'"):
        pv.presets.load(path, unit="mm")
    incomplete = {key: value for key, value in SETTINGS.items() if key != "snr_threshold"}
    for broken, message in [({"k": 0.2}, "unknown"), ({}, "missing")]:
        path.write_text(yaml.safe_dump({**good, "segmentation": {**incomplete, **broken}}))
        with pytest.raises(ValueError, match=message):
            pv.presets.load(path)
    with pytest.raises(FileNotFoundError):
        pv.presets.load(tmp_path / "no_such_preset.yaml")


def test_a_run_saved_as_a_preset_repeats_the_run(tmp_path):
    rng = np.random.default_rng(0)
    tube = draw((1, 60, 120), [((0, 30, 5), (0, 30, 115)), ((0, 30, 60), (0, 55, 60))], 4)[0]
    vol = pv.Volume(tube + rng.normal(0, 0.05, tube.shape), (0.5, 0.5), {"unit": "um"})
    label = pv.segmentation.local_threshold(vol, **SETTINGS)
    refiner = pv.refinement.default(2).replace(pv.refinement.PruneBulges(min_bulge_size=3.0))
    result = pv.extract(label, refiner=refiner)
    path = tmp_path / "run.yaml"
    pv.presets.save(path, label, result.graph, description="a test run")
    record = pv.presets.load(path, unit="um")
    assert record["refinement"] == result.graph.graph["refinement"]
    again = pv.extract(pv.segmentation.local_threshold(vol, **record["segmentation"]),
                       refiner=pv.refinement.from_dict(record["refinement"]))
    assert pv.metrics.summary(again.graph) == pv.metrics.summary(result.graph)
