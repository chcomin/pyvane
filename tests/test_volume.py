"""Volume (data and spacing), the axial correction, and resample_z."""

import numpy as np
import pytest

from pyvane.volume import Volume, resample_z


def test_volume_checks_its_spacing():
    with pytest.raises(ValueError):
        Volume(np.zeros((4, 4)), spacing=(1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        Volume(np.zeros(4))
    assert Volume(np.zeros((2, 3, 4))).spacing == (1.0, 1.0, 1.0)


def test_resample_interpolates_linearly_along_z():
    vol = Volume(np.arange(4 * 2 * 2, dtype=float).reshape(4, 2, 2), (2.0, 1.0, 1.0), {"path": "x"})
    out = resample_z(vol)
    assert out.spacing == (1.0, 1.0, 1.0) and out.shape == (7, 2, 2)
    assert np.allclose(out.data[:, 0, 0], np.arange(7) * 2.0)
    assert out.metadata["resampled_from"] == (2.0, 1.0, 1.0) and out.metadata["path"] == "x"
    with pytest.raises(ValueError):
        resample_z(Volume(np.zeros((4, 4))))


def test_axial_correction_scales_the_measures_z_only():
    vol = Volume(np.zeros((4, 5, 6)), (1.0, 0.5, 0.5))
    corrected = vol.with_axial_correction(1.4).with_axial_correction(2.0)
    assert corrected.spacing == vol.spacing                     # the processing's spacing is kept
    assert np.allclose(corrected.corrected_spacing, (2.8, 0.5, 0.5)) and np.isclose(corrected.axial_correction, 2.8)
    assert vol.corrected_spacing == vol.spacing
    with pytest.raises(ValueError):
        Volume(np.zeros((5, 6))).with_axial_correction(1.4)
