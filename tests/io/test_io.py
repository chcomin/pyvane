"""The image readers (pyvane.io)."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from pyvane import io

CZI = sorted(Path("/mnt/data/chcomin/cortex/images").glob("*.czi"))[:1] if Path("/mnt/data/chcomin/cortex/images").exists() else []


def test_read_image_tif(tmp_path):
    data = np.random.default_rng(3).integers(0, 100, (5, 30, 40)).astype(np.uint16)
    tifffile.imwrite(tmp_path / "stack.tif", data)
    vol = io.read_image(tmp_path / "stack.tif")
    assert vol.ndim == 3 and np.array_equal(vol.data, data) and vol.metadata["path"].endswith("stack.tif")
    assert vol.spacing == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="supported"):
        io.read_image(tmp_path / "stack.png")


def test_read_tiff_spacing_from_the_resolution_tags(tmp_path):
    data = np.zeros((30, 40), np.uint8)
    tifffile.imwrite(tmp_path / "image.tif", data, resolution=(1 / 0.5, 1 / 0.25))   # voxels per unit, x then y
    vol = io.read_tiff(tmp_path / "image.tif")
    assert vol.spacing == pytest.approx((0.25, 0.5))                                # (y, x)


@pytest.mark.skipif(not CZI, reason="no CZI sample on this machine")
def test_read_czi_reads_the_optics():
    vol = io.read_czi(CZI[0], channel="488")
    assert vol.ndim == 3 and len(vol.spacing) == 3
    for key in ("numerical_aperture", "emission_wavelength_um", "acquisition_mode", "magnification", "channel"):
        assert vol.metadata[key] is not None


@pytest.mark.skipif(not CZI, reason="no CZI sample on this machine")
def test_read_czi_axial_correction():
    plain = io.read_czi(CZI[0], channel="488")
    corrected = io.read_czi(CZI[0], channel="488", axial_correction=1.4)
    assert corrected.spacing == plain.spacing
    assert np.isclose(corrected.corrected_spacing[0], 1.4 * plain.spacing[0])
