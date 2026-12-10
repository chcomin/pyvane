"""Volume, resample, the local threshold in noise units (pyvane.segment) and the image readers."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from pyvane import io, segment as seg
from pyvane.segmentation.local_threshold import vessel_segmentation
from pyvane.volume import Volume, resample

CZI = sorted(Path("/mnt/data/chcomin/cortex/images").glob("*.czi"))[:1] if Path("/mnt/data/chcomin/cortex/images").exists() else []


def tube_image(shape, radius, rng, noise=0.05):
    """A bright tube along X through the middle, on noise."""
    grids = np.indices(shape)
    center = [(n - 1) / 2 for n in shape[:-1]]
    d = np.sqrt(sum((g - c) ** 2 for g, c in zip(grids[:-1], center)))
    return (d <= radius).astype(float) + rng.normal(0, noise, shape)


def test_volume_checks_its_spacing():
    with pytest.raises(ValueError):
        Volume(np.zeros((4, 4)), spacing=(1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        Volume(np.zeros(4))
    assert Volume(np.zeros((2, 3, 4))).spacing == (1.0, 1.0, 1.0)


def test_resample_interpolates_linearly_along_z():
    vol = Volume(np.arange(4 * 2 * 2, dtype=float).reshape(4, 2, 2), (2.0, 1.0, 1.0), {"path": "x"})
    out = resample(vol)
    assert out.spacing == (1.0, 1.0, 1.0) and out.shape == (7, 2, 2)
    assert np.allclose(out.data[:, 0, 0], np.arange(7) * 2.0)
    assert out.meta["resampled_from"] == (2.0, 1.0, 1.0) and out.meta["path"] == "x"
    with pytest.raises(ValueError):
        resample(Volume(np.zeros((4, 4))))


def test_local_threshold_finds_a_tube_in_2d_and_3d():
    rng = np.random.default_rng(0)
    for shape in ((64, 200), (24, 40, 160)):
        image = tube_image(shape, 3, rng)
        segmenter = seg.LocalThreshold(k=3.0, smoothing_um=1.0, min_component=20.0, max_hole=0.0)
        label = segmenter.apply(Volume(image))
        truth = image > 0.5
        assert (label.data & truth).sum() > 0.9 * truth.sum()
        assert (label.data & ~truth).sum() < truth.sum()      # the smoothing widens it by about a pixel
        assert segmenter.last_info["noise"] > 0 and segmenter.last_info["contrast"].shape == shape


def test_small_components_and_holes():
    rng = np.random.default_rng(1)
    image = tube_image((64, 200), 6, rng, noise=0.01)
    image[5:7, 5:7] += 1.0                            # a 4-pixel blob
    image[31:33, 100:102] -= 1.0                      # a 4-pixel hole inside the tube
    keep_all = seg.LocalThreshold(k=3.0, smoothing_um=0.1, min_component=0.0, max_hole=0.0).apply(Volume(image)).data
    assert keep_all[5, 5] and not keep_all[31, 100]
    cleaned = seg.LocalThreshold(k=3.0, smoothing_um=0.1, min_component=10.0, max_hole=10.0).apply(Volume(image)).data
    assert not cleaned[5, 5] and cleaned[31, 100]
    filled = seg.LocalThreshold(k=3.0, smoothing_um=0.1, min_component=10.0, max_hole=None).apply(Volume(image)).data
    assert filled[31, 100]


def test_axial_sharpening_narrows_a_vessel_blurred_along_z():
    rng = np.random.default_rng(2)
    image = tube_image((40, 40, 120), 2, rng, noise=0.02)
    from scipy.ndimage import gaussian_filter1d
    blurred = gaussian_filter1d(image, 3.0, axis=0)
    plain = seg.LocalThreshold(k=3.0).apply(Volume(blurred)).data
    sharp = seg.LocalThreshold(k=3.0, sharpening=seg.AxialSharpening(3.0)).apply(Volume(blurred)).data
    extent = lambda label: label[:, 20, 60].sum()
    assert extent(sharp) < extent(plain)
    with pytest.raises(ValueError):
        seg.LocalThreshold(k=3.0, sharpening=seg.AxialSharpening(3.0)).apply(Volume(image[20]))


def test_sharpening_adds_no_label_beyond_the_tissue():
    """A bright plate with a dark hole in slices 4-19 (the tissue) and only noise above: the
    hole's contrast is far below zero, and the sharpening alone turns it into positive values
    in the slices above the tissue (vasynth E052). The signal floor keeps the label where the
    contrast before sharpening shows signal."""
    rng = np.random.default_rng(3)
    y, x = np.indices((160, 160))
    plate = (np.abs(y - 80) <= 20) & (np.abs(x - 80) <= 20) & (np.hypot(y - 80, x - 80) > 7)
    image = np.zeros((40, 160, 160))
    image[4:20][:, plate] = 3.0
    image += rng.normal(0, 0.05, image.shape)
    alone = seg.LocalThreshold(k=2.5, sharpening=seg.AxialSharpening(2.0, signal_floor=0.0)).apply(Volume(image)).data
    floored = seg.LocalThreshold(k=2.5, sharpening=seg.AxialSharpening(2.0)).apply(Volume(image)).data
    assert alone[22:28, 80, 80].all() and alone[22:28].sum() > 10000
    assert not floored[20:, 80, 80].any() and floored[22:28].sum() < 0.1 * alone[22:28].sum()
    assert (floored[4:20] == alone[4:20]).mean() > 0.99            # the tissue's label is unchanged


def test_defaults_per_dimension():
    assert seg.default(3).k == 2.5 and seg.default(3).max_hole is None
    assert seg.default(2).k == 0.2 and seg.default(2).max_hole == 0.0 and seg.default(2).min_component == 40.0
    with pytest.raises(ValueError):
        seg.default(2, sharpening=seg.AxialSharpening(1.0))


def test_read_image_tif_and_raw_threshold_wrapper(tmp_path):
    data = np.random.default_rng(3).integers(0, 100, (5, 30, 40)).astype(np.uint16)
    tifffile.imwrite(tmp_path / "stack.tif", data)
    vol = io.read_image(tmp_path / "stack.tif")
    assert vol.ndim == 3 and np.array_equal(vol.data, data) and vol.meta["path"].endswith("stack.tif")
    out = vessel_segmentation(vol, threshold=10.0, sigma=(1.0, 1.0, 1.0), radius=10, comp_size=5)
    assert isinstance(out, Volume) and out.spacing == vol.spacing and out.data.dtype == bool
    assert isinstance(vessel_segmentation(data, threshold=10.0, radius=10, comp_size=5), np.ndarray)


@pytest.mark.skipif(not CZI, reason="no CZI sample on this machine")
def test_read_czi_reads_the_optics():
    vol = io.read_czi(CZI[0], channel="488")
    assert vol.ndim == 3 and len(vol.spacing) == 3
    for key in ("numerical_aperture", "emission_wavelength_um", "acquisition_mode", "magnification", "channel"):
        assert vol.meta[key] is not None


def test_axial_correction_scales_the_measures_z_only():
    vol = Volume(np.zeros((4, 5, 6)), (1.0, 0.5, 0.5))
    corrected = vol.with_axial_correction(1.4).with_axial_correction(2.0)
    assert corrected.spacing == vol.spacing                     # the processing's spacing is kept
    assert np.allclose(corrected.measure_spacing, (2.8, 0.5, 0.5)) and np.isclose(corrected.axial_correction, 2.8)
    assert vol.measure_spacing == vol.spacing
    with pytest.raises(ValueError):
        Volume(np.zeros((5, 6))).with_axial_correction(1.4)


def test_estimate_axial_sigma_on_thin_vessels_blurred_along_z():
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    from pyvane.optics import estimate_axial_sigma
    rng = np.random.default_rng(4)
    image = np.zeros((40, 120, 120))
    for y in range(10, 110, 12):                        # thin vessels in the XY plane, at several depths
        image[10 + (y % 20), y, 5:115] = 1.0
    true_sigma = 3.0                                    # slices of 1 um
    image = gaussian_filter1d(gaussian_filter(image, (0, 1.0, 1.0)), true_sigma, axis=0)
    image += rng.normal(0, 0.002, image.shape)
    estimate = estimate_axial_sigma(Volume(image, (1.0, 1.0, 1.0)))
    assert 0.9 * true_sigma <= estimate <= 1.5 * true_sigma     # lines: about 0.95 (module docstring)
    assert np.isclose(estimate_axial_sigma(Volume(image, (1.4, 1.0, 1.0))), 1.4 * estimate)


@pytest.mark.skipif(not CZI, reason="no CZI sample on this machine")
def test_read_czi_axial_correction():
    plain = io.read_czi(CZI[0], channel="488")
    corrected = io.read_czi(CZI[0], channel="488", axial_correction=1.4)
    assert corrected.spacing == plain.spacing
    assert np.isclose(corrected.measure_spacing[0], 1.4 * plain.spacing[0])
