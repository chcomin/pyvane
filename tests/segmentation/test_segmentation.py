"""The segmentation: the local threshold in noise units, the clean-up of the label, the axial
sharpening and the estimate of the axial blur (pyvane.segmentation)."""

import math

import numpy as np
import pytest

from pyvane import segmentation as seg
from pyvane.volume import Volume

# The contrast's settings of the tests, in voxels (the images have a spacing of 1)
CONTRAST = {"smoothing_sigma_vox": 1.0, "background_sigma": 18.16}


def tube_image(shape, radius, rng, noise=0.05):
    """A bright tube along X through the middle, on noise."""
    grids = np.indices(shape)
    center = [(n - 1) / 2 for n in shape[:-1]]
    d = np.sqrt(sum((g - c) ** 2 for g, c in zip(grids[:-1], center)))
    return (d <= radius).astype(float) + rng.normal(0, noise, shape)


def test_local_threshold_finds_a_tube_in_2d_and_3d():
    rng = np.random.default_rng(0)
    for shape in ((64, 200), (24, 40, 160)):
        image = tube_image(shape, 3, rng)
        label = seg.local_threshold(Volume(image), snr_threshold=3.0, **CONTRAST, min_component_size=20.0,
                                    max_hole_size=0.0)
        truth = image > 0.5
        assert (label.data & truth).sum() > 0.9 * truth.sum()
        assert (label.data & ~truth).sum() < truth.sum()      # the smoothing widens it by about a voxel
        assert label.metadata["segmentation"]["snr_threshold"] == 3.0
        contrast = seg.local_contrast(Volume(image), **CONTRAST)
        assert contrast.shape == shape and seg.noise_level(contrast) > 0


def test_small_components_and_holes():
    rng = np.random.default_rng(1)
    image = tube_image((64, 200), 6, rng, noise=0.01)
    image[5:7, 5:7] += 1.0                            # a 4-voxel blob
    image[31:33, 100:102] -= 1.0                      # a 4-voxel hole inside the tube

    def label(**cleanup):
        return seg.local_threshold(Volume(image), snr_threshold=3.0, smoothing_sigma_vox=0.1, background_sigma=18.16,
                                   **cleanup).data
    keep_all = label(min_component_size=0.0, max_hole_size=0.0)
    assert keep_all[5, 5] and not keep_all[31, 100]
    cleaned = label(min_component_size=10.0, max_hole_size=10.0)
    assert not cleaned[5, 5] and cleaned[31, 100]
    # the same clean-up by the functions themselves
    raw = Volume(keep_all)
    assert np.array_equal(seg.fill_holes(seg.remove_small_components(raw, 10.0), 10.0).data, cleaned)


def test_axial_sharpening_narrows_a_vessel_blurred_along_z():
    rng = np.random.default_rng(2)
    image = tube_image((40, 40, 120), 2, rng, noise=0.02)
    from scipy.ndimage import gaussian_filter1d
    blurred = gaussian_filter1d(image, 3.0, axis=0)
    settings = {"snr_threshold": 3.0, **CONTRAST, "min_component_size": 412, "max_hole_size": 412}
    plain = seg.local_threshold(Volume(blurred), **settings).data
    sharp = seg.local_threshold(Volume(blurred), **settings, axial_sigma=3.0).data
    extent = lambda label: label[:, 20, 60].sum()
    assert extent(sharp) < extent(plain)
    with pytest.raises(ValueError):
        seg.local_threshold(Volume(image[20]), **settings, axial_sigma=3.0)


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
    settings = {"snr_threshold": 2.5, **CONTRAST, "min_component_size": 412, "max_hole_size": 412}
    alone = seg.local_threshold(Volume(image), **settings, axial_sigma=2.0, signal_floor=0.0).data
    floored = seg.local_threshold(Volume(image), **settings, axial_sigma=2.0).data
    assert alone[22:28, 80, 80].all() and alone[22:28].sum() > 10000
    assert not floored[20:, 80, 80].any() and floored[22:28].sum() < 0.1 * alone[22:28].sum()
    assert (floored[4:20] == alone[4:20]).mean() > 0.99            # the tissue's label is unchanged


def test_estimate_axial_sigma_on_thin_vessels_blurred_along_z():
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    rng = np.random.default_rng(4)
    image = np.zeros((40, 120, 120))
    for y in range(10, 110, 12):                        # thin vessels in the XY plane, at several depths
        image[10 + (y % 20), y, 5:115] = 1.0
    true_sigma = 3.0                                    # slices of 1 um
    image = gaussian_filter1d(gaussian_filter(image, (0, 1.0, 1.0)), true_sigma, axis=0)
    image += rng.normal(0, 0.002, image.shape)
    estimate = seg.estimate_axial_sigma(Volume(image, (1.0, 1.0, 1.0)), **CONTRAST)
    assert 0.9 * true_sigma <= estimate <= 1.5 * true_sigma     # lines: about 0.95 (module docstring)
    assert np.isclose(seg.estimate_axial_sigma(Volume(image, (1.4, 1.0, 1.0)), **CONTRAST), 1.4 * estimate)


def test_the_smoothing_is_in_voxels_and_none_means_none():
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(5)
    for shape in ((64, 100), (24, 40, 60)):
        image = tube_image(shape, 3, rng).astype(np.float32)
        vol = Volume(image, (0.5,) * len(shape))
        default = seg.local_contrast(vol, background_sigma=9.0)
        none = seg.local_contrast(vol, background_sigma=9.0, smoothing_sigma_vox=None)
        assert np.array_equal(none, seg.local_contrast(vol, background_sigma=9.0, smoothing_sigma_vox=0.0))
        # smoothing by 1 voxel, whatever the spacing, before the background is subtracted
        smooth = Volume(gaussian_filter(image, 1.0), vol.spacing)
        expected = seg.local_contrast(smooth, background_sigma=9.0, smoothing_sigma_vox=None)
        assert np.allclose(default, expected, atol=1e-5)


def test_holes_are_filled_by_their_size_wherever_they_are():
    label = np.zeros((60, 60), bool)
    label[10:50, 10:50] = True
    label[16:44, 16:44] = False                        # a loop of vessels around 784 voxels of tissue
    label[28:32, 0:10] = True                          # a vessel from the side of the image to the loop
    small = label.copy()
    small[12, 30] = small[30, 0] = False               # a hole in a vessel, another at the side
    assert np.array_equal(seg.fill_holes(small, 5.0).data, label)
    assert np.array_equal(seg.fill_holes(small, 0.0).data, small)

    tube = np.zeros((20, 20, 40), bool)
    tube[5:15, 5:15] = True
    holed = tube.copy()
    holed[9:11, 9:11, 20:22] = holed[9:11, 9:11, 0] = False
    assert np.array_equal(seg.fill_holes(holed, 10.0).data, tube)


def test_an_unlimited_hole_size_fills_all_but_the_largest_region():
    label = np.zeros((60, 60), bool)
    label[10:50, 10:50] = True
    filled = label.copy()
    label[16:44, 16:44] = False
    assert np.array_equal(seg.fill_holes(label, math.inf).data, filled)
