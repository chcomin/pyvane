"""The segmentation: the local threshold in noise units, the clean-up of the label, the axial
sharpening and the estimate of the axial blur (pyvane.segmentation)."""

import math

import numpy as np
import pytest

from pyvane import segmentation as seg
from pyvane.volume import Volume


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
        label = seg.local_threshold(Volume(image), k=3.0, smoothing_sigma_um=1.0, min_component=20.0, max_hole=0.0)
        truth = image > 0.5
        assert (label.data & truth).sum() > 0.9 * truth.sum()
        assert (label.data & ~truth).sum() < truth.sum()      # the smoothing widens it by about a pixel
        assert label.meta["segmentation"]["k"] == 3.0
        contrast = seg.local_contrast(Volume(image))
        assert contrast.shape == shape and seg.noise_level(contrast) > 0


def test_small_components_and_holes():
    rng = np.random.default_rng(1)
    image = tube_image((64, 200), 6, rng, noise=0.01)
    image[5:7, 5:7] += 1.0                            # a 4-pixel blob
    image[31:33, 100:102] -= 1.0                      # a 4-pixel hole inside the tube

    def label(**cleanup):
        return seg.local_threshold(Volume(image), k=3.0, smoothing_sigma_um=0.1, **cleanup).data
    keep_all = label(min_component=0.0, max_hole=0.0)
    assert keep_all[5, 5] and not keep_all[31, 100]
    cleaned = label(min_component=10.0, max_hole=10.0)
    assert not cleaned[5, 5] and cleaned[31, 100]
    assert label(min_component=10.0, max_hole=math.inf)[31, 100]
    # the same clean-up by the functions themselves
    raw = Volume(keep_all)
    assert np.array_equal(seg.fill_holes(seg.remove_small_components(raw, 10.0), 10.0).data, cleaned)


def test_axial_sharpening_narrows_a_vessel_blurred_along_z():
    rng = np.random.default_rng(2)
    image = tube_image((40, 40, 120), 2, rng, noise=0.02)
    from scipy.ndimage import gaussian_filter1d
    blurred = gaussian_filter1d(image, 3.0, axis=0)
    plain = seg.local_threshold(Volume(blurred), k=3.0).data
    sharp = seg.local_threshold(Volume(blurred), k=3.0, axial_sigma_um=3.0).data
    extent = lambda label: label[:, 20, 60].sum()
    assert extent(sharp) < extent(plain)
    with pytest.raises(ValueError):
        seg.local_threshold(Volume(image[20]), k=3.0, axial_sigma_um=3.0)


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
    alone = seg.local_threshold(Volume(image), k=2.5, axial_sigma_um=2.0, signal_floor=0.0).data
    floored = seg.local_threshold(Volume(image), k=2.5, axial_sigma_um=2.0).data
    assert alone[22:28, 80, 80].all() and alone[22:28].sum() > 10000
    assert not floored[20:, 80, 80].any() and floored[22:28].sum() < 0.1 * alone[22:28].sum()
    assert (floored[4:20] == alone[4:20]).mean() > 0.99            # the tissue's label is unchanged


def test_defaults_per_dimension():
    assert seg.DEFAULTS[3]["k"] == 2.5 and seg.DEFAULTS[3]["max_hole"] == math.inf
    assert seg.DEFAULTS[2] == {"k": 0.2, "min_component": 40.0, "max_hole": 0.0}
    image = tube_image((64, 200), 3, np.random.default_rng(5))
    assert np.array_equal(seg.local_threshold(Volume(image)).data,
                          seg.local_threshold(Volume(image), k=0.2, min_component=40.0, max_hole=0.0).data)


def test_estimate_axial_sigma_on_thin_vessels_blurred_along_z():
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    rng = np.random.default_rng(4)
    image = np.zeros((40, 120, 120))
    for y in range(10, 110, 12):                        # thin vessels in the XY plane, at several depths
        image[10 + (y % 20), y, 5:115] = 1.0
    true_sigma = 3.0                                    # slices of 1 um
    image = gaussian_filter1d(gaussian_filter(image, (0, 1.0, 1.0)), true_sigma, axis=0)
    image += rng.normal(0, 0.002, image.shape)
    estimate = seg.estimate_axial_sigma(Volume(image, (1.0, 1.0, 1.0)))
    assert 0.9 * true_sigma <= estimate <= 1.5 * true_sigma     # lines: about 0.95 (module docstring)
    assert np.isclose(seg.estimate_axial_sigma(Volume(image, (1.4, 1.0, 1.0))), 1.4 * estimate)
