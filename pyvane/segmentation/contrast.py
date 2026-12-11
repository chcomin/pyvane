"""The local contrast of an image and the noise level of that contrast, on which the segmentation
thresholds.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from pyvane.volume import Volume, as_volume

__all__ = ["BACKGROUND_SIGMA_UM", "local_contrast", "noise_level"]

# The default standard deviation, in micrometres, of the Gaussian that averages the local background
BACKGROUND_SIGMA_UM = 18.16


def local_contrast(vol: Volume | np.ndarray, smoothing_sigma_um: float | tuple = 1.0,
                   background_sigma_um: float = BACKGROUND_SIGMA_UM, spacing=None) -> np.ndarray:
    """The local contrast of an image: the image smoothed by a Gaussian, minus its local background.

    Fluorescence images are rarely evenly lit: the background is brighter in some regions than in
    others, so a vessel is recognized by being brighter than its surroundings rather than by its
    absolute brightness. The image is first smoothed by a Gaussian whose width is given in
    micrometres, to reduce the noise of single pixels. The local background, the average of the
    smoothed image over a large neighbourhood of each pixel (a Gaussian of standard deviation
    ``background_sigma_um`` along y and x), is then subtracted. The neighbourhood must be much
    wider than the largest vessels, or they raise their own background. In a 3D stack the
    background is computed within each slice, because the brightness of a stack often changes
    with depth. The contrast is near zero on the background, positive on vessels, and negative
    next to bright vessels.

    Args:
        vol: A 2D image or 3D stack, given as a Volume or as an array with ``spacing``.
        smoothing_sigma_um: The standard deviation, in micrometres, of the smoothing Gaussian: one
            value for every axis or one value per axis. Zero along an axis means no smoothing
            along it.
        background_sigma_um: The standard deviation, in micrometres, of the Gaussian that averages
            the local background, along y and x.

    Returns:
        The contrast, a float32 array with the shape of the image.
    """
    vol = as_volume(vol, spacing)
    spacing = np.asarray(vol.spacing, float)
    sigma = np.broadcast_to(np.asarray(smoothing_sigma_um, float), (vol.ndim,)) / spacing
    background_sigma = background_sigma_um / spacing[-2:]          # in pixels, along (y, x)
    data = vol.data.astype(np.float32)
    if vol.ndim == 2:
        smooth = ndi.gaussian_filter(data, sigma) if sigma.any() else data
        return smooth - ndi.gaussian_filter(smooth, background_sigma)
    if sigma[0] > 0:
        data = ndi.gaussian_filter1d(data, sigma[0], axis=0)
    for i in range(data.shape[0]):
        smooth = ndi.gaussian_filter(data[i], sigma[1:]) if sigma[1:].any() else data[i].copy()
        data[i] = smooth - ndi.gaussian_filter(smooth, background_sigma)
    return data


def noise_level(contrast: np.ndarray) -> float:
    """The noise level of a contrast: a robust estimate of the standard deviation of its noise.

    It is 1.4826 times the median absolute deviation of the contrast, which equals the standard
    deviation for Gaussian noise and is barely changed by the vessels, since they cover a small
    fraction of the image. The median is taken over every third pixel along y and x, to save time. A
    threshold expressed in noise levels carries over between images of different brightness taken
    with the same microscope.
    """
    sample = contrast[..., ::3, ::3]
    return float(1.4826 * np.median(np.abs(sample - np.median(sample))))
