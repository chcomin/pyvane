"""The local contrast of an image and its noise level.

The **contrast** is the image smoothed by a Gaussian of ``smoothing_um`` (per axis, in um),
minus its local average (a Gaussian of ``background_radius_px`` / 2 pixels, within each slice
in 3D, on the image in 2D). The **noise level** is the robust standard deviation of the
contrast: 1.4826 times its median absolute deviation (over every third pixel in Y and X).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from pyvane.volume import Volume, as_volume

__all__ = ["local_contrast", "noise_level"]


def local_contrast(vol: Volume | np.ndarray, smoothing_um: float | tuple = 1.0,
                   background_radius_px: float = 40.0, spacing=None) -> np.ndarray:
    """The contrast of the module docstring, float32.

    Args:
        vol: A 2D image or 3D stack, a Volume (or an array with ``spacing``).
        smoothing_um: The pre-smoothing Gaussian's sigma, one value or one per axis, in um; a
            zero means no smoothing along that axis.
        background_radius_px: The local average's window: a Gaussian of this / 2 pixels.
    """
    vol = as_volume(vol, spacing)
    sigma = np.broadcast_to(np.asarray(smoothing_um, float), (vol.ndim,)) / np.asarray(vol.spacing, float)
    data = vol.data.astype(np.float32)
    if vol.ndim == 2:
        smooth = ndi.gaussian_filter(data, sigma) if sigma.any() else data
        return smooth - ndi.gaussian_filter(smooth, background_radius_px / 2.0)
    if sigma[0] > 0:
        data = ndi.gaussian_filter1d(data, sigma[0], axis=0)
    for i in range(data.shape[0]):
        smooth = ndi.gaussian_filter(data[i], sigma[1:]) if sigma[1:].any() else data[i].copy()
        data[i] = smooth - ndi.gaussian_filter(smooth, background_radius_px / 2.0)
    return data


def noise_level(contrast: np.ndarray) -> float:
    """1.4826 times the median absolute deviation of the contrast, over every third pixel in Y
    and X: the robust standard deviation of its noise."""
    sample = contrast[..., ::3, ::3]
    return float(1.4826 * np.median(np.abs(sample - np.median(sample))))
