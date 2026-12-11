"""Sharpening of the contrast along Z, and the axial blur it needs, estimated from the stack
(vasynth logs E027, E047, E052).

``sharpen_axially`` is unsharp masking along Z: c + alpha (c - G_z(c)), with G_z a Gaussian
along Z of ``blur_scale`` times the objective's axial blur. It lowers the blur above and below
each vessel and deepens the dip between two vessels stacked in Z (E027: alpha 2, blur x2).

``estimate_axial_sigma`` estimates that blur from the image, so no optical parameters are
needed:

1. the contrast: the stack smoothed in XY only, minus each slice's local average
   (``local_contrast``);
2. peaks: 3D local maxima of the contrast above ``min_peak`` noise levels, at least 2 slices from
   the top and bottom (at most 4000 of them, drawn at random with a fixed seed);
3. per peak, the width of the Z profile through it at half its value (linearly interpolated),
   as a Gaussian sigma (FWHM / 2.355), and the same for the four in-plane profiles through it
   (Y, X, the two diagonals), of which the smallest is the vessel's width across;
4. the estimate: the median Z sigma over the peaks of the thinnest quarter (smallest width
   across), so that wide vessels, whose own thickness widens the Z profile, count little.

The vessel's own thickness still widens the Z profile, so on vessels the estimate is a little too
large: on synthetic stacks with a known blur, 1.09-1.13 times the true sigma at 10x and
confocal, 1.43-1.47 times at 20x, where the blur (0.6 um) is close to the slice step. On lines
with no thickness it is about 0.95 times: the per-slice background subtraction trims the
profile's tails. A sharpening sigma too large (up to about 2 times) costs little; too small
loses the gain (E027).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from pyvane.segmentation.contrast import local_contrast, noise_level
from pyvane.volume import Volume, as_volume

__all__ = ["estimate_axial_sigma", "sharpen_axially"]

FWHM_TO_SIGMA = 1 / 2.355


def sharpen_axially(contrast: np.ndarray, z_spacing: float, axial_sigma_um: float, alpha: float = 2.0,
                    blur_scale: float = 2.0) -> np.ndarray:
    """The contrast of a 3D stack sharpened along Z (module docstring).

    Args:
        contrast: The contrast (``local_contrast``), float32.
        z_spacing: The stack's Z spacing, in um.
        axial_sigma_um: The Gaussian sigma of the objective's axial blur, in the units of the Z
            spacing (``estimate_axial_sigma``).
        alpha: The weight of the difference with the blurred contrast.
        blur_scale: The blur of the mask, in units of ``axial_sigma_um``.
    """
    blurred = ndi.gaussian_filter1d(contrast, blur_scale * axial_sigma_um / z_spacing, axis=0)
    return contrast + np.float32(alpha) * (contrast - blurred)


def estimate_axial_sigma(vol: Volume | np.ndarray, spacing=None, smoothing_um: float = 1.0,
                         background_radius_px: float = 40.0, min_peak: float = 6.0) -> float:
    """The Gaussian sigma of the axial blur, in the units of the stack's Z spacing (module
    docstring). Estimate it on the stack as acquired (before ``resample``).

    Args:
        vol: A 3D Volume (or an array with ``spacing``).
        smoothing_um: The in-plane pre-smoothing, in um (none along Z).
        background_radius_px: The local average's window, as in ``local_contrast``.
        min_peak: The smallest peak used, in noise levels.
    """
    vol = as_volume(vol, spacing)
    if vol.ndim != 3:
        raise ValueError("the axial blur is estimated on 3D stacks")
    contrast = local_contrast(vol, smoothing_um=(0.0, smoothing_um, smoothing_um),
                              background_radius_px=background_radius_px)
    widths = _peak_widths(contrast, vol.spacing, min_peak)
    if len(widths) < 20:
        raise ValueError(f"only {len(widths)} usable peaks: the stack may be too thin or too faint "
                         "to estimate the axial blur; give it instead")
    thin = widths[:, 1] <= np.quantile(widths[:, 1], 0.25)
    return float(np.median(widths[thin, 0]))


def _half_width(profile: np.ndarray, center: int) -> float | None:
    """The width of ``profile`` at half its value at ``center``, in samples, from the first
    crossings on each side (linearly interpolated); None if a side never falls below half."""
    peak = profile[center]
    width = 0.0
    for step in (1, -1):
        i = center
        while 0 <= i + step < len(profile) and profile[i + step] >= peak / 2:
            i += step
        if not 0 <= i + step < len(profile):
            return None
        a, b = profile[i], profile[i + step]
        width += abs(i - center) + (a - peak / 2) / max(a - b, 1e-9)
    return width


def _peak_widths(contrast: np.ndarray, spacing, min_peak: float = 6.0, max_peaks: int = 4000,
                 seed: int = 0) -> np.ndarray:
    """Per peak (module docstring), the Z sigma and the smallest in-plane sigma, in um: an
    (n, 2) array."""
    noise = noise_level(contrast)
    is_peak = (contrast >= min_peak * noise) & (contrast == ndi.maximum_filter(contrast, size=3))
    is_peak[:2] = is_peak[-2:] = False
    peaks = np.argwhere(is_peak)
    if len(peaks) > max_peaks:
        peaks = peaks[np.random.default_rng(seed).choice(len(peaks), max_peaks, replace=False)]
    dz, dy, dx = spacing
    directions = (((1, 0), dy), ((0, 1), dx), ((1, 1), np.hypot(dy, dx)), ((1, -1), np.hypot(dy, dx)))
    reach = np.arange(-15, 16)
    rows = []
    for z, y, x in peaks:
        wz = _half_width(contrast[:, y, x], z)
        if wz is None:
            continue
        across = []
        for (vy, vx), step in directions:
            ys = np.clip(y + reach * vy, 0, contrast.shape[1] - 1)
            xs = np.clip(x + reach * vx, 0, contrast.shape[2] - 1)
            w = _half_width(contrast[z, ys, xs], 15)
            if w is not None:
                across.append(w * step)
        if across:
            rows.append((wz * dz * FWHM_TO_SIGMA, min(across) * FWHM_TO_SIGMA))
    return np.array(rows, float).reshape(-1, 2)
