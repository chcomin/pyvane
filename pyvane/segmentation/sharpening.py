"""The sharpening of a 3D stack's contrast along z, and the estimate of the microscope's blur along
z that the sharpening needs.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from pyvane.segmentation.contrast import BACKGROUND_SIGMA_UM, local_contrast, noise_level
from pyvane.volume import Volume, as_volume

__all__ = ["estimate_axial_sigma", "sharpen_axially"]

FWHM_TO_SIGMA = 1 / 2.355


def sharpen_axially(contrast: np.ndarray, z_spacing: float, axial_sigma_um: float,
                    alpha: float = 2.0, blur_scale: float = 2.0) -> np.ndarray:
    """The contrast of a 3D stack sharpened along z by unsharp masking.

    A microscope blurs a stack more along its optical axis z than within a slice, which makes the
    label of a vessel taller than the vessel and fills the gap between two vessels at different
    depths. The sharpened contrast is c + ``alpha`` (c - G(c)), where G blurs the contrast c along z
    with a Gaussian of ``blur_scale`` times the microscope's blur. Subtracting the blurred contrast
    lowers the haze above and below each vessel and deepens the dip between two vessels stacked in
    z. With ``alpha`` 2 and ``blur_scale`` 2, this was the largest single improvement of the 3D
    graphs on synthetic stacks (vasynth log E027).

    Args:
        contrast: The contrast of the stack (``local_contrast``), float32.
        z_spacing: The stack's spacing along z, in micrometres.
        axial_sigma_um: The width of the microscope's blur along z, as the standard deviation of a
            Gaussian in micrometres (``estimate_axial_sigma``).
        alpha: The weight of the difference between the contrast and its blurred version.
        blur_scale: The width of the blur subtracted, as a multiple of ``axial_sigma_um``.
    """
    blurred = ndi.gaussian_filter1d(contrast, blur_scale * axial_sigma_um / z_spacing, axis=0)
    return contrast + np.float32(alpha) * (contrast - blurred)


def estimate_axial_sigma(vol: Volume | np.ndarray, spacing=None, smoothing_sigma_um: float = 1.0,
                         background_sigma_um: float = BACKGROUND_SIGMA_UM,
                         min_peak: float = 6.0) -> float:
    """The width of the microscope's blur along z, estimated from the stack itself, as the standard
    deviation of a Gaussian in micrometres.

    The estimate needs no optical parameters. The stack's contrast is computed with smoothing within
    the slices only (``local_contrast``). Its peaks, the 3D local maxima higher than ``min_peak``
    noise levels and at least two slices from the top and bottom, are bright points on vessels; at
    most 4000 of them are used, drawn at random with a fixed seed. At each peak, the width at half
    height of the profile along z is converted to a Gaussian standard deviation (the full width at
    half maximum divided by 2.355), and so are the widths of the four profiles through it within the
    slice (along y, x and the two diagonals), the smallest of which is the vessel's width across.
    The estimate is the median z width over the quarter of the peaks with the smallest width across,
    because the thickness of a wide vessel adds to its profile along z.

    The thickness of even the thinnest vessels still widens the profile, so the estimate is a little
    too large: on synthetic stacks with a known blur, 1.09 to 1.13 times the true value at 10x and
    on confocal stacks, and 1.43 to 1.47 times at 20x, where the blur (0.6 um) is close to the slice
    spacing. On lines with no thickness it is about 0.95 times the true value, because the
    subtraction of each slice's background trims the tails of the profile. For the sharpening, a
    value up to about twice too large costs little, while one too small loses its benefit (vasynth
    logs E027 and E047). Estimate the blur on the stack as acquired, before ``resample``.

    Args:
        vol: A 3D stack, given as a Volume or as an array with ``spacing``.
        smoothing_sigma_um: The standard deviation, in micrometres, of the smoothing within the
            slices; there is none along z.
        background_sigma_um: The standard deviation, in micrometres, of the Gaussian that averages
            the local background, as in ``local_contrast``.
        min_peak: The height of the smallest peak used, in noise levels.

    Raises:
        ValueError: If fewer than 20 peaks can be measured, as in a stack too thin or too faint.
    """
    vol = as_volume(vol, spacing)
    if vol.ndim != 3:
        raise ValueError("the axial blur is estimated on 3D stacks")
    contrast = local_contrast(vol, smoothing_sigma_um=(0.0, smoothing_sigma_um, smoothing_sigma_um),
                              background_sigma_um=background_sigma_um)
    widths = _peak_widths(contrast, vol.spacing, min_peak)
    if len(widths) < 20:
        raise ValueError(f"only {len(widths)} usable peaks: the stack may be too thin or too faint "
                         "to estimate the axial blur; give it instead")
    thin = widths[:, 1] <= np.quantile(widths[:, 1], 0.25)
    return float(np.median(widths[thin, 0]))


def _half_width(profile: np.ndarray, center: int) -> float | None:
    """The width of ``profile`` at half its value at ``center``, in samples, from the first
    crossings of half that value on each side, linearly interpolated; None if a side never falls
    below half.
    """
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
    """For each peak of the contrast (see ``estimate_axial_sigma``), the width of its profile along
    z and the smallest width of its profiles within the slice, both as Gaussian standard deviations
    in
    micrometres: an (n, 2) array.
    """
    noise = noise_level(contrast)
    is_peak = (contrast >= min_peak * noise) & (contrast == ndi.maximum_filter(contrast, size=3))
    is_peak[:2] = is_peak[-2:] = False
    peaks = np.argwhere(is_peak)
    if len(peaks) > max_peaks:
        peaks = peaks[np.random.default_rng(seed).choice(len(peaks), max_peaks, replace=False)]
    dz, dy, dx = spacing
    diagonal = np.hypot(dy, dx)
    directions = (((1, 0), dy), ((0, 1), dx), ((1, 1), diagonal), ((1, -1), diagonal))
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
