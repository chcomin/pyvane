"""Multiscale skeleton: thinning that keeps only the branches salient at the vessel's own scale
(the "salient skeleton" of the pyvane branch salient-skeleton, cd6b698).

Lee-type thinning keeps the free end of every protrusion of the label, whatever its size, so
every bump of the surface becomes a spur that refinement must later guess about. Here the
end points are kept only where the label is salient at a scale ``scale`` relative to the
local width, following the scale axis transform (Giesen, Miklos, Pauly, Wormser 2009):

- Every voxel x has a ball of radius D(x), its distance to the background. Scaled by
  ``scale`` (s > 1), the ball of x is *covered* when another voxel's scaled ball contains it:
  s D(y) - |x - y| > s D(x) for some y, the distance |x - y| measured inside the label. A
  voxel on the axis of a vessel is not covered; the tip of a bump, or of a branch that
  protrudes from its parent by less than about (s - 1) times the parent's radius, lies in the
  parent's scaled ball and is covered. Larger s removes larger protrusions.
- The label is thinned by removing simple points (the topology is preserved: loops stay
  loops) in order of increasing D (distance-ordered homotopic thinning, Pudney 1998). An end
  point is kept only if it is not covered, so a branch survives only if it reaches beyond the
  scaled balls of its parent.

Distances are in physical units (``spacing``). ``elongation`` divides the z spacing, as if the
label were that many times less tall (axially blurred labels).
"""

from __future__ import annotations

import heapq

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt

from pyvane.skeletonization._topology import (_ADJ6, _ADJ6_PTR, _ADJ26, _ADJ26_PTR, _IN_N18,
                                              _IS_N6, _OFFSETS, _is_endpoint, _is_simple,
                                              _neighborhood)

COVER_EPS = 1e-3    # relative margin before a scaled ball counts as covered


def skeletonize(mask: np.ndarray, spacing=(1.0, 1.0, 1.0), scale: float = 2.0,
                elongation: float = 1.0) -> np.ndarray:
    """One-voxel-wide skeleton of a 3D binary label with the branches salient at ``scale``.

    Args:
        mask: 2D or 3D binary label.
        spacing: Voxel size (z, y, x), or (y, x) for a 2D label.
        scale: The scale factor s of the scaled balls (> 1). A branch survives when it
            protrudes from its parent's surface by more than about (s - 1) times the
            parent's radius minus s times its own radius.
        elongation: The z spacing is divided by it.

    Returns:
        Boolean skeleton with the shape of ``mask``.
    """
    mask = np.asarray(mask) != 0
    is_2d = mask.ndim == 2
    spacing = np.array(spacing, float)
    if is_2d:
        mask = mask[None]
        # one slice: the background planes padded above and below must not count as near
        spacing = np.concatenate([[1e6], spacing[-2:]])
        elongation = 1.0
    spacing[0] /= elongation
    work = np.pad(mask, 1)
    distance = distance_transform_edt(work, sampling=spacing)
    uncovered = uncovered_voxels(work, distance, spacing, scale)
    skeleton = _ordered_thinning(work.astype(np.uint8), distance, uncovered)
    out = skeleton[1:-1, 1:-1, 1:-1].astype(bool)
    return out[0] if is_2d else out


def uncovered_voxels(work: np.ndarray, distance: np.ndarray, spacing, scale: float
                     ) -> np.ndarray:
    """Voxels of the label whose scaled ball no other voxel's scaled ball contains (the
    discrete scale axis). ``work`` must have a background border."""
    reach = _scaled_reach(work.astype(np.uint8), (scale * distance).astype(np.float64),
                          _step_lengths(spacing))
    return (work != 0) & (reach <= scale * distance * (1 + COVER_EPS) + 1e-9)


def _step_lengths(spacing) -> np.ndarray:
    return np.array([np.sqrt(((np.asarray(o) * spacing) ** 2).sum()) for o in _OFFSETS])


@njit(cache=True)
def _scaled_reach(work, scaled, steps):
    """max over y of (scaled(y) - |x - y|), the distance measured along 26-connected paths
    inside the label (Dijkstra from the largest values down)."""
    nz, ny, nx = work.shape
    reach = scaled.copy()
    done = np.zeros(work.shape, np.bool_)
    heap = [(-reach[0, 0, 0], 0, 0, 0)]
    heap.pop()
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                if work[z, y, x]:
                    heap.append((-reach[z, y, x], z, y, x))
    heapq.heapify(heap)
    while heap:
        key, z, y, x = heapq.heappop(heap)
        if done[z, y, x] or -key < reach[z, y, x]:
            continue
        done[z, y, x] = True
        for i in range(27):
            if i == 13:
                continue
            a = z + _OFFSETS[i, 0]
            b = y + _OFFSETS[i, 1]
            c = x + _OFFSETS[i, 2]
            if not work[a, b, c] or done[a, b, c]:
                continue
            value = reach[z, y, x] - steps[i]
            if value > reach[a, b, c]:
                reach[a, b, c] = value
                heapq.heappush(heap, (-value, a, b, c))
    return reach


def _ordered_thinning(work: np.ndarray, distance: np.ndarray, uncovered: np.ndarray
                      ) -> np.ndarray:
    return _thin(work, distance.astype(np.float64), uncovered, np.ones(27, np.bool_), _IN_N18,
                 _IS_N6, _ADJ26_PTR, _ADJ26, _ADJ6_PTR, _ADJ6, _OFFSETS)


@njit(cache=True)
def _is_border(work, z, y, x, offsets):
    for i in (4, 10, 12, 14, 16, 22):     # the 6-neighbors
        if not work[z + offsets[i, 0], y + offsets[i, 1], x + offsets[i, 2]]:
            return True
    return False


@njit(cache=True)
def _thin(work, distance, uncovered, all_true, in_n18, is_n6, p26, a26, p6, a6, offsets):
    """Removes simple points in order of increasing distance; an end point is removed only if
    it is covered. A point that cannot be removed now is tried again when a neighbor goes."""
    queued = np.zeros(work.shape, np.bool_)
    heap = [(0.0, 0, 0, 0)]
    heap.pop()
    nz, ny, nx = work.shape
    for z in range(1, nz - 1):
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                if work[z, y, x] and _is_border(work, z, y, x, offsets):
                    heap.append((distance[z, y, x], z, y, x))
                    queued[z, y, x] = True
    heapq.heapify(heap)
    nb = np.empty(27, np.uint8)
    while heap:
        _, z, y, x = heapq.heappop(heap)
        queued[z, y, x] = False
        if not work[z, y, x]:
            continue
        _neighborhood(work, z, y, x, nb)
        if _is_endpoint(nb) and uncovered[z, y, x]:
            continue
        if not _is_simple(nb, all_true, in_n18, is_n6, p26, a26, p6, a6):
            continue
        work[z, y, x] = 0
        for i in range(27):
            a = z + offsets[i, 0]
            b = y + offsets[i, 1]
            c = x + offsets[i, 2]
            if i != 13 and work[a, b, c] and not queued[a, b, c]:
                heapq.heappush(heap, (distance[a, b, c], a, b, c))
                queued[a, b, c] = True
    return work
