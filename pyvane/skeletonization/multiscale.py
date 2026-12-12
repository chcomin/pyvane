"""The multiscale (salient) skeleton, which keeps only the branches that protrude beyond their
parent vessel at the vessel's own scale.
"""

from __future__ import annotations

import heapq

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt

from pyvane.skeletonization._topology import (
    _ADJ6,
    _ADJ6_PTR,
    _ADJ26,
    _ADJ26_PTR,
    _IN_N18,
    _IS_N6,
    _OFFSETS,
    _is_endpoint,
    _is_simple,
    _neighborhood,
)

COVER_EPS = 1e-3    # relative margin before a scaled ball counts as covered


def skeletonize(image: np.ndarray, spacing=(1.0, 1.0, 1.0), scale: float = 2.0,
                elongation: float = 1.0) -> np.ndarray:
    """The skeleton of a 2D or 3D binary label that keeps only the branches salient at ``scale``.

    Lee-type thinning keeps the free end of every protrusion of the label, whatever its size, so
    every bump of the surface becomes a spur that the refinement must later judge. Here an end
    point is kept only where the label is salient at a scale relative to its local width, following
    the scale axis transform of Giesen, Miklos, Pauly and Wormser (2009). Every voxel x has a ball
    of radius D(x), its distance to the background. Scaled by s = ``scale``, the ball of x is
    *covered* when the scaled ball of another voxel y contains it, that is, when
    s D(y) - |x - y| > s D(x), the distance |x - y| being measured inside the label
    (``uncovered_voxels``). A voxel on a vessel's axis is not covered; the tip of a bump, or of a
    branch that protrudes from its parent by less than about (s - 1) times the parent's radius, lies
    in the parent's scaled ball and is covered. The label is then thinned by removing simple points
    in order of increasing D (distance-ordered homotopic thinning, Pudney 1998), which keeps loops
    as loops, and an end point is removed only if it is covered. A branch therefore survives only if
    it reaches beyond the scaled ball of its parent; a larger ``scale`` removes larger protrusions.

    Args:
        image: The 2D or 3D binary label.
        spacing: The voxel size along (z, y, x), or along (y, x) for a 2D label; distances are
            measured with it.
        scale: The factor s, larger than 1, by which the balls are scaled. A branch survives when it
            protrudes from its parent's surface by more than about (s - 1) times the parent's radius
            minus s times its own radius.
        elongation: The z spacing is divided by this factor, as if the label were that many times
            less tall, for labels stretched by the blur along z.

    Returns:
        The boolean skeleton, with the shape of ``image``.
    """
    image = np.asarray(image) != 0
    is_2d = image.ndim == 2
    spacing = np.array(spacing, float)
    if is_2d:
        image = image[None]
        # one slice: the background planes padded above and below must not count as near
        spacing = np.concatenate([[1e6], spacing[-2:]])
        elongation = 1.0
    spacing[0] /= elongation
    work = np.pad(image, 1)
    distance = distance_transform_edt(work, sampling=spacing)
    uncovered = uncovered_voxels(work, distance, spacing, scale)
    skeleton = _ordered_thinning(work.astype(np.uint8), distance, uncovered)
    out = skeleton[1:-1, 1:-1, 1:-1].astype(bool)
    return out[0] if is_2d else out


def uncovered_voxels(work: np.ndarray, distance: np.ndarray, spacing, scale: float
                     ) -> np.ndarray:
    """The voxels of the label whose scaled ball is contained in no other voxel's scaled ball (the
    discrete scale axis). ``work`` must have a border of background.
    """
    reach = _scaled_reach(work.astype(np.uint8), (scale * distance).astype(np.float64),
                          _step_lengths(spacing))
    return (work != 0) & (reach <= scale * distance * (1 + COVER_EPS) + 1e-9)


def _step_lengths(spacing) -> np.ndarray:
    return np.array([np.sqrt(((np.asarray(o) * spacing) ** 2).sum()) for o in _OFFSETS])


@njit(cache=True)
def _scaled_reach(work, scaled, steps):
    """For each voxel x, the largest value over the voxels y of the scaled radius of y minus the
    distance from y to x, measured along 26-connected paths inside the label (a Dijkstra search
    started from the largest values).
    """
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
    """Removes simple points in order of increasing distance to the background; an end point is
    removed only if it is covered. A point that cannot be removed yet is tried again when one of its
    neighbours is removed.
    """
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
