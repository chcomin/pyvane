"""Corrected Lee thinning: directional 3D thinning (Lee, Kashyap & Chu 1994 scheme) that
preserves the end points.

scikit-image's ``skeletonize`` for 3D images (Lee's method) checks the end-point condition only
when the candidate points of a sub-iteration are collected, not when they are deleted one after
the other. Objects of even width therefore erode from their free ends: an isolated 2 x 2 or
4 x 4 bar disappears completely, and leaf branches of even width are shortened back to their
junction or removed. Which branches survive depends on the parity of their width in voxels.

This implementation follows the same scheme (six directional sub-iterations; candidates are
border points that are not end points and are simple; candidates are then deleted
sequentially after re-checking) but re-checks the end-point condition, together with
simplicity, right before each deletion.

Labels of axially blurred stacks are taller than wide. Thinned at the same speed from every
side, such a label first becomes a vertical sheet, whose thinning ends on a curve set by the
bumps and end caps of the label surface. With ``elongation`` e, the -z and +z sub-iterations
run about e times per iteration, so the label is thinned as if its z coordinates were divided
by e (as if it were round). Only the order of the deletions changes: every deletion is still
simple on the original grid, so labels separated by a thin gap along z stay separate.

A point is simple (26-connectivity for the object, 6-connectivity for the background) when its
26-neighborhood contains exactly one 26-connected component of object points, and its
18-neighborhood contains exactly one 6-connected component of background points 6-adjacent to
it (topological numbers T26 = T6 = 1, Bertrand & Malandain 1994).

Known limitation (vasynth docs/logs E020): candidates of a sub-iteration are deleted one after
the other in raster order, so the result depends on the order. Where a sub-iteration leaves a
sheet one voxel thick and two or more voxels wide (a branch whose width in voxels is even),
the next sub-iteration can erode that sheet along its length up to the junction: a leaf branch
attached to a junction can be lost whole. On round vessels this happens for some diameters and
positions on the grid; on real labels mostly to short branches at the cut faces of a section.
The same erosion removes the one-voxel fins of the label surface, so Lee gives few spurs.
"""

import numpy as np
from numba import njit, prange

from pyvane.skeletonization._topology import (_ADJ6, _ADJ6_PTR, _ADJ26, _ADJ26_PTR, _IN_N18,
                                              _IS_N6, _OFFSETS, _is_endpoint, _is_simple,
                                              _neighborhood)

# 6-neighbor index for each thinning direction: -z, +z, then -y, +y, -x, +x
_Z_DIRECTIONS = np.array([4, 22], np.int64)
_XY_DIRECTIONS = np.array([10, 16, 12, 14], np.int64)


@njit(parallel=True, cache=True)
def _candidates(img, pts, direction_idx, all_true, in_n18, is_n6, p26, a26, p6, a6, offsets):
    n = pts.shape[0]
    flags = np.zeros(n, np.bool_)
    dz, dy, dx = offsets[direction_idx, 0], offsets[direction_idx, 1], offsets[direction_idx, 2]
    for t in prange(n):
        z, y, x = pts[t, 0], pts[t, 1], pts[t, 2]
        if img[z, y, x] == 0 or img[z + dz, y + dy, x + dx] != 0:
            continue
        nb = np.empty(27, np.uint8)
        _neighborhood(img, z, y, x, nb)
        if _is_endpoint(nb):
            continue
        if _is_simple(nb, all_true, in_n18, is_n6, p26, a26, p6, a6):
            flags[t] = True
    return flags


@njit(cache=True)
def _delete_sequentially(img, pts, flags, all_true, in_n18, is_n6, p26, a26, p6, a6):
    nb = np.empty(27, np.uint8)
    changed = 0
    for t in range(pts.shape[0]):
        if not flags[t]:
            continue
        z, y, x = pts[t, 0], pts[t, 1], pts[t, 2]
        _neighborhood(img, z, y, x, nb)
        if _is_endpoint(nb):
            continue
        if _is_simple(nb, all_true, in_n18, is_n6, p26, a26, p6, a6):
            img[z, y, x] = 0
            changed += 1
    return changed


def _directions(elongation: float, credit: float) -> tuple[list, float]:
    """Directions of one iteration: the (-z, +z) pair ``elongation`` times on average (the
    fraction is carried over in ``credit``), then -y, +y, -x, +x."""
    credit += elongation
    n_z = int(credit)
    return [*_Z_DIRECTIONS] * n_z + [*_XY_DIRECTIONS], credit - n_z


def skeletonize(image: np.ndarray, elongation: float = 1.0) -> np.ndarray:
    """Thins a 2D or 3D binary image to a one-voxel-wide skeleton, preserving the topology
    (26-connected object, 6-connected background) and the free ends of all branches.

    Args:
        image: Binary image (any dtype; nonzero is object).
        elongation: 3D only: how many times taller than wide the label is along z; the label
            is thinned as if its z coordinates were divided by it (see the module docstring).
            1 thins at the same speed from every side.

    Returns:
        Boolean skeleton with the same shape.
    """
    img = np.asarray(image) != 0
    is_2d = img.ndim == 2
    if is_2d:
        img = img[None]
        elongation = 1.0
    if img.ndim != 3:
        raise ValueError("image must be 2D or 3D")
    if elongation < 1:
        raise ValueError("elongation must be at least 1")
    work = np.pad(img, 1).astype(np.uint8)
    pts = np.argwhere(work).astype(np.int64)
    all_true = np.ones(27, np.bool_)
    credit = 0.0
    changed_in_iteration = True
    while changed_in_iteration:
        changed_in_iteration = False
        directions, credit = _directions(elongation, credit)
        for d in directions:
            flags = _candidates(work, pts, d, all_true, _IN_N18, _IS_N6, _ADJ26_PTR, _ADJ26,
                                _ADJ6_PTR, _ADJ6, _OFFSETS)
            changed = 0
            if flags.any():
                changed = _delete_sequentially(work, pts, flags, all_true, _IN_N18, _IS_N6,
                                               _ADJ26_PTR, _ADJ26, _ADJ6_PTR, _ADJ6)
            if changed:
                changed_in_iteration = True
                pts = pts[work[pts[:, 0], pts[:, 1], pts[:, 2]] != 0]
    out = work[1:-1, 1:-1, 1:-1].astype(bool)
    return out[0] if is_2d else out
