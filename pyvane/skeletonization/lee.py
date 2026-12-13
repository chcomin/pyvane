"""Lee's directional thinning, corrected so that it preserves the end points of the skeleton."""

import numpy as np
from numba import njit, prange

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

# 6-neighbor index for each thinning direction: -z, +z, then -y, +y, -x, +x
_Z_DIRECTIONS = np.array([4, 22], np.int64)
_XY_DIRECTIONS = np.array([10, 16, 12, 14], np.int64)


@njit(parallel=True, cache=True)
def _candidates(img, fixed, preserve_ends, pts, direction_idx, all_true, in_n18, is_n6, p26, a26,
                p6, a6, offsets):
    n = pts.shape[0]
    flags = np.zeros(n, np.bool_)
    dz, dy, dx = offsets[direction_idx, 0], offsets[direction_idx, 1], offsets[direction_idx, 2]
    for t in prange(n):
        z, y, x = pts[t, 0], pts[t, 1], pts[t, 2]
        if img[z, y, x] == 0 or img[z + dz, y + dy, x + dx] != 0 or fixed[z, y, x]:
            continue
        nb = np.empty(27, np.uint8)
        _neighborhood(img, z, y, x, nb)
        if preserve_ends and _is_endpoint(nb):
            continue
        if _is_simple(nb, all_true, in_n18, is_n6, p26, a26, p6, a6):
            flags[t] = True
    return flags


@njit(cache=True)
def _delete_sequentially(img, preserve_ends, pts, flags, all_true, in_n18, is_n6, p26, a26, p6,
                         a6):
    nb = np.empty(27, np.uint8)
    changed = 0
    for t in range(pts.shape[0]):
        if not flags[t]:
            continue
        z, y, x = pts[t, 0], pts[t, 1], pts[t, 2]
        _neighborhood(img, z, y, x, nb)
        if preserve_ends and _is_endpoint(nb):
            continue
        if _is_simple(nb, all_true, in_n18, is_n6, p26, a26, p6, a6):
            img[z, y, x] = 0
            changed += 1
    return changed


def _directions(elongation: float, credit: float) -> tuple[list, float]:
    """The directions of the sub-iterations of one iteration: the pair (-z, +z) repeated
    ``elongation`` times on average, the fractional part being carried over to the next iteration in
    ``credit``, then -y, +y, -x and +x.
    """
    credit += elongation
    n_z = int(credit)
    return [*_Z_DIRECTIONS] * n_z + [*_XY_DIRECTIONS], credit - n_z


def skeletonize(image: np.ndarray, elongation: float = 1.0, fixed: np.ndarray | None = None,
                preserve_ends: bool = True) -> np.ndarray:
    """Thins a 2D or 3D binary image to a skeleton one voxel wide, preserving its topology (a
    26-connected object and a 6-connected background) and the free ends of all its branches.

    The thinning follows the scheme of Lee, Kashyap and Chu (1994). Each iteration has six
    directional sub-iterations; in each, the candidates are the border points on that side that are
    not end points and are simple (``_topology._is_simple``), and they are then deleted one after
    the other, each after checking again that it is still simple. scikit-image's 3D ``skeletonize``
    implements the same scheme but checks the end-point condition only when the candidates are
    collected, not when they are deleted. Objects of even width therefore erode from their free ends
    there: an isolated bar 2 or 4 voxels wide disappears, and leaf branches of even width are
    shortened back to their junction or removed, so which branches survive depends on the parity of
    their width. This implementation checks the end-point condition again, together with simplicity,
    right before each deletion.

    The labels of stacks blurred along z are taller than wide. Thinned at the same speed from every
    side, such a label first becomes a vertical sheet, whose thinning ends on a curve set by the
    bumps and end caps of the label's surface. With ``elongation`` e, the sub-iterations along -z
    and +z run about e times per iteration, so the label is thinned as if its z coordinates were
    divided by e, that is, as if it were round. Only the order of the deletions changes: every
    deletion is still simple on the original grid, so labels separated by a thin gap along z stay
    separate.

    A known limitation remains (vasynth log E020): the candidates of a sub-iteration are deleted in
    raster order, so the result depends on that order. Where a sub-iteration leaves a sheet one
    voxel thick and two or more voxels wide, as for a branch whose width is even, the next
    sub-iteration can erode that sheet along its length up to the junction, and a leaf branch can be
    lost whole. On round vessels this happens for some diameters and positions on the grid; on real
    labels mostly to short branches at the cut faces of a section. The same erosion removes the
    one-voxel fins of the label's surface, which is why this method gives few spurs.

    Two options serve the thinning of a label again after its graph was refined
    (``pyvane.pipeline.extract_rethinned``, after Drees et al. 2021): ``fixed`` voxels are never
    deleted, and with ``preserve_ends`` off a voxel with a single neighbor may be deleted like any
    other simple voxel. With both, the free ends of the skeleton shrink back until they reach a
    fixed voxel or a junction, so only the branches that end at a fixed voxel, and the loops,
    remain.

    Args:
        image: The binary image, of any dtype; nonzero values belong to the object.
        elongation: Only for 3D images: how many times taller than wide the label is along z. The
            label is thinned as if its z coordinates were divided by this factor; 1 thins at the
            same speed from every side.
        fixed: Optional boolean image of the shape of ``image``: voxels that are never deleted.
            Fixed voxels outside the object are ignored.
        preserve_ends: Whether end points (voxels with a single neighbor) are kept.

    Returns:
        The boolean skeleton, with the shape of ``image``.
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
    if fixed is None:
        fixed_work = np.zeros(work.shape, np.uint8)
    else:
        fixed = np.asarray(fixed, bool)
        if fixed.shape != np.asarray(image).shape:
            raise ValueError("fixed must have the shape of image")
        fixed_work = np.pad(fixed[None] if is_2d else fixed, 1).astype(np.uint8)
    pts = np.argwhere(work).astype(np.int64)
    all_true = np.ones(27, np.bool_)
    credit = 0.0
    changed_in_iteration = True
    while changed_in_iteration:
        changed_in_iteration = False
        directions, credit = _directions(elongation, credit)
        for d in directions:
            flags = _candidates(work, fixed_work, preserve_ends, pts, d, all_true, _IN_N18, _IS_N6,
                                _ADJ26_PTR, _ADJ26, _ADJ6_PTR, _ADJ6, _OFFSETS)
            changed = 0
            if flags.any():
                changed = _delete_sequentially(work, preserve_ends, pts, flags, all_true, _IN_N18,
                                               _IS_N6, _ADJ26_PTR, _ADJ26, _ADJ6_PTR, _ADJ6)
            if changed:
                changed_in_iteration = True
                pts = pts[work[pts[:, 0], pts[:, 1], pts[:, 2]] != 0]
    out = work[1:-1, 1:-1, 1:-1].astype(bool)
    return out[0] if is_2d else out
