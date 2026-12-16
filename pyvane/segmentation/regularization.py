"""Label regularization: small changes to a 2D binary label that leave its vessels where they
are but remove the voxel-scale irregularities that would otherwise change the topology of its
skeleton.

A label made by a threshold has a ragged outline. Thinning turns the raggedness into short
spurs, and where two vessels run side by side and barely touch, into ladders: a row of small
holes separated by thin rungs, which thins into many short edges and junctions. The same vessel
segmented again with slightly different voxels gets a different skeleton graph. Label
regularization makes the label stable in that sense, in four steps:

1. Ladder cuts. A thin hole is a region of background (connected through the sides of voxels)
   enclosed by the label and at most two voxels wide: no voxel of it is farther than one voxel
   from the label. Where two different thin holes touch only at a corner (the two ends of one
   diagonal of a 2x2 block, whose other diagonal is label), the label voxel of the other diagonal
   nearer the background is cut, that is, set to background, so the two holes become one slit.
   The same is done where a hole joined this way touches other background only at a corner, so
   that a ladder opens at its end instead of keeping a last rung. A ladder (its holes and the
   voxels cut next to them, connected through sides and corners) whose cuts would split a piece
   of the label into two is left uncut, and the median of the next step may fill its holes as it
   fills any small hole.
2. One median. Each voxel becomes the majority of the 3x3 block around it. The cut voxels and the
   holes of the cut ladders stay background, so the median cannot close a ladder again.
3. Cluster guard. A cluster is a group of voxels the median changed, connected through sides and
   corners, both voxels it added and voxels it removed. Each cluster is judged alone, applied to
   the label of step 1, by four tests, each a length measured along paths inside the label (steps
   of 1 to a side neighbor and sqrt 2 to a corner neighbor). The cluster's border is the label
   voxels it leaves unchanged that touch it.

   - shortcut: the largest decrease of the inside distance between two border voxels; infinite
     where the cluster joins two separate pieces. A large shortcut merges two vessels.
   - detour: the largest increase of that distance; infinite where it separates them. A large
     detour breaks a vessel.
   - depth: the largest inside distance from a removed voxel to the nearest label voxel that
     stays, or, for a piece the cluster deletes whole, the length of the piece. A large depth
     deletes a branch.
   - hole length: the length (the largest inside distance through it) of a hole the cluster
     closes or opens. Moving both sides of a thin crack onto its middle closes the crack without
     changing the distances between border voxels, which only this test sees.

   The limit of every test is the local vessel width: twice the largest distance to the
   background over the cluster, in the label before or after the cluster, whichever is larger.
   For a fill, the width after is that of the region the fill creates, which for two vessels
   merged side by side is about their summed width, so the limit is capped at ``CEILING_WIDTHS``
   times the mean vessel width of the label (``mean_width``). A cluster any of whose four lengths
   exceeds the limit is reverted to the label of step 1. A cluster that would create a piece made
   only of added voxels and touching the side of the image is reverted too: at the image side
   the median treats the image as mirrored, and can add a voxel there that touches no label.
4. Diagonal fill. A one-voxel hole (a background voxel whose four side neighbors are label) with
   background at one of its corners is filled: it is a notch pinched off at a corner, not a hole
   of the vessel. Its four side neighbors are connected through each other's corners, so filling
   it joins nothing. One-voxel holes with no background around them are kept: they are real
   holes of the vessel network shrunk to a voxel.

Label voxels are connected through sides and corners and background voxels through sides only,
the pair of connectivities Lee's thinning keeps the topology of. Lengths are in voxels, which
needs square voxels (``pyvane.volume.require_cubic_voxels``).

Only 2D labels are regularized for now. The definitions carry over to 3D (26-connected label,
6-connected background, a 3x3x3 median), but in 3D a background region enclosed by the label is
a cavity, not a loop of the vessels: the loops of a 3D label are tunnels, whose background is open
to the outside. The steps that work through enclosed background (the ladder cuts, the hole length
and the one-voxel holes) would see cavities only, and a 3D ladder is a row of tunnels. Detecting
tunnels is the open question for 3D.
"""

from __future__ import annotations

import heapq

import numpy as np
from numba import njit
from scipy import ndimage as ndi

from pyvane.volume import Volume, as_volume, require_cubic_voxels

__all__ = ["CEILING_WIDTHS", "mean_width", "regularize_label"]

# The cluster guard's limit is at most this many mean vessel widths of the label
CEILING_WIDTHS = 2.0

# Inside distances are sums of 1 and sqrt 2, so a length can equal the limit exactly and still come
# out a rounding error above it; a length exceeds the limit when it is larger by more than this
TIE = 1e-6

SIDES_AND_CORNERS = np.ones((3, 3), bool)


def regularize_label(label: Volume | np.ndarray, spacing=None) -> Volume:
    """The label after label regularization: ladder cuts, one median, the cluster guard and the
    diagonal fill (see the module's description).

    Besides the label's own metadata, ``metadata["regularization"]`` records what changed: the
    voxels cut in ladders, the clusters of change of the median, the clusters reverted by the
    guard (and among them those that would create a piece at the image side), the one-voxel holes
    filled, and the voxels added and removed in all.

    Args:
        label: A 2D binary label with square voxels, given as a Volume or as an array with
            ``spacing``.
        spacing: The voxel size, for an array.
    """
    label = as_volume(label, spacing)
    if label.ndim != 2:
        raise NotImplementedError("label regularization is defined for 2D labels only; in 3D, "
                                  "the loops of a label (tunnels) are not yet detected")
    require_cubic_voxels(label.spacing)
    original = np.asarray(label.data, bool)

    cut, ladder_holes = ladder_cuts(original)
    opened = original & ~cut
    smoothed = ndi.median_filter(opened.astype(np.uint8), size=3).astype(bool)
    smoothed[cut | ladder_holes] = False
    guarded, record = guard_clusters(opened, smoothed)
    regularized = fill_diagonal_holes(guarded)

    record = {"cut_voxels": int(cut.sum()), **record,
              "filled_diagonal_holes": int((regularized & ~guarded).sum()),
              "added_voxels": int((regularized & ~original).sum()),
              "removed_voxels": int((original & ~regularized).sum())}
    return Volume(regularized, label.spacing, {**label.metadata, "regularization": record})


def mean_width(label: np.ndarray) -> float:
    """The mean vessel width of a 2D label, in voxels: its area over the length of its skeleton.

    The skeleton is Lee's thinning of the label. Its length counts a step of 1 between skeleton
    voxels that share a side, and a step of sqrt 2 between voxels that share only a corner,
    unless two side steps through a third skeleton voxel already join them. For a strip of
    uniform width, this is the strip's width. A label without a skeleton has an infinite width.
    """
    from pyvane.skeletonization.methods import skeletonize_lee
    skeleton = skeletonize_lee(np.asarray(label, bool)).astype(bool)
    side_steps = (skeleton[:, 1:] & skeleton[:, :-1]).sum() + (skeleton[1:] & skeleton[:-1]).sum()
    corner_steps = (skeleton[1:, 1:] & skeleton[:-1, :-1] & ~skeleton[1:, :-1] & ~skeleton[:-1, 1:]).sum() + \
                   (skeleton[1:, :-1] & skeleton[:-1, 1:] & ~skeleton[1:, 1:] & ~skeleton[:-1, :-1]).sum()
    length = side_steps + np.sqrt(2) * corner_steps
    return float(np.sum(label) / length) if length > 0 else np.inf




# ----- step 1: ladder cuts ------------------------------------------------------------------------

# The two diagonals of a 2x2 block, as offsets from its top-left voxel: the two ends of one
# diagonal, then the two voxels of the other
DIAGONALS = (((0, 0), (1, 1), (0, 1), (1, 0)), ((0, 1), (1, 0), (0, 0), (1, 1)))


def thin_holes(label: np.ndarray) -> np.ndarray:
    """The thin holes of a 2D label, numbered, and 0 elsewhere.

    A thin hole is a region of background, connected through the sides of voxels, that does not
    reach the side of the image and is at most two voxels wide: none of its voxels is farther than
    one voxel from the label.
    """
    background, count = ndi.label(~label)
    on_image_side = np.unique(np.concatenate([background[0], background[-1], background[:, 0],
                                              background[:, -1]]))
    keep = np.zeros(count + 1, bool)
    if count:
        farthest = ndi.maximum(ndi.distance_transform_edt(~label), background, range(1, count + 1))
        keep[1:] = np.asarray(farthest) <= 1
    keep[on_image_side] = False
    keep[0] = False
    return np.where(keep[background], background, 0)


def ladder_cuts(label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The label voxels cut in ladders, and the thin holes the cuts join (the ladder holes).

    Where two different thin holes (``thin_holes``) hold the two ends of one diagonal of a 2x2
    block whose other diagonal is label, the voxel of the other diagonal nearer the background is
    cut. Then the same is done where a ladder hole and any other background hold the two ends of
    a diagonal, so a ladder has no last rung. Ladders whose cuts would split a piece of the label
    are left uncut (``_keep_pieces``).
    """
    holes = thin_holes(label)
    distance = ndi.distance_transform_edt(label)
    cut = np.zeros(label.shape, bool)
    in_ladder = np.zeros(holes.max() + 1, bool)
    for end_a, end_b, middle_a, middle_b in DIAGONALS:
        hole_a, hole_b = _block_view(holes, end_a), _block_view(holes, end_b)
        contact = (hole_a > 0) & (hole_b > 0) & (hole_a != hole_b)
        contact &= _block_view(label, middle_a) & _block_view(label, middle_b)
        in_ladder[hole_a[contact]] = True
        in_ladder[hole_b[contact]] = True
        _cut_nearer(cut, contact, distance, middle_a, middle_b)
    in_ladder[0] = False
    ladder_holes = in_ladder[holes]

    other_background = ~label & (holes == 0)
    remaining = label & ~cut
    for end_a, end_b, middle_a, middle_b in DIAGONALS:
        contact = (_block_view(ladder_holes, end_a) & _block_view(other_background, end_b)) | \
                  (_block_view(other_background, end_a) & _block_view(ladder_holes, end_b))
        contact &= _block_view(remaining, middle_a) & _block_view(remaining, middle_b)
        _cut_nearer(cut, contact, distance, middle_a, middle_b)
    return _keep_pieces(label, cut, ladder_holes)


def _block_view(array: np.ndarray, offset: tuple[int, int]) -> np.ndarray:
    """A view of ``array`` whose element [y, x] is the voxel at ``offset`` in the 2x2 block whose
    top-left voxel is [y, x]."""
    rows, columns = array.shape[0] - 1, array.shape[1] - 1
    return array[offset[0]:offset[0] + rows, offset[1]:offset[1] + columns]


def _cut_nearer(cut: np.ndarray, contact: np.ndarray, distance: np.ndarray, middle_a, middle_b) -> None:
    """Marks in ``cut``, in each 2x2 block where ``contact`` holds, the voxel of the diagonal
    ``middle_a``-``middle_b`` nearer the background (``middle_a`` when the two are as near)."""
    pick_a = _block_view(distance, middle_a) <= _block_view(distance, middle_b)
    _block_view(cut, middle_a)[...] |= contact & pick_a
    _block_view(cut, middle_b)[...] |= contact & ~pick_a


def _keep_pieces(label: np.ndarray, cut: np.ndarray, ladder_holes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``cut`` and ``ladder_holes`` without the ladders whose cuts split a piece of ``label``.

    A ladder is a group of ladder holes and cut voxels, connected through sides and corners. It
    splits a piece when the piece falls apart after the cuts and the ladder touches two of the
    parts. Undoing those ladders can leave the piece split by the cuts of other ladders, so this
    repeats until no piece is split.
    """
    pieces, _ = ndi.label(label, SIDES_AND_CORNERS)
    ladders, ladder_count = ndi.label(cut | ladder_holes, SIDES_AND_CORNERS)
    while ladder_count:
        parts, part_count = ndi.label(label & ~cut, SIDES_AND_CORNERS)
        # a piece is split when its voxels left after the cuts belong to more than one part
        part_piece = np.zeros(part_count + 1, int)
        part_piece[parts[parts > 0]] = pieces[parts > 0]
        split = np.bincount(part_piece[1:], minlength=pieces.max() + 1) > 1
        if not split.any():
            break
        # the parts each ladder touches: the highest and lowest part number next to it
        no_part = part_count + 1
        highest = ndi.maximum_filter(parts, size=3)
        lowest = ndi.minimum_filter(np.where(parts > 0, parts, no_part), size=3)
        index = range(1, ladder_count + 1)
        ladder_highest = np.asarray(ndi.maximum(highest, ladders, index))
        ladder_lowest = np.asarray(ndi.minimum(lowest, ladders, index))
        touches_two = (ladder_lowest < no_part) & (ladder_lowest != ladder_highest)
        in_split_piece = split[part_piece[np.where(touches_two, ladder_highest, 0)]]
        undo = np.flatnonzero(touches_two & in_split_piece) + 1
        if len(undo) == 0:
            break
        undone = np.isin(ladders, undo)
        cut = cut & ~undone
        ladder_holes = ladder_holes & ~undone
    return cut, ladder_holes


# ----- step 3: cluster guard ----------------------------------------------------------------------

def guard_clusters(label: np.ndarray, smoothed: np.ndarray) -> tuple[np.ndarray, dict]:
    """``smoothed`` with the clusters of change that fail the guard returned to ``label``, and a
    record of the counts: the clusters, the clusters reverted, and among them those that would
    create a piece at the image side (``new_side_pieces``).

    A cluster fails when its shortcut, detour, depth or hole length exceeds its limit
    (``cluster_limits``), or when it would create a piece made only of added voxels that touches
    the side of the image.
    """
    clusters, count = ndi.label(label != smoothed, SIDES_AND_CORNERS)
    if count == 0:
        return smoothed.copy(), {"clusters": 0, "reverted_clusters": 0, "new_side_pieces": 0}
    limits = cluster_limits(label, smoothed, clusters, count)
    reverted = np.flatnonzero(_cluster_rejects(label, smoothed, clusters, count, limits)) + 1
    guarded = _revert(label, smoothed, clusters, reverted)
    side_clusters = _new_side_piece_clusters(label, guarded, clusters)
    guarded = _revert(label, guarded, clusters, side_clusters)
    return guarded, {"clusters": int(count), "reverted_clusters": int(len(reverted) + len(side_clusters)),
                     "new_side_pieces": int(len(side_clusters))}


def cluster_limits(label: np.ndarray, smoothed: np.ndarray, clusters: np.ndarray, count: int) -> np.ndarray:
    """The limit of each cluster numbered 1 to ``count``: the local vessel width, at most
    ``CEILING_WIDTHS`` mean widths of ``label`` (``mean_width``).

    The local width is twice the largest distance to the background over the cluster, in
    ``label`` or in ``smoothed``, whichever is larger. For a fill, the width in ``smoothed`` is
    that of the region the fill creates, which for two vessels merged side by side is about their
    summed width; the ceiling keeps such fills to the scale of two typical vessels.
    """
    radius = np.maximum(ndi.distance_transform_edt(label), ndi.distance_transform_edt(smoothed))
    width = 2 * np.asarray(ndi.maximum(radius, clusters, range(1, count + 1)), float)
    return np.minimum(width, CEILING_WIDTHS * mean_width(label))


def _revert(label: np.ndarray, changed: np.ndarray, clusters: np.ndarray, reverted: np.ndarray) -> np.ndarray:
    """``changed`` with the clusters numbered in ``reverted`` set back to ``label``."""
    out = changed.copy()
    back = np.isin(clusters, reverted)
    out[back] = label[back]
    return out


def _new_side_piece_clusters(label: np.ndarray, guarded: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """The clusters that create a piece of ``guarded`` made only of voxels added to ``label``
    and touching the side of the image. Such a piece is connected through sides and corners, so
    all its voxels lie in one cluster."""
    pieces, count = ndi.label(guarded, SIDES_AND_CORNERS)
    has_label = np.zeros(count + 1, bool)
    has_label[pieces[label & guarded]] = True
    on_image_side = np.zeros(count + 1, bool)
    on_image_side[np.concatenate([pieces[0], pieces[-1], pieces[:, 0], pieces[:, -1]])] = True
    new = on_image_side & ~has_label
    new[0] = False
    return np.unique(clusters[new[pieces]])


@njit(cache=True)
def _inside_distances(inside, sources, cutoff, distance):
    """Fills ``distance`` with the inside distances from the ``sources`` voxels through the
    ``inside`` voxels (steps of 1 to a side neighbor and sqrt 2 to a corner neighbor), up to
    ``cutoff``; voxels farther away, or not reached, are infinite."""
    distance[:] = np.inf
    heap = [(0.0, 0, 0)]
    heap.pop()
    for y in range(inside.shape[0]):
        for x in range(inside.shape[1]):
            if sources[y, x]:
                distance[y, x] = 0.0
                heap.append((0.0, y, x))
    heapq.heapify(heap)
    while heap:
        current, y, x = heapq.heappop(heap)
        if current > distance[y, x]:
            continue
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if ny < 0 or nx < 0 or ny >= inside.shape[0] or nx >= inside.shape[1] or not inside[ny, nx]:
                    continue
                step = current + (1.0 if dy == 0 or dx == 0 else 1.4142135623730951)
                if step < distance[ny, nx] and step <= cutoff:
                    distance[ny, nx] = step
                    heapq.heappush(heap, (step, ny, nx))


@njit(cache=True)
def _cluster_rejects(label, smoothed, clusters, count, limits):
    """Whether each cluster numbered 1 to ``count`` fails one of the four tests: its shortcut,
    detour, depth or hole length exceeds its limit (by more than ``TIE``).

    Each cluster is applied alone to ``label`` in a window around it large enough for every path
    whose length could change by more than the limit.
    """
    height, width = label.shape
    low_y = np.full(count + 1, height, np.int64)
    low_x = np.full(count + 1, width, np.int64)
    high_y = np.full(count + 1, -1, np.int64)
    high_x = np.full(count + 1, -1, np.int64)
    for y in range(height):
        for x in range(width):
            cluster = clusters[y, x]
            if cluster > 0:
                low_y[cluster] = min(low_y[cluster], y)
                low_x[cluster] = min(low_x[cluster], x)
                high_y[cluster] = max(high_y[cluster], y)
                high_x[cluster] = max(high_x[cluster], x)
    rejected = np.zeros(count, np.bool_)
    for cluster in range(1, count + 1):
        limit = limits[cluster - 1]
        extent = (high_y[cluster] - low_y[cluster]) + (high_x[cluster] - low_x[cluster]) + 2
        # paths between border voxels around the cluster are about 2 * extent long; only a change
        # larger than the limit beyond that matters
        cutoff = 2.0 * extent + limit + 4.0
        reach = int(cutoff) + 2
        y0 = max(low_y[cluster] - reach, 0)
        x0 = max(low_x[cluster] - reach, 0)
        y1 = min(high_y[cluster] + reach + 1, height)
        x1 = min(high_x[cluster] + reach + 1, width)
        rows, columns = y1 - y0, x1 - x0
        before = label[y0:y1, x0:x1].copy()
        after = before.copy()
        in_cluster = np.zeros((rows, columns), np.bool_)
        for a in range(rows):
            for b in range(columns):
                if clusters[y0 + a, x0 + b] == cluster:
                    in_cluster[a, b] = True
                    after[a, b] = smoothed[y0 + a, x0 + b]
        # shortcut and detour: inside distances between the border voxels, the label voxels left
        # unchanged that touch the cluster
        border = []
        for a in range(rows):
            for b in range(columns):
                if not (before[a, b] and after[a, b]) or in_cluster[a, b]:
                    continue
                touches = False
                for da in range(-1, 2):
                    for db in range(-1, 2):
                        na, nb = a + da, b + db
                        if 0 <= na < rows and 0 <= nb < columns and in_cluster[na, nb]:
                            touches = True
                if touches:
                    border.append((a, b))
        source = np.zeros((rows, columns), np.bool_)
        distance_before = np.empty((rows, columns))
        distance_after = np.empty((rows, columns))
        for i in range(len(border)):
            if rejected[cluster - 1]:
                break
            py, px = border[i]
            source[py, px] = True
            _inside_distances(before, source, cutoff, distance_before)
            _inside_distances(after, source, cutoff, distance_after)
            source[py, px] = False
            for j in range(i + 1, len(border)):
                qy, qx = border[j]
                old = distance_before[qy, qx]
                new = distance_after[qy, qx]
                if new < np.inf and old - new > limit + TIE:
                    rejected[cluster - 1] = True
                if old < np.inf and new - old > limit + TIE:
                    rejected[cluster - 1] = True
        if rejected[cluster - 1]:
            continue
        # depth: inside distance of the removed voxels, through removed voxels, from the label
        # that stays
        removed = np.zeros((rows, columns), np.bool_)
        stays = np.zeros((rows, columns), np.bool_)
        any_removed = False
        for a in range(rows):
            for b in range(columns):
                if in_cluster[a, b] and before[a, b] and not after[a, b]:
                    removed[a, b] = True
                    any_removed = True
                if before[a, b] and after[a, b]:
                    stays[a, b] = True
        if not any_removed:
            continue
        _inside_distances(removed | stays, stays, cutoff, distance_before)
        deepest = 0.0
        orphan_y, orphan_x = -1, -1
        for a in range(rows):
            for b in range(columns):
                if removed[a, b]:
                    if distance_before[a, b] == np.inf:
                        orphan_y, orphan_x = a, b
                    elif distance_before[a, b] > deepest:
                        deepest = distance_before[a, b]
        if orphan_y >= 0:
            # a piece deleted whole: its length, by two sweeps of farthest voxels
            source[orphan_y, orphan_x] = True
            _inside_distances(removed, source, cutoff, distance_before)
            source[orphan_y, orphan_x] = False
            far_y, far_x, far = orphan_y, orphan_x, 0.0
            for a in range(rows):
                for b in range(columns):
                    if removed[a, b] and distance_before[a, b] < np.inf and distance_before[a, b] > far:
                        far, far_y, far_x = distance_before[a, b], a, b
            source[far_y, far_x] = True
            _inside_distances(removed, source, cutoff, distance_before)
            source[far_y, far_x] = False
            for a in range(rows):
                for b in range(columns):
                    if removed[a, b] and distance_before[a, b] < np.inf:
                        deepest = max(deepest, distance_before[a, b] + 1.0)
        if deepest > limit + TIE:
            rejected[cluster - 1] = True
    for cluster in range(1, count + 1):
        if rejected[cluster - 1] or high_y[cluster] < 0:
            continue
        if _hole_length(label, smoothed, clusters, cluster, low_y[cluster], low_x[cluster],
                        high_y[cluster], high_x[cluster], limits[cluster - 1]) > limits[cluster - 1] + TIE:
            rejected[cluster - 1] = True
    return rejected


@njit(cache=True)
def _background_components(foreground, out):
    """Numbers in ``out`` the regions of background (voxels not in ``foreground``) connected
    through sides, from 1, and returns their count."""
    rows, columns = foreground.shape
    out[:] = 0
    stack = np.empty((rows * columns, 2), np.int64)
    count = 0
    for a in range(rows):
        for b in range(columns):
            if foreground[a, b] or out[a, b]:
                continue
            count += 1
            out[a, b] = count
            stack[0, 0] = a
            stack[0, 1] = b
            top = 1
            while top > 0:
                top -= 1
                ca, cb = stack[top, 0], stack[top, 1]
                for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    na, nb = ca + da, cb + db
                    if 0 <= na < rows and 0 <= nb < columns and not foreground[na, nb] and out[na, nb] == 0:
                        out[na, nb] = count
                        stack[top, 0] = na
                        stack[top, 1] = nb
                        top += 1
    return count


@njit(cache=True)
def _region_length(mask):
    """The length of a region: the largest inside distance through ``mask``, found by two sweeps
    of farthest voxels, plus 1 for the voxels at its two ends."""
    rows, columns = mask.shape
    distance = np.empty((rows, columns))
    source = np.zeros((rows, columns), np.bool_)
    start_y, start_x = -1, -1
    for a in range(rows):
        for b in range(columns):
            if mask[a, b] and start_y < 0:
                start_y, start_x = a, b
    if start_y < 0:
        return 0.0
    far = 0.0
    for sweep in range(2):
        source[start_y, start_x] = True
        _inside_distances(mask, source, np.inf, distance)
        source[start_y, start_x] = False
        far = 0.0
        for a in range(rows):
            for b in range(columns):
                if mask[a, b] and distance[a, b] < np.inf and distance[a, b] >= far:
                    far, start_y, start_x = distance[a, b], a, b
    return far + 1.0


@njit(cache=True)
def _hole_length(label, smoothed, clusters, cluster, low_y, low_x, high_y, high_x, limit):
    """The length of the longest hole that ``cluster`` closes or opens, or 0.

    The holes are looked for in a window of ``limit`` plus a margin around the cluster; a hole
    reaching the window's side is longer than the limit anyway and counts as background, not as
    a hole. A hole closed is a hole before the cluster that touches it and none of whose voxels
    stay background. A hole opened is a hole after the cluster that touches it and that was not
    part of a single hole before.
    """
    height, width = label.shape
    reach = int(limit) + 4
    y0 = max(low_y - reach, 0)
    x0 = max(low_x - reach, 0)
    y1 = min(high_y + reach + 1, height)
    x1 = min(high_x + reach + 1, width)
    rows, columns = y1 - y0, x1 - x0
    before = label[y0:y1, x0:x1].copy()
    after = before.copy()
    in_cluster = np.zeros((rows, columns), np.bool_)
    for a in range(rows):
        for b in range(columns):
            if clusters[y0 + a, x0 + b] == cluster:
                in_cluster[a, b] = True
                after[a, b] = smoothed[y0 + a, x0 + b]
    regions_before = np.zeros((rows, columns), np.int64)
    regions_after = np.zeros((rows, columns), np.int64)
    count_before = _background_components(before, regions_before)
    count_after = _background_components(after, regions_after)
    at_side_before = np.zeros(count_before + 1, np.bool_)
    at_side_after = np.zeros(count_after + 1, np.bool_)
    for a in range(rows):
        for b in (0, columns - 1):
            at_side_before[regions_before[a, b]] = True
            at_side_after[regions_after[a, b]] = True
    for b in range(columns):
        for a in (0, rows - 1):
            at_side_before[regions_before[a, b]] = True
            at_side_after[regions_after[a, b]] = True
    longest = 0.0
    # holes closed
    touched = np.zeros(count_before + 1, np.bool_)
    survives = np.zeros(count_before + 1, np.bool_)
    for a in range(rows):
        for b in range(columns):
            region = regions_before[a, b]
            if region == 0:
                continue
            if in_cluster[a, b]:
                touched[region] = True
            if not after[a, b]:
                survives[region] = True
    for region in range(1, count_before + 1):
        if touched[region] and not survives[region] and not at_side_before[region]:
            longest = max(longest, _region_length(regions_before == region))
    # holes opened
    touched_after = np.zeros(count_after + 1, np.bool_)
    origin = np.full(count_after + 1, -1, np.int64)
    new = np.zeros(count_after + 1, np.bool_)
    for a in range(rows):
        for b in range(columns):
            region = regions_after[a, b]
            if region == 0:
                continue
            if in_cluster[a, b]:
                touched_after[region] = True
            old = regions_before[a, b]
            if old == 0 or at_side_before[old]:
                new[region] = True
            elif origin[region] < 0:
                origin[region] = old
            elif origin[region] != old:
                new[region] = True
    for region in range(1, count_after + 1):
        if touched_after[region] and new[region] and not at_side_after[region]:
            longest = max(longest, _region_length(regions_after == region))
    return longest


# ----- step 4: diagonal fill ----------------------------------------------------------------------

def fill_diagonal_holes(label: np.ndarray) -> np.ndarray:
    """``label`` with its one-voxel holes filled where a corner neighbor is background.

    A one-voxel hole is a background voxel whose four side neighbors are label. With background at
    one of its corners, it is a notch pinched off at a corner rather than a hole of the vessel.
    Voxels on the side of the image are left alone.
    """
    background = ~label
    padded = np.pad(background, 1)
    rows, columns = label.shape
    side_background = np.zeros(label.shape, int)
    corner_background = np.zeros(label.shape, int)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        side_background += padded[1 + dy:1 + dy + rows, 1 + dx:1 + dx + columns]
    for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        corner_background += padded[1 + dy:1 + dy + rows, 1 + dx:1 + dx + columns]
    inner = np.zeros(label.shape, bool)
    inner[1:-1, 1:-1] = True
    return label | (background & (side_background == 0) & (corner_background > 0) & inner)
