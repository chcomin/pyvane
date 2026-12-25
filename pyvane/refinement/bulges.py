"""The refinement step ``PruneBulges``, which removes the leaf branches that bulge only a little
out of the label where they meet the other branches, and records the bulges as spurious label
voxels (2D only).

The idea, judging a leaf by the shape of its part of the label rather than by its length, is that
of Drees et al. (2021) and Voreen; the way the leaf is cut from its junction, measured and compared
with the vessels of the image is pyvane's (``cut_bulge``). Every definition, the reasons for the
choices and the corner cases are in ``docs/prune_bulges.md``."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.graph.label_map import centerline_map_to_edges, map_label_to_centerline
from pyvane.metrics.edges import smooth_path
from pyvane.refinement.base import _pair, _run_and_record

# Added to a distance between voxel centers that ends at a surface voxel, since the label's surface
# lies between that voxel and the background
HALF_VOXEL = 0.5


def _surface_voxels(label: np.ndarray) -> np.ndarray:
    """The label voxels with a background face neighbor; outside the image counts as label."""
    cross = ndi.generate_binary_structure(label.ndim, 1)
    return label & ~ndi.binary_erosion(label, cross, border_value=1)


class LeafMaps:
    """The images ``cut_bulge`` needs, made once per refinement call: the label, its surface
    voxels, the image of edge ids of the label map (``pyvane.graph.label_map``), the id of each
    edge (u, v, key) with u < v, and the bounding box of each id."""

    def __init__(self, graph: nx.MultiGraph, label: np.ndarray):
        self.label = np.asarray(label, bool)
        labeled, centerline_of_id, _ = map_label_to_centerline(graph, self.label)
        self.edge_image, edge_of_id = centerline_map_to_edges(labeled, centerline_of_id)
        self.id_of_edge = {edge: edge_id for edge_id, edge in edge_of_id.items()}
        self.surface = _surface_voxels(self.label)
        self.boxes = ndi.find_objects(self.edge_image)


def typical_radius(label: np.ndarray) -> float:
    """The typical vessel radius of a 2D label, in voxels: twice the mean, over the label's voxels,
    of their distance to the label's surface (the distance to the nearest background voxel minus
    half a voxel). For a strip of half-width r the distances spread evenly from 0 to r, so this is
    r; for a network it is an area-weighted radius. It depends on the label only, so it scales
    with the voxel size."""
    label = np.asarray(label, bool)
    if not label.any():
        return 0.0
    distance = ndi.distance_transform_edt(label)
    return 2 * float(np.mean(distance[label] - HALF_VOXEL))


def _distance_to_segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    direction = end - start
    fraction = np.clip(((points - start) @ direction) / max(direction @ direction, 1e-12), 0, 1)
    return np.linalg.norm(points - (start + fraction[:, None] * direction), axis=1)


# The smoothing of the leaf's centerline, in points (as ``measure_edges`` in 2D), for its direction at
# a single corner
LENGTH_SIGMA = 1.0


def _nearest_inside(region: np.ndarray, sources: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every voxel of ``region`` (2D), the distance to the nearest of the ``sources`` voxels
    along paths inside the region (steps of 1 and sqrt(2) between full neighbors), and the index of
    that source. Voxels the sources cannot reach get an infinite distance and index -1."""
    index = -np.ones(region.shape, np.int64)
    voxels = np.argwhere(region)
    index[tuple(voxels.T)] = np.arange(len(voxels))
    rows, cols, weights = [], [], []
    for step in ((0, 1), (1, 0), (1, 1), (1, -1)):
        start = voxels
        end = voxels + step
        inside = np.all((end >= 0) & (end < region.shape), axis=1)
        start, end = start[inside], end[inside]
        linked = region[tuple(end.T)]
        rows.append(index[tuple(start[linked].T)])
        cols.append(index[tuple(end[linked].T)])
        weights.append(np.full(linked.sum(), np.hypot(*step)))
    rows, cols, weights = np.concatenate(rows), np.concatenate(cols), np.concatenate(weights)
    adjacency = coo_matrix((weights, (rows, cols)), shape=(len(voxels), len(voxels))).tocsr()
    in_image = np.all((sources >= 0) & (sources < np.array(region.shape)), axis=1)
    source_ids = -np.ones(len(sources), np.int64)
    source_ids[in_image] = index[tuple(sources[in_image].T)]
    distance_image = np.full(region.shape, np.inf)
    source_image = -np.ones(region.shape, np.int64)
    known = source_ids >= 0
    if not known.any():
        return distance_image, source_image
    distance, _, nearest = dijkstra(adjacency, directed=False, indices=source_ids[known],
                                    min_only=True, return_predecessors=True)
    # dijkstra names the nearest source by its node; turn that into the source's position in
    # ``sources``
    position_of_node = {node: position for position, node in zip(np.flatnonzero(known), source_ids[known])}
    distance_image[tuple(voxels.T)] = distance
    source_image[tuple(voxels.T)] = [position_of_node.get(node, -1) for node in nearest]
    return distance_image, source_image


FULL_NEIGHBORHOOD = np.ones((3, 3), bool)

# How far from a wall's line or segment a voxel's center may lie to be part of the wall: half a
# diagonal, so that no path through full neighbors crosses the wall. A voxel exactly half a
# diagonal away is part of it; the small excess keeps float rounding, which depends on where the
# coordinates start, from deciding those ties.
WALL_HALF_WIDTH = np.sqrt(2) / 2 + 1e-9


def leaf_outline(leaf: np.ndarray, other: np.ndarray, at_surface: np.ndarray,
                 tip_center: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    """The structure of a leaf's outline, its corners and its main run (2D).

    The leaf's surface voxels (``at_surface``, the label's surface and the image's sides) that touch
    a voxel of another edge's region (``other``, full neighborhood) are the candidate corner
    voxels; they form corner groups by full connectivity. The other surface voxels are the leaf's
    free surface, the part of its outline that faces the background, split into runs by full
    connectivity. The main run is the largest run; of runs of the same size, the one with a voxel
    nearest the tip's center. The corner groups that the main run touches (full neighborhood) are
    the ends of the leaf's outline, and in each of them the corner is the voxel nearest the main
    run, where the outline leaves the other regions; the group's other voxels can run far along
    the label's surface between the leaf and another region. Groups the main run does not touch,
    and the other runs, belong to nothing that sticks out of the label.

    The structure is "two corners", "one corner" (the two ends of the outline meet in one group, at
    a mouth too narrow to measure), "no corner" (the main run touches no group) or "no free
    surface" (the leaf's region lies inside the label). A main run that touches three groups or
    more has not been seen on real labels and raises an error.

    Args:
        leaf: The mask of the leaf's region in the label map.
        other: The mask of the other edges' regions.
        at_surface: The mask of the label's surface voxels and the voxels on the image's sides.
        tip_center: The tip's center, in the coordinates of the masks.

    Returns:
        The structure, the corners (an (n, 2) array of voxel coordinates, n = 2, 1 or 0) and the
        mask of the main run.
    """
    corner_voxels = ndi.binary_dilation(other, FULL_NEIGHBORHOOD) & leaf & at_surface
    free_surface = leaf & at_surface & ~corner_voxels
    runs, n_runs = ndi.label(free_surface, FULL_NEIGHBORHOOD)
    if not n_runs:
        return "no free surface", np.zeros((0, 2)), free_surface
    sizes = np.bincount(runs.ravel())[1:]
    largest = np.flatnonzero(sizes == sizes.max()) + 1
    to_tip = [np.linalg.norm(np.argwhere(runs == run) - tip_center, axis=1).min() for run in largest]
    main_run = runs == largest[int(np.argmin(to_tip))]
    groups, _ = ndi.label(corner_voxels, FULL_NEIGHBORHOOD)
    attached = sorted(set(np.unique(groups[ndi.binary_dilation(main_run, FULL_NEIGHBORHOOD)
                                           & corner_voxels]).tolist()) - {0})
    if len(attached) > 2:
        raise ValueError(f"the main run of a leaf's outline touches {len(attached)} corner groups")
    toward_run = cKDTree(np.argwhere(main_run))
    corners = []
    for group in attached:
        voxels = np.argwhere(groups == group)
        corners.append(voxels[int(np.argmin(toward_run.query(voxels)[0]))])
    structure = ("no corner", "one corner", "two corners")[len(attached)]
    return structure, np.array(corners, float).reshape(-1, 2), main_run


# The structures of a leaf's outline with nothing sticking out of the label (``leaf_outline``)
STUBS = ("no free surface", "no corner")


def _beyond_wall(leaf: np.ndarray, other: np.ndarray, wall: np.ndarray, main_run: np.ndarray,
                 path_voxels: np.ndarray) -> np.ndarray:
    """The leaf's voxels that a wall across it separates from the other branches (2D), the main run
    of the outline included, in the pieces the leaf's path goes into.

    The wall's voxels stay in the label, as the outline's new stretch. The leaf's other voxels form
    pieces (full neighborhood). The pieces that touch another edge's region (``other``, full
    neighborhood) away from the wall are on the parent's side, where the leaf meets the other
    branches; the other regions' voxels next to the wall are left out, since those at a corner
    also touch the voxels beside the corner beyond the wall. The result is made of the pieces that
    hold voxels of the main run and are not on the parent's side; the main run can go on past a
    corner, on the parent's side. A branch that winds back over the wall's line is taken whole,
    and nothing is taken when the part beyond the wall touches another branch, as the rim of a
    hole in the label does.

    When the leaf's path (``path_voxels``, its skeleton voxels and its tip) goes into some of these
    pieces, only those are taken: the others are features of the outline beside the leaf, such as
    strips of the label along the wall or another protrusion, that the leaf does not explain. When
    it goes into none, as when the skeleton ends short of the wall, all are taken: the leaf is
    there because the label bulges out beyond the wall, and no piece is more the leaf's than another.
    """
    pieces, _ = ndi.label(leaf & ~wall, FULL_NEIGHBORHOOD)
    away_from_wall = other & ~ndi.binary_dilation(wall, FULL_NEIGHBORHOOD)
    parent_side = set(np.unique(pieces[ndi.binary_dilation(away_from_wall, FULL_NEIGHBORHOOD)]).tolist())
    with_main_run = set(np.unique(pieces[main_run]).tolist())
    beyond = with_main_run - parent_side - {0}
    entered = beyond & set(np.unique(pieces[path_voxels]).tolist())
    return np.isin(pieces, list(entered or beyond))


def _mouth_wall(shape, corners: np.ndarray) -> np.ndarray:
    """The wall at the mouth of a leaf with two corners (2D): the voxels whose centers lie within
    half a diagonal of the segment between the corners, in an image of ``shape``."""
    positions = np.indices(shape).transpose(1, 2, 0).reshape(-1, 2)
    return _distance_to_segment(positions, corners[0], corners[1]).reshape(shape) <= WALL_HALF_WIDTH


def bulge_region(leaf: np.ndarray, other: np.ndarray, corners: np.ndarray, main_run: np.ndarray,
                 path_voxels: np.ndarray) -> np.ndarray:
    """The region of a leaf with two corners that lies beyond its mouth (2D): the leaf's voxels that
    the mouth, the segment between the corners, separates from the other branches
    (``_beyond_wall``).

    The wall is made of the voxels whose centers lie within half a diagonal of the segment,
    so a mouth along a staircase outline cuts nothing, and no path through full neighbors crosses
    it. Coordinates are those of the masks.
    """
    return _beyond_wall(leaf, other, _mouth_wall(leaf.shape, corners), main_run, path_voxels)


def corner_region(leaf: np.ndarray, other: np.ndarray, corner: np.ndarray, toward_tip: np.ndarray,
                  main_run: np.ndarray, path_voxels: np.ndarray) -> np.ndarray:
    """The region of a leaf with one corner that lies beyond the corner (2D): the leaf's voxels that
    a wall through the corner, across the leaf's centerline, separates from the other branches
    (``_beyond_wall``).

    The wall lies along the line through the corner perpendicular to ``toward_tip``, the
    centerline's direction at its point nearest the corner. Of the leaf's voxels whose centers lie
    within half a diagonal of the line, it is the piece (full neighborhood) that holds the corner: a
    band that narrow is connected along the line, so it crosses the leaf from the corner whatever
    the line's direction, even through a neck one voxel wide, and it ends where the leaf does. The
    leaf's voxels along the line elsewhere, such as across a hole in the label, are not part of it.
    Empty when ``toward_tip`` is zero. Coordinates are those of the masks.
    """
    wall = _corner_wall(leaf, corner, toward_tip)
    if not wall.any():
        return wall
    return _beyond_wall(leaf, other, wall, main_run, path_voxels)


def _corner_wall(leaf: np.ndarray, corner: np.ndarray, toward_tip: np.ndarray) -> np.ndarray:
    """The wall through the corner of a leaf with one corner (``corner_region``); empty when
    ``toward_tip`` is zero."""
    length = np.linalg.norm(toward_tip)
    if length == 0:
        return np.zeros(leaf.shape, bool)
    across = (np.indices(leaf.shape).transpose(1, 2, 0) - corner) @ (toward_tip / length)
    band, _ = ndi.label(leaf & (np.abs(across) <= WALL_HALF_WIDTH), FULL_NEIGHBORHOOD)
    return band == band[tuple(np.round(corner).astype(int))]


def _inside_depth(cut: np.ndarray, wall: np.ndarray) -> float:
    """How deep a bulge is (2D): the largest distance from the wall's voxels to a voxel of the cut,
    along paths inside the two (steps of 1 and sqrt(2) between full neighbors), plus half a voxel,
    since the label's surface lies half a voxel beyond the farthest voxel's center; 0 when no voxel
    of the cut is reached."""
    if not cut.any() or not wall.any():
        return 0.0
    distance = _nearest_inside(cut | wall, np.argwhere(wall))[0][cut]
    distance = distance[np.isfinite(distance)]
    return float(distance.max()) + HALF_VOXEL if len(distance) else 0.0


def _point_mask(voxels: np.ndarray, shape) -> np.ndarray:
    """The mask of the given voxels that lie inside an image of ``shape``."""
    mask = np.zeros(shape, bool)
    inside = np.all((voxels >= 0) & (voxels < np.array(shape)), axis=1)
    mask[tuple(voxels[inside].T)] = True
    return mask


def cut_bulge(graph: nx.MultiGraph, tip, parent, key, maps: LeafMaps) -> dict:
    """The bulge of the leaf from ``parent`` to ``tip``, its part of the label beyond a wall at its
    mouth (2D only), and the bulge's measures.

    - Corners and structure: those of the leaf's outline (``leaf_outline``), its region being the
      leaf's voxels in the label map and the other regions those of every other edge of the graph
      (taking only the edges at ``parent`` loses the corners of about a fifth of the leaves, where
      the label map gives the leaf's surroundings to a neighboring vessel). A leaf with no free
      surface or no corner is a stub: nothing of it sticks out of the label, and nothing more is
      measured.
    - Wall and cut: with two corners, the wall is the mouth, the voxels within half a diagonal of
      the segment between the corners, and the cut is the leaf's region beyond it
      (``bulge_region``). With one corner, the wall runs through the corner across the leaf's
      centerline, perpendicular to the centerline's direction at its point nearest the corner (the
      leaf's path from the parent node to the tip, smoothed along its length as for the edge
      lengths, ``LENGTH_SIGMA`` points), and the cut is the leaf's region beyond it
      (``corner_region``). Of the region's pieces, the cut holds those the leaf's path goes into,
      or all if it goes into none. The cut is the label's part that is spurious when the leaf is
      removed.
    - depth: how far the bulge goes beyond the wall, the largest distance from the wall's voxels in
      the leaf to a voxel of the cut along paths inside them, plus half a voxel (``_inside_depth``).
      It follows a curved branch, does not depend on where the leaf's path or tip happens to end,
      and is measured from every piece of a wall that the background cuts into pieces, since each
      lies on the mouth.
    - area: the number of voxels of the cut.
    - bulge: the bulge size, 2 (depth - 1/2)^2 / area, the aspect ratio (length squared over area)
      of the bulge doubled across its mouth. The depth less its half voxel counts from the wall's
      voxel centers, as the area counts the cut's voxels, so a band n voxels deep and w wide gives
      2n/w and a half disk 4/pi whatever its size. It does not depend on a width measured at one
      place, which bulges do not have: some are half domes, some thin out with depth, some have a
      neck. NaN when the cut is empty.

    Returns a dictionary with ``structure``, ``corners`` (the corners used, an (n, 2) array),
    ``cut`` (an (n, 2) array of voxel coordinates), ``depth``, ``area`` and ``bulge``.
    """
    ndim = len(graph.nodes[tip]["center"])
    if ndim != 2:
        raise ValueError("the cut bulge is defined in 2D only")
    data = graph.edges[parent, tip, key]
    path = np.asarray(data["skeleton_path"], float).reshape(-1, 2)
    if tip < parent:            # paths are stored from the node of smaller index
        path = path[::-1]
    tip_center = np.asarray(graph.nodes[tip]["center"], float)
    parent_center = np.asarray(graph.nodes[parent]["center"], float)
    result = {"structure": "no free surface", "corners": np.zeros((0, 2)), "cut": np.zeros((0, 2), int),
              "depth": 0.0, "area": 0, "bulge": np.nan}

    edge = (min(parent, tip), max(parent, tip), key)
    leaf_id = maps.id_of_edge.get(edge)
    if leaf_id is None or maps.boxes[leaf_id - 1] is None:
        return result
    box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in maps.boxes[leaf_id - 1])
    offset = np.array([s.start for s in box])
    ids = maps.edge_image[box]
    leaf = ids == leaf_id
    other = (ids != 0) & ~leaf
    image_side = np.zeros(maps.label.shape, bool)
    image_side[[0, -1], :] = image_side[:, [0, -1]] = True
    at_surface = (maps.surface | image_side)[box]
    structure, corners, main_run = leaf_outline(leaf, other, at_surface, tip_center - offset)
    result.update(structure=structure, corners=corners + offset)
    if structure in STUBS:
        return result

    points = np.vstack([path, tip_center[None]])
    path_voxels = _point_mask(np.round(points).astype(int) - offset, leaf.shape)
    if len(corners) == 2:
        wall = _mouth_wall(leaf.shape, corners)
    else:
        polyline = smooth_path(np.vstack([parent_center[None], path, tip_center[None]]), LENGTH_SIGMA) - offset
        nearest_vertex = int(np.argmin(np.linalg.norm(polyline - corners[0], axis=1)))
        # the centerline's direction at that vertex: between its neighbors
        toward_tip = polyline[min(nearest_vertex + 1, len(polyline) - 1)] - polyline[max(nearest_vertex - 1, 0)]
        wall = _corner_wall(leaf, corners[0], toward_tip)
    cut = _beyond_wall(leaf, other, wall, main_run, path_voxels) if wall.any() else np.zeros(leaf.shape, bool)
    depth = _inside_depth(cut, wall & leaf)
    area = int(cut.sum())
    result.update(cut=np.argwhere(cut) + offset, depth=depth, area=area,
                  bulge=2 * (depth - HALF_VOXEL) ** 2 / area if area else np.nan)
    return result


@dataclass(frozen=True)
class PruneBulges:
    """Removes the leaf branches that bulge only a little out of the label where they meet the
    other branches, and records the bulge as spurious label voxels (2D only).

    A leaf is judged by its bulge (``cut_bulge``), its part of the label beyond a wall at its mouth:
    the segment between the two corners where the outline of its part of the label leaves the other
    branches (``leaf_outline``), or with a single corner a wall through it across the leaf. The
    bulge is the leaf's spurious part. The bulge's depth is the main measure, and the leaf is judged
    in this order:

    - With no free surface or no corner, nothing of the leaf sticks out of the label: it is a stub,
      and it is removed, with no spurious part.
    - A bulge of fewer than ``min_bulge_voxels`` voxels, or an empty one, is too small to measure
      and is removed: at that size it is a tooth of the label's staircase outline whatever its
      shape. With the default of 6, such a bulge is at most 5.74 voxels deep, and one of 5 voxels
      takes few shapes (strips, clumps, small blocks and L shapes three voxels deep, a rare line
      one voxel wide), all of them teeth.
    - A bulge whose depth is at least ``min_salient_height`` times the typical vessel radius of the
      label (``typical_radius``) is kept: it sticks out of the label farther than the vessels'
      radius, a salient feature of the image. This is the step's main setting.
    - The bulges in between are borderline, and their shape decides: the leaf is kept when the
      bulge is at least ``min_bulge_size`` / 2 times as deep as its mean width (its area divided by
      its depth, both counted from the wall's voxel centers), and removed when it is blunter, a
      short bump on a vessel's side. The code compares the bulge size, 2 (depth - 1/2) / mean
      width, the aspect ratio of the bulge doubled across its mouth, with ``min_bulge_size``. A
      half disk has a bulge size of 4/pi = 1.27, and a band as deep as its width 2.

    The defaults were set by eye on leaves drawn at random from 2,919 real 2D projections. For
    ``min_salient_height``, the blunt bulges deeper than one typical radius looked borderline, and
    keeping them is the safer choice. For ``min_bulge_size``, the borderline bulges were clear
    removals below bulge size 1.27, likely removals up to 1.5 and likely branches above: the
    default 1.5 is a depth of 0.75 mean widths.

    The spurious parts are added to ``Context.removed_voxels``, and each leaf's part to the
    ``remove_leaf`` decision of its tip (``Decision.removed_voxels``); the label is not changed, so
    the later rounds judge the leaves on the label as given.

    ``min_salient_height`` None judges every bulge of ``min_bulge_voxels`` or more by its shape.

    The refiner repeats the step, and each call measures the leaves on the current graph, with the
    label map made again from the remaining edges. A leaf the rule keeps is not judged again in the
    later calls of the same run while its edge stays the same (same tip, parent and path): its bulge
    is the label's, which does not change, but the label map does, since a removed leaf's voxels go
    to the remaining edges, and a removal can move the region boundaries of leaves around it by a
    few voxels at their junctions. Judged again, 31 leaves of 27,285 kept on 48 real projections
    were removed in a later call, their corners moved by those few voxels or by a removed
    neighbor's voxels joining their region. A leaf whose edge a merge has changed, such as a leaf
    left alone at its node and merged with the edge beyond, is a new leaf and is judged. The kept
    leaves are recorded in ``Context.extras`` for the run, not in the graph.

    The leaves that own a crossing of the image's sides, a stretch of label voxels along a side,
    are vessels leaving the image and are never judged: their tips have the node attribute
    ``border``, which the refiner sets before the first pass (``border._mark_border``). Each
    crossing goes to the edge holding most of its voxels in the label map, so a spur or one arm of
    the fork that the thinning makes at a vessel's cut end is judged like any leaf.

    In each call, at every node of degree three or more, the leaves to remove are removed. A node
    keeps at least two edges: the leaves whose measure comes nearest the
    value that would keep them (the measure divided by its threshold) are spared for that, as in
    Voreen. Nodes left with two edges are then merged. Each removed leaf's decision records the
    measure it was removed by and its threshold: the bulge size and ``min_bulge_size``, the bulge's
    voxel count and ``min_bulge_voxels``, or 0 and ``min_bulge_voxels`` for a stub.
    """

    min_bulge_size: float = 1.5
    min_salient_height: float | None = 1.0
    min_bulge_voxels: int = 6
    name: str = field(default="PruneBulges", init=False, repr=False)
    supported_ndims: tuple = field(default=(2,), init=False, repr=False)

    def prepare(self, graph, context):
        context.extras[("bulges_kept", id(self))] = set()

    def __call__(self, graph, context):
        measured = {}

        def run():
            report = []
            kept = context.extras.setdefault(("bulges_kept", id(self)), set())
            changed, removed, cut = _prune_bulges(graph, context.label, self.min_bulge_size,
                                                  self.min_salient_height, self.min_bulge_voxels,
                                                  context.keep_rings, report, kept)
            context.removed_paths.extend(removed)
            context.removed_voxels |= cut
            # the voxels go with the removal of the tip, recorded even when the parent is merged
            for parent, tip, value, threshold, voxels in report:
                measured[(tip,)] = (value, threshold, voxels)
                measured[_pair(parent, tip)] = (value, threshold)
            return changed
        return _run_and_record(self.name, graph, run, "remove_leaf", "remove_edge", "remove_leaf",
                               measured, unmeasured=("merge_degree_two", "merge_edge"))


def _judge_leaf(parts: dict, min_bulge_size: float, salient_height: float,
                min_bulge_voxels: int) -> tuple[bool, float, float]:
    """Whether ``PruneBulges`` removes a leaf measured by ``cut_bulge``, with the measure it was
    judged by and that measure's threshold."""
    if parts["structure"] in STUBS:
        return True, 0.0, min_bulge_voxels
    if parts["area"] < min_bulge_voxels:
        return True, float(parts["area"]), min_bulge_voxels
    if parts["depth"] >= salient_height:
        return False, parts["depth"], salient_height
    return parts["bulge"] < min_bulge_size, parts["bulge"], min_bulge_size


def _leaf_identity(tip, parent, data: dict) -> tuple:
    """What identifies a leaf across the calls of ``PruneBulges``: its tip, its parent and its path,
    which a merge changes."""
    path = np.asarray(data["skeleton_path"])
    return tip, parent, path.shape, path.tobytes()


def _prune_bulges(graph: nx.MultiGraph, label: np.ndarray, min_bulge_size: float,
                  min_salient_height: float | None, min_bulge_voxels: int, keep_rings: bool = True,
                  report: list | None = None,
                  kept: set | None = None) -> tuple[bool, list[np.ndarray], np.ndarray]:
    """One round of ``PruneBulges`` on the graph, in place: whether anything was removed, the
    paths of the removed leaves in their spurious parts (the voxels of each leaf's skeleton path
    that lie in its cut), and the mask of their spurious label voxels.
    ``report`` receives (parent, tip, measure, threshold, spurious voxels) for every removed leaf.
    ``kept`` holds the identities (``_leaf_identity``) of the leaves the rule kept in the earlier
    rounds: they are not judged, and the leaves the rule keeps in this round are added to it. The
    leaves whose tip has the node attribute ``border`` are vessels leaving the image and are not
    judged."""
    maps = LeafMaps(graph, label)
    salient_height = (min_salient_height * typical_radius(label)
                      if min_salient_height is not None else np.inf)
    to_delete = []
    for node in list(graph.nodes):
        # the degree counts a loop at the node twice, as it holds two of the node's edge ends
        degree = graph.degree(node)
        if degree <= 2:
            continue
        incident = list(graph.edges(node, keys=True, data=True))
        candidates = []          # (measure over threshold, measure, threshold, cut, tip, u, v, key)
        for u, v, key, data in incident:
            tip = v if u == node else u
            if tip == node or graph.degree(tip) != 1:
                continue
            if graph.nodes[tip].get("border"):
                continue
            identity = _leaf_identity(tip, node, data)
            if kept is not None and identity in kept:
                continue
            parts = cut_bulge(graph, tip, node, key, maps)
            removed, value, threshold = _judge_leaf(parts, min_bulge_size, salient_height, min_bulge_voxels)
            if not removed and kept is not None:
                kept.add(identity)
            if removed:
                nearness = value / threshold if np.isfinite(threshold) else 0.0
                candidates.append((nearness, value, threshold, parts["cut"], tip, u, v, key))
        n_kept = degree - len(candidates)
        candidates.sort(key=lambda candidate: -candidate[0])
        to_delete += candidates[max(0, 2 - n_kept):]
    removed_paths = []
    cut = np.zeros(label.shape, bool)
    for _, value, threshold, voxels, tip, u, v, key in to_delete:
        if not graph.has_edge(u, v, key):
            continue
        parent = u if tip == v else v
        if report is not None:
            report.append((parent, tip, value, threshold, np.asarray(voxels, int).reshape(-1, 2)))
        leaf_cut = np.zeros(label.shape, bool)
        leaf_cut[tuple(np.asarray(voxels, int).reshape(-1, 2).T)] = True
        path = np.asarray(graph[u][v][key]["skeleton_path"], int).reshape(-1, 2)
        removed = path[leaf_cut[tuple(path.T)]] if len(path) else path
        if len(removed):
            removed_paths.append(removed)
        cut |= leaf_cut
        graph.remove_edge(u, v, key)
        if graph.degree(tip) == 0:
            graph.remove_node(tip)
    if to_delete:
        merge_degree_two_nodes(graph, keep_rings=keep_rings)
    return bool(to_delete), removed_paths, cut
