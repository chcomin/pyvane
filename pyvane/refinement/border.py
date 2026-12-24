"""The refinement step ``MarkBorder``, and the tests of whether a leaf branch belongs to a vessel
cut by a side of the image: in 2D, the ownership of the label's crossings of the sides, which
``PruneBulges`` also uses; in 3D, the reach and direction of the leaf's end, which ``PruneSpurs``
also uses.
"""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy import ndimage as ndi

from pyvane.graph.label_map import centerline_map_to_edges, map_label_to_centerline
from pyvane.graph.paths import arc_length, bresenham_3d, index_back_along, without_retracing
from pyvane.label_geometry import vessel_radius

# A leaf points to the border if its last END_LENGTH_RADII tip radii make an angle of at most
# BORDER_ANGLE degrees with the outward normal of the nearest XY face (chosen on synthetic
# stacks with ground truth: 75 degrees kept too many spurs, 45 degrees fewer real cut vessels)
BORDER_ANGLE = 60.0
END_LENGTH_RADII = 3.0
# The border flag (_mark_border) only needs the end not to point away from the face: with
# BORDER_ANGLE, half of the vessels cut by the face were not flagged on synthetic stacks
# (oblique vessels, ends bent by the thinning) for no gain in precision
MARK_ANGLE = 90.0
# A tip reaches an XY face if it is within (TIP_TOLERANCE_RADII x its vessel radius + 1) voxels
# of it: the thinning stops the skeleton about one radius before the face, up to two in labels
# that are taller than wide (2 found slightly more vessels cut by the face than 1 on the
# synthetic stacks)
TIP_TOLERANCE_RADII = 2.0


def nearest_xy_face(voxel, shape) -> tuple[int, tuple, np.ndarray]:
    """The side of the image nearest to a voxel.

    Args:
        voxel: A (z, y, x) or (y, x) voxel.
        shape: The shape of the image.

    Returns:
        The distance to that side in voxels, the voxel of the side nearest to ``voxel``, and the
        side's outward unit normal in (y, x).
    """
    *z, y, x = (int(v) for v in voxel)
    height, width = shape[-2:]
    faces = [(y, (*z, 0, x), (-1.0, 0.0)), (height - 1 - y, (*z, height - 1, x), (1.0, 0.0)),
             (x, (*z, y, 0), (0.0, -1.0)), (width - 1 - x, (*z, y, width - 1), (0.0, 1.0))]
    distance, face_voxel, normal = min(faces)
    return distance, face_voxel, np.array(normal)


def _segment(start, end) -> np.ndarray:
    """The voxels of the straight segment from ``start`` to ``end``, both included."""
    start, end = np.asarray(start, np.int32), np.asarray(end, np.int32)
    if len(start) == 2:
        line = bresenham_3d(np.r_[0, start].astype(np.int32), np.r_[0, end].astype(np.int32))
        return line[:, 1:]
    return bresenham_3d(start, end)


def touches_xy_border(radius_map: np.ndarray, voxel) -> bool:
    """Whether the label at ``voxel`` reaches a side of the image.

    Thinning stops the skeleton of a vessel cut by a side of the image up to one vessel radius
    before the side, two in labels taller than wide. The voxel therefore counts as reaching the side
    when it lies within ``TIP_TOLERANCE_RADII`` times its vessel radius plus one voxel of the side
    and the straight segment from it to the side lies in the label.
    """
    distance, face_voxel, _ = nearest_xy_face(voxel, radius_map.shape)
    if distance > TIP_TOLERANCE_RADII * vessel_radius(radius_map, voxel) + 1:
        return False
    segment = _segment(voxel, face_voxel)
    return bool(np.all(radius_map[tuple(segment.T)] > 0))


def _leaf_points(graph: nx.MultiGraph, tip, parent, data: dict) -> np.ndarray:
    """The points of a leaf branch from the parent's center to the tip's center, reversing the
    stored path when needed (paths are stored from the node of smaller index).
    """
    n_dims = len(graph.nodes[tip]["center"])
    path = np.asarray(data["skeleton_path"], float).reshape(-1, n_dims)
    if tip < parent:
        path = path[::-1]
    return np.vstack([graph.nodes[parent]["center"], path, graph.nodes[tip]["center"]])


def points_to_border(graph: nx.MultiGraph, tip, parent, data: dict,
                     radius_map: np.ndarray, max_angle: float = BORDER_ANGLE) -> bool:
    """Whether the end of a leaf branch points to the nearest side of the image: the vector over its
    last ``END_LENGTH_RADII`` tip radii makes an angle of at most ``max_angle`` degrees with the
    outward normal of that side. The spurs that the skeleton grows along z inside blurred vessels
    point along z, at about 90 degrees from the normal.
    """
    tip_voxel = graph.nodes[tip]["center"]
    _, _, normal = nearest_xy_face(tip_voxel, radius_map.shape)
    points = _leaf_points(graph, tip, parent, data)
    back = index_back_along(points, END_LENGTH_RADII * vessel_radius(radius_map, tip_voxel))
    end_vector = points[-1] - points[back]
    norm = np.linalg.norm(end_vector)
    if norm == 0:
        return False
    return bool(end_vector[-2:] @ normal >= np.cos(np.radians(max_angle)) * norm)


def is_border_leaf(graph: nx.MultiGraph, tip, parent, data: dict,
                   radius_map: np.ndarray) -> bool:
    """Whether a leaf branch reaches a side of the image and points to it (``touches_xy_border`` and
    ``points_to_border``). Such a branch may be a vessel leaving the image, which cannot be told
    from a spur on a vessel touching the side, so ``PruneSpurs`` does not remove it.
    """
    return (touches_xy_border(radius_map, graph.nodes[tip]["center"])
            and points_to_border(graph, tip, parent, data, radius_map))


def _crossing_owner(counts: np.ndarray, path_length) -> int:
    """The id of the edge that owns a crossing, from the number of the crossing's voxels each edge
    id holds (``counts``): the id with the largest count; among equal counts, the one whose
    ``path_length(id)`` is the longest, then the smallest id."""
    tied = np.flatnonzero(counts == counts.max())
    return int(max(tied, key=lambda edge_id: (path_length(edge_id), -edge_id)))


def crossing_owner_tips(graph: nx.MultiGraph, label: np.ndarray) -> set:
    """The tips of the leaf branches of a 2D graph that own a crossing of the image's sides.

    A crossing is a stretch of label voxels along the sides of the image: a connected piece,
    through full neighbors, of the label voxels in the image's first and last rows and columns (a
    piece can turn a corner of the image). Each crossing is given to one edge, the one whose part
    of the label (``pyvane.graph.label_map``) holds most of its voxels; when edges hold the same
    number, the one with the longer skeleton path, then the one listed first by the label map. When
    that edge is a leaf branch, its tip is returned; when both its ends are tips (an edge with no
    junction), the end nearest the crossing.

    A leaf whose part of the label merely touches a side is not taken as a vessel leaving the
    image: a spur next to a vessel that crosses the side reaches it by a voxel or two, and the
    thinning ends a vessel cut by the side with a fork whose two short leaves split the crossing.
    Giving each crossing to one edge keeps one branch per vessel leaving the image, whatever the
    direction of the branch's end, which the thinning bends along the side when the vessel leaves
    it at a slant. On 2,919 real 2D projections, the parent of a leaf sharing its crossing lay
    within half the crossing's width of the side in 96% of the cases, as in the fork of a cut end.
    Of the leaves left unmarked, ``PruneBulges`` kept 24,027, most by their depth, and removed
    31,961, 89% of them with fewer than 6 voxels beyond their mouth.

    Args:
        graph: The graph.
        label: The 2D binary label the graph was made from.
    """
    label = np.asarray(label, bool)
    labeled, centerline_of_id, _ = map_label_to_centerline(graph, label)
    edge_image, edge_of_id = centerline_map_to_edges(labeled, centerline_of_id)
    sides = np.zeros(label.shape, bool)
    sides[[0, -1], :] = True
    sides[:, [0, -1]] = True
    crossings, _ = ndi.label(label & sides, structure=np.ones((3, 3), bool))

    def path_length(edge_id):
        u, v, key = edge_of_id[edge_id]
        data = graph[u][v][key]
        return data.get("skeleton_length_vox", len(data["skeleton_path"]))

    tips = set()
    for index, box in enumerate(ndi.find_objects(crossings), 1):
        inside = crossings[box] == index
        counts = np.bincount(edge_image[box][inside])
        counts[0] = 0
        if not counts.any():
            continue
        owner = _crossing_owner(counts, path_length)
        u, v, _ = edge_of_id[owner]
        ends = [end for end in {u, v} if u != v and graph.degree(end) == 1]
        if not ends:
            continue
        voxels = np.argwhere(inside) + [s.start for s in box]
        tips.add(min(ends, key=lambda end: np.min(np.linalg.norm(
            voxels - np.asarray(graph.nodes[end]["center"]), axis=1))))
    return tips


def _extend_to_face(graph: nx.MultiGraph, tip, radius_map: np.ndarray) -> None:
    """Moves a leaf's tip to the nearest side of the image and extends its path by the straight
    segment.
    """
    ((u, v, key),) = graph.edges(tip, keys=True)
    parent = v if u == tip else u
    data = graph[u][v][key]
    old_center = np.asarray(graph.nodes[tip]["center"], np.int32)
    _, face_voxel, _ = nearest_xy_face(old_center, radius_map.shape)
    face_voxel = np.asarray(face_voxel, np.int32)
    if np.array_equal(face_voxel, old_center):
        return
    n_dims = len(old_center)
    path = np.asarray(data["skeleton_path"], np.int32).reshape(-1, n_dims)
    if tip < parent:
        path = path[::-1]                                   # parent -> tip
    # the old center and the segment to the face, without going back over the same voxels
    # (the segment can run back over the end of the path)
    added = _segment(old_center, face_voxel)[:-1]
    chain = without_retracing(np.vstack([np.atleast_2d(graph.nodes[parent]["center"]), path, added,
                                   face_voxel[None]]).astype(np.int32))
    path = chain[1:-1]
    if tip < parent:
        path = path[::-1]
    graph.nodes[tip]["center"] = face_voxel
    data["skeleton_path"] = np.ascontiguousarray(path)
    data["skeleton_length_vox"] = float(arc_length(graph, data["skeleton_path"], u, v))


def _cut_by_side(graph: nx.MultiGraph, tip, radius_map: np.ndarray) -> bool:
    """Whether a leaf's tip lies near a side of the image, its label reaching that side
    (``touches_xy_border``), and the leaf's end does not point away from it (``points_to_border``
    with ``MARK_ANGLE``, 90 degrees).

    This test is looser than the one that keeps leaves from being pruned (``is_border_leaf``): a
    leaf pointing away from a side cannot be a vessel leaving the image there, but otherwise the
    direction of a cut vessel's end is often bent by the thinning.
    """
    ((u, v, data),) = graph.edges(tip, data=True)
    parent = v if u == tip else u
    return (touches_xy_border(radius_map, graph.nodes[tip]["center"])
            and points_to_border(graph, tip, parent, data, radius_map, max_angle=MARK_ANGLE))


def extend_tips_to_sides(graph: nx.MultiGraph, radius_map: np.ndarray) -> None:
    """Moves, in place, the tips of the leaf branches cut by a side of the image (``_cut_by_side``)
    to the nearest side, and extends their paths by the straight segment
    (``_extend_to_face``).

    The projection guide (``pyvane.refinement.projection``) uses it so that its tips show where a
    vessel leaving the image ends: at the side, not where the thinning of the projection stopped.
    ``PlaceLeafTips`` then moves the 3D tips that match them. ``MarkBorder`` moves no tip.
    """
    for node in list(graph.nodes):
        if (graph.degree(node) == 1 and not graph.has_edge(node, node)
                and _cut_by_side(graph, node, radius_map)):
            _extend_to_face(graph, node, radius_map)


def _mark_border(graph: nx.MultiGraph, context) -> None:
    """Marks, in place, the tips of the vessels cut by the sides of the image with the node
    attribute ``border`` (the method of ``MarkBorder``). It changes no node position and no path.

    In 2D, a tip is marked when its leaf owns a crossing of the sides (``crossing_owner_tips``); in
    3D, when its leaf is cut by a side by reach and direction (``_cut_by_side``). A tip marked
    earlier in the run stays marked, and nodes that are not tips get False.

    In 2D, ``Refiner.run`` marks the tips before the first pass, so that ``PruneBulges`` does not
    judge them, and again after the passes. A marked tip keeps its mark
    through the run: no step creates a tip, and a merge removes nodes of degree two, never a tip.
    The label map is made again in every round of ``PruneBulges``, and its boundaries move by a few
    voxels after removals: recomputed after each round on 2,919 real projections, the ownership
    left 1,109 marked tips, which therefore stay marked. A merge can also join an edge that owns a
    crossing to a leaf, making a longer leaf that owns it without a mark; the marking after the
    passes marks it. ``PruneBulges`` kept all 1,834 such leaves on those projections anyway, by
    their depth.

    Args:
        graph: The graph, changed in place.
        context: The context of the refinement run (``pyvane.refinement.base.Context``).
    """
    owners = crossing_owner_tips(graph, context.label) if context.ndim == 2 else None
    for node in graph.nodes:
        is_border = False
        if graph.degree(node) == 1 and not graph.has_edge(node, node):
            is_border = graph.nodes[node].get("border", False) or (
                node in owners if owners is not None else _cut_by_side(graph, node, context.radius_map))
        graph.nodes[node]["border"] = bool(is_border)


@dataclass(frozen=True)
class MarkBorder:
    """Marks the ends of the vessels cut by the sides of the image.

    Thinning treats the outside of the image as background, so the skeleton of a vessel cut by a
    side stops before it, or ends with a fork there, and the graph shows a vessel end where the
    vessel actually leaves the image. This step marks such tips with the node attribute
    ``border`` (``_mark_border``), so that measures that count vessel ends can leave them out. It
    only adds that attribute: it moves no tip and changes no path. In 3D, a tip is marked when its
    label reaches a side and its end does not point away from it. In 2D, the marked tips are those
    of the leaves that own a crossing of the sides, and ``Refiner.run`` marks them itself, before
    and after the passes, so the step is not needed there. Only the four sides of the image are considered, not its top and bottom faces: in
    blurred 3D stacks the vessels near those faces mostly run along them, so their labels touch the
    face without being cut by it. The step has no setting.
    """

    name: str = field(default="MarkBorder", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        _mark_border(graph, context)
        return []
