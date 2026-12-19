"""The refinement step ``MarkBorder``, and the tests of whether a leaf branch belongs to a vessel
cut by a side of the image, which ``PruneSpurs`` also uses.
"""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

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


def _mark_border(graph: nx.MultiGraph, radius_map: np.ndarray) -> None:
    """Marks, in place, the vessels cut by the sides of the image (the method of ``MarkBorder``).

    Every node gets the attribute ``border``. It is True for the tip of a leaf branch whose label
    reaches a side of the image (``touches_xy_border``) and whose end does not point away from that
    side (``points_to_border`` with ``MARK_ANGLE``, 90 degrees); such a tip is moved to the side and
    its path extended by the straight segment. This test is looser than the one that keeps leaves
    from being pruned (``is_border_leaf``): a leaf pointing away from a side cannot be a vessel
    leaving the image there, but otherwise the direction of a cut vessel's end is often bent by the
    thinning. Every edge gets ``border_fraction``, the fraction of its path voxels whose label
    reaches a side; the position and radius of an edge that grazes or runs along a side are
    uncertain there.

    Args:
        graph: The graph, changed in place.
        radius_map: The vessel radius map of the label the graph was made from.
    """
    for node in graph.nodes:
        is_border = False
        if graph.degree(node) == 1 and not graph.has_edge(node, node):
            ((u, v, data),) = graph.edges(node, data=True)
            parent = v if u == node else u
            is_border = (touches_xy_border(radius_map, graph.nodes[node]["center"])
                         and points_to_border(graph, node, parent, data, radius_map,
                                              max_angle=MARK_ANGLE))
        graph.nodes[node]["border"] = bool(is_border)
        if is_border:
            _extend_to_face(graph, node, radius_map)
    height, width = radius_map.shape[-2:]
    for *_, data in graph.edges(data=True):
        path = np.asarray(data["skeleton_path"], np.int32).reshape(-1, radius_map.ndim)
        if len(path) == 0:
            data["border_fraction"] = 0.0
            continue
        # only the voxels near a face need the segment test
        face_distance = np.min([path[:, -2], height - 1 - path[:, -2],
                                path[:, -1], width - 1 - path[:, -1]], axis=0)
        radii = np.maximum(radius_map[tuple(path.T)], 1.0)
        near = np.nonzero(face_distance <= TIP_TOLERANCE_RADII * radii + 1)[0]
        n_touching = sum(touches_xy_border(radius_map, path[i]) for i in near)
        data["border_fraction"] = n_touching / len(path)


@dataclass(frozen=True)
class MarkBorder:
    """Marks the ends of the vessels cut by the sides of the image.

    Thinning treats the outside of the image as background, so the skeleton of a vessel cut by a
    side stops before it, and the graph shows a vessel end where the vessel actually leaves the
    image. This step marks such tips with ``border=True`` and moves them to the side; every edge
    gets ``border_fraction``, the fraction of its path whose label reaches a side
    (``_mark_border``). Measures that count vessel ends can then leave the marked ones out. Only the
    four sides of the image are considered, not its top and bottom faces: in blurred 3D stacks the
    vessels near those faces mostly run along them, so their labels touch the face without being cut
    by it. The step has no setting.
    """

    name: str = field(default="MarkBorder", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        _mark_border(graph, context.radius_map)
        return []
