"""Pruning of spurious leaf branches, guided in 3D by the graph of the label projected along z.

A leaf branch is removed when it reaches less than ``spur_reach`` parent radii out of its
parent vessel in the image plane (in 3D, in XY). The reach is measured from the centerline of
the parent vessel, not from the junction node: the node is the junction voxel nearest the
mean of the junction's skeleton voxels, pulled off the vessel axis into the branch. For the
same reason the parent radius is the mean radius along that centerline, not the radius at the
node, which depends on where the node falls. This is the knob of the leaves: higher values remove more spurs and more
short real branches.

In 3D, with a low axial resolution (widefield or confocal 10x), vessels in the label are
several times taller than wide. The skeleton of such a cross-section grows short branches
towards the top and bottom of the vessel (z-spurs). Their 3D lengths overlap those of real
branches, but their reach in XY is small. Real vessel ends that point along z are short in XY
too; the projection of the label along z tells them apart: a real vessel end or branch is a tip
of the projected graph, a z-spur is not. The projected graph is pruned with the same
``spur_reach``, so that a branch is judged by its reach whatever its direction. So, in 3D, a
leaf branch is also kept if

- a tip of the projected graph matches it (within ``match_distance`` in XY, pointing the same
  way in XY), or
- its tip is within ``face_distance`` of the top or bottom face of the image (a vessel cut by
  the image; those cut by the XY borders end in the projected graph too), or
- its tip is near the top or bottom face of the image (within 2 tip radii + 1 voxel) and it
  reaches at least ``spur_reach`` parent radii out of its parent along z, a step along z
  counted over the label's elongation: a vessel leaving through that face, whose skeleton stops
  before the face. A z-spur stays inside its parent's blurred body (vasynth log E051).

In 2D there is no projection: only the reach rule applies.

In such tall labels the end cap of a vessel has a vertical medial sheet, so the skeleton tip of
a vessel end stops short of it in XY, or climbs or dives along z (into a bump of the label
surface). After the refinement, ``place_leaf_tips`` cuts the end of each leaf that runs off
the vessel axis along z and, where a tip of the projected graph matches it, extends it in XY to
that tip. Only the tips move; the topology does not change.

The guided pruning was developed for confocal stacks of cortical capillaries
(``context/pyvane_handoff/guided_pruning`` in the analysis that introduced it). Every distance
is relative to the vessel size: the unit of a leaf branch is
the radius of its parent vessel (``label_geometry.vessel_radius_map``, in-plane in 3D), and
the unit of the projected graph is the radius of the projected label. The default values were
chosen on synthetic stacks with ground truth (widefield 10x and 20x, confocal 10x; exact masks
and realistic labels). Arrays are indexed (z, y, x) or (y, x).
"""

from typing import NamedTuple

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from pyvane.graph.border import is_border_leaf
from pyvane.graph.label_geometry import vessel_radius
from pyvane.graph.refinement import _extract_trash_path, remove_degree_two_nodes
from pyvane.graph.util import bresenham_3d, compute_arc_length


class ProjectionGuide(NamedTuple):
    """Tips of the graph of the label projected along z.

    Attributes:
        tip_positions: (n, 2) YX positions of the tips.
        tip_directions: (n, 2) unit YX directions of the branch ends, pointing to the tips.
    """
    tip_positions: np.ndarray
    tip_directions: np.ndarray


def _points_from(graph: nx.MultiGraph, start, end, data: dict) -> np.ndarray:
    """Points of an edge from the center of ``start`` to the center of ``end`` (paths are
    stored from the node of smaller index to the larger one)."""
    n_dims = len(graph.nodes[start]["center"])
    path = np.asarray(data["path"], float).reshape(-1, n_dims)
    if end < start:
        path = path[::-1]
    return np.vstack([graph.nodes[start]["center"], path, graph.nodes[end]["center"]]).astype(float)


def _branch_end(graph: nx.MultiGraph, tip, parent, data: dict,
                direction_length: float) -> tuple[np.ndarray, np.ndarray]:
    """YX position of a tip and the unit YX direction of the last ``direction_length`` path
    points of its branch (voxels), pointing to the tip."""
    points = _points_from(graph, parent, tip, data)
    tip_position = points[-1, -2:]
    back_index = max(len(points) - 1 - round(direction_length), 0)
    direction = tip_position - points[back_index, -2:]
    norm = np.linalg.norm(direction)
    return tip_position, (direction / norm if norm else direction)


def projection_guide(bin_img: np.ndarray, prune_ratio_2d: float = 1.0,
                     direction_length: float = 3.0) -> ProjectionGuide:
    """Tips of the graph of the label projected along z (a pixel is foreground if any voxel
    of its column is).

    Args:
        bin_img: 3D binary image (z, y, x).
        prune_ratio_2d: Pruning of the projected graph: its ``spur_reach`` (leaf branches
            reaching less than this many parent radii are removed); the other ``refine_graph``
            parameters keep their defaults. ``refine_graph`` passes its own ``spur_reach``.
        direction_length: Length of the branch end used for its direction, in units of the
            radius of the projected label at the branch's parent node.
    """
    # Imported here because pyvane.graph.creation imports pyvane.graph.refinement
    from pyvane.graph.creation import graph_from_skeleton, remove_clusters
    from pyvane.graph.refinement import refine_graph
    from pyvane.skeletonization import skeletonize

    projection = np.asarray(bin_img, bool).any(axis=0)
    skeleton_2d = skeletonize(projection, method="skimage")
    edt_2d = distance_transform_edt(projection)
    condensed_2d = remove_clusters(graph_from_skeleton(skeleton_2d))
    graph_2d, _, _ = refine_graph(condensed_2d, projection, edt_bg=edt_2d,
                                  spur_reach=prune_ratio_2d)
    positions, directions = [], []
    for node in graph_2d.nodes:
        if graph_2d.degree(node) != 1:
            continue
        ((u, v, data),) = graph_2d.edges(node, data=True)
        parent = v if u == node else u
        parent_radius = vessel_radius(edt_2d, graph_2d.nodes[parent]["center"])
        position, direction = _branch_end(graph_2d, node, parent, data,
                                          direction_length * parent_radius)
        positions.append(position)
        directions.append(direction)
    return ProjectionGuide(np.array(positions, float).reshape(-1, 2),
                           np.array(directions, float).reshape(-1, 2))


def _junction_leaves(graph: nx.MultiGraph) -> list[tuple]:
    """(tip, parent, edge data) of the leaf branches attached to a node of degree >= 3."""
    leaves = []
    for u, v, data in graph.edges(data=True):
        degree_u, degree_v = graph.degree(u), graph.degree(v)
        if min(degree_u, degree_v) == 1 and max(degree_u, degree_v) >= 3:
            leaves.append((u, v, data) if degree_u == 1 else (v, u, data))
    return leaves


# Length of the parent vessel around a junction that gives its centerline and radius, beyond
# the junction sphere, in junction radii
PARENT_WINDOW = 3.0


def _parent_vessel(graph: nx.MultiGraph, parent, radius_map: np.ndarray) -> np.ndarray:
    """Centerline points of the parent vessel of the leaves of a junction: the path points of
    its edges that are not leaf branches or self-loops, within ``PARENT_WINDOW`` junction radii
    outside the junction sphere. Empty if the junction has no such edge."""
    center = np.asarray(graph.nodes[parent]["center"], float)
    junction_radius = vessel_radius(radius_map, center)
    vessel_points = []
    for u, v, data in graph.edges(parent, data=True):
        other = v if u == parent else u
        if other == parent or graph.degree(other) == 1:
            continue
        points = _points_from(graph, parent, other, data)[1:-1]
        distances = np.linalg.norm(points - center, axis=1)
        in_window = ((distances > junction_radius)
                     & (distances <= (1 + PARENT_WINDOW) * junction_radius))
        vessel_points.append(points[in_window])
    if not vessel_points:
        return np.zeros((0, len(center)))
    return np.vstack(vessel_points)


def _parent_radius(graph: nx.MultiGraph, parent, radius_map: np.ndarray) -> float:
    """Distance unit of a leaf branch: the mean in-plane radius along its parent vessel
    (``_parent_vessel``), or the in-plane radius at the junction center if the junction has no
    parent vessel (only leaves and self-loops). The radius at the junction node is not the
    vessel radius: the node lies off the vessel axis, inside the junction region."""
    vessel_points = _parent_vessel(graph, parent, radius_map)
    radii = radius_map[tuple(vessel_points.astype(int).T)]
    radii = radii[radii > 0]
    if len(radii):
        return max(float(radii.mean()), 1.0)
    return vessel_radius(radius_map, graph.nodes[parent]["center"])


def _match_tips(graph: nx.MultiGraph, radius_map: np.ndarray, guide: ProjectionGuide,
                kept_tips: set, claimed_guide_tips: set, match_distance: float,
                direction_length: float) -> None:
    """Matches the leaf branches not kept yet to the guide tips not claimed yet, greedily,
    nearest first. A pair needs the two branch ends to point the same way in XY (non-negative
    cosine). Distances are in units of the leaf's parent radius. Updates ``kept_tips`` (3D tip
    nodes) and ``claimed_guide_tips`` (guide indices)."""
    leaves = [leaf for leaf in _junction_leaves(graph) if leaf[0] not in kept_tips]
    if not leaves or not len(guide.tip_positions):
        return
    radii = np.array([_parent_radius(graph, parent, radius_map) for _, parent, _ in leaves])
    ends = [_branch_end(graph, tip, parent, data, direction_length * radius)
            for (tip, parent, data), radius in zip(leaves, radii)]
    leaf_positions = np.array([position for position, _ in ends])
    leaf_directions = np.array([direction for _, direction in ends])
    candidates = []
    guide_tree = cKDTree(guide.tip_positions)
    near_tips = guide_tree.query_ball_point(leaf_positions, match_distance * radii)
    for i, near in enumerate(near_tips):
        for j in near:
            if j not in claimed_guide_tips and leaf_directions[i] @ guide.tip_directions[j] >= 0:
                distance = np.linalg.norm(leaf_positions[i] - guide.tip_positions[j])
                candidates.append((distance, i, j))
    for _, i, j in sorted(candidates):
        tip = leaves[i][0]
        if tip not in kept_tips and j not in claimed_guide_tips:
            kept_tips.add(tip)
            claimed_guide_tips.add(j)


def _xy_reach(graph: nx.MultiGraph, tip, parent, data: dict, radius_map: np.ndarray) -> float:
    """How far a leaf branch reaches out of its parent vessel in the image plane (voxels): the
    largest in-plane distance of its points to the parent centerline (``_parent_vessel``),
    minus the parent radius (``_parent_radius``), plus the vessel radius at the tip (the bulge
    length of Drees et al. 2021, measured in the plane). Without a parent vessel (a junction
    of leaves and self-loops), the distance is taken to the junction center."""
    points = _points_from(graph, parent, tip, data)
    vessel_points = _parent_vessel(graph, parent, radius_map)
    if len(vessel_points):
        # in-plane distance of each leaf point to the nearest point of the parent centerline
        reach = cKDTree(vessel_points[:, -2:]).query(points[:, -2:])[0].max()
    else:
        reach = np.hypot(*(points[:, -2:] - points[0, -2:]).T).max()
    parent_radius = _parent_radius(graph, parent, radius_map)
    tip_radius = vessel_radius(radius_map, graph.nodes[tip]["center"])
    return float(reach - parent_radius + tip_radius)


# A tip is near the top or bottom face of the image within (Z_FACE_RADII tip radii + 1) voxels:
# the thinning stops the skeleton about one radius before a face (as for the XY faces,
# border.TIP_TOLERANCE_RADII)
Z_FACE_RADII = 2.0


def _z_reach(graph: nx.MultiGraph, tip, parent, data: dict, radius_map: np.ndarray,
             z_scale: float) -> float:
    """How far a leaf branch reaches out of its parent vessel's body along z, in pixels (z
    counted with ``z_scale``): the largest z distance of its points to the parent centerline's
    mean depth, minus the parent radius, plus the tip radius."""
    points = _points_from(graph, parent, tip, data)
    vessel_points = _parent_vessel(graph, parent, radius_map)
    axis_z = (vessel_points[:, 0].mean() if len(vessel_points)
              else graph.nodes[parent]["center"][0])
    reach = np.abs(points[:, 0] - axis_z).max() * z_scale
    return float(reach - _parent_radius(graph, parent, radius_map)
                 + vessel_radius(radius_map, graph.nodes[tip]["center"]))


def _near_z_face(center, radius_map: np.ndarray) -> bool:
    """Whether a tip is within (``Z_FACE_RADII`` tip radii + 1) voxels of the top or bottom
    face of the image."""
    z = center[0]
    tolerance = Z_FACE_RADII * vessel_radius(radius_map, center) + 1
    return z <= tolerance or z >= radius_map.shape[0] - 1 - tolerance


def prune_leaves(graph: nx.MultiGraph, edt_bg: np.ndarray, radius_map: np.ndarray,
                 guide: ProjectionGuide | None = None, spur_reach: float = 2.5,
                 match_distance: float = 3.0, direction_length: float = 3.0,
                 face_distance: float = 0.0,
                 keep_rings: bool = True, report: list | None = None,
                 z_scale: float = 1.0) -> tuple[bool, list[np.ndarray]]:
    """Removes the leaf branches that do not reach out of their parent vessel (in place).

    Distances are in units of the vessel radius at the leaf's parent junction. Repeats until
    nothing changes:
    1. (3D, with a ``guide``) Each guide tip is matched to at most one leaf branch: the one
       whose tip is the nearest in XY, within ``match_distance``, and whose end points the same
       way in XY. Matched leaves are kept for good.
    2. At every node of degree >= 3, the leaf branches that are not matched are removed if
       they reach less than ``spur_reach`` out of their parent in the image plane, except
       those that reach an XY face of the image and point to it (``border.is_border_leaf``:
       possibly vessels leaving the image) and (3D) those whose tip is within
       ``face_distance`` of the top or bottom face. In 3D, a leaf whose tip is near the top
       or bottom face (``_near_z_face``) is also kept if it reaches at least ``spur_reach``
       out of its parent along z (``_z_reach``, z counted with ``z_scale``): a vessel leaving
       through that face, whose skeleton stops before it. A node keeps at least two edges
       (the longest leaves are kept for that).
    3. Nodes of degree 2 are merged.
    Only leaf branches are removed.

    Args:
        graph: Graph to modify in place.
        edt_bg: Euclidean distance transform of the background, for the removed paths.
        radius_map: ``label_geometry.vessel_radius_map`` of the binary image.
        guide: ``projection_guide`` of the binary image the graph was made from (3D only);
            None for no matching (as in 2D).
        spur_reach: Leaves reaching less than this far out of their parent in the image plane
            are removed (unless matched or on a z face).
        match_distance: Largest XY distance between a leaf tip and its guide tip.
        direction_length: Length of the branch end used for its direction.
        face_distance: Leaves whose tip is this close to the top or bottom face are kept (0:
            only tips on the face). Not used in 2D.
        keep_rings: Passed to ``remove_degree_two_nodes``.
        report: If a list, one ``(parent, tip, reach / parent radius, spur_reach)`` is appended
            per removed leaf.
        z_scale: How many pixels a step along z counts in the reach along z
            (``refine.Context.z_scale``: over the label's elongation, so that a leaf must
            reach out of its parent's blurred body).

    Returns:
        A tuple (changed, trash_paths), as the other refinement steps: whether any branch was
        removed, and the removed paths outside the junction spheres.
    """
    is_3d = radius_map.ndim == 3
    depth = edt_bg.shape[0]
    kept_tips: set = set()
    claimed_guide_tips: set = set()
    trash_paths = []
    changed = False
    while True:
        if guide is not None:
            _match_tips(graph, radius_map, guide, kept_tips, claimed_guide_tips,
                        match_distance, direction_length)
        edges_to_delete = []
        for node in list(graph.nodes):
            if graph.degree(node) <= 2:
                continue
            incident_edges = list(graph.edges(node, keys=True, data=True))
            radius = _parent_radius(graph, node, radius_map)
            removable = []      # (length, tip, u, v, key, reach in parent radii)
            for u, v, key, data in incident_edges:
                tip = v if u == node else u
                if graph.degree(tip) != 1 or tip in kept_tips:
                    continue
                if is_3d:
                    tip_z = graph.nodes[tip]["center"][0]
                    if (tip_z <= face_distance * radius
                            or tip_z >= depth - 1 - face_distance * radius):
                        continue
                reach = _xy_reach(graph, tip, node, data, radius_map)
                if reach >= spur_reach * radius:
                    continue
                if is_border_leaf(graph, tip, node, data, radius_map):
                    continue
                if (is_3d and _near_z_face(graph.nodes[tip]["center"], radius_map)
                        and _z_reach(graph, tip, node, data, radius_map, z_scale)
                        >= spur_reach * radius):
                    continue
                removable.append((data["length"], tip, u, v, key, reach / radius))
            if not removable:
                continue
            n_other_edges = len(incident_edges) - len(removable)
            # spare the longest leaves so that the node keeps two edges
            removable.sort(key=lambda leaf: -leaf[0])
            edges_to_delete += removable[max(0, 2 - n_other_edges):]
        if not edges_to_delete:
            break
        for _, tip, u, v, key, relative_reach in edges_to_delete:
            if graph.has_edge(u, v, key):
                if report is not None:
                    report.append((u if tip == v else v, tip, relative_reach, spur_reach))
                trash_path = _extract_trash_path(graph, u, v, key, edt_bg)
                if len(trash_path):
                    trash_paths.append(trash_path)
                graph.remove_edge(u, v, key)
                if tip in graph and graph.degree(tip) == 0:
                    graph.remove_node(tip)
                changed = True
        remove_degree_two_nodes(graph, keep_rings=keep_rings)
    return changed, trash_paths


def _leaf_radius(points: np.ndarray, radius_map: np.ndarray) -> float:
    """Mean in-plane radius along a leaf branch (its own vessel), at least 1."""
    radii = radius_map[tuple(points.astype(int).T)]
    radii = radii[radii > 0]
    return max(float(radii.mean()), 1.0) if len(radii) else 1.0


def _column_run(mask_column: np.ndarray, z: int) -> tuple[int, int]:
    """First and last z of the run of foreground voxels along z that contains ``z``."""
    bottom = z
    while bottom > 0 and mask_column[bottom - 1]:
        bottom -= 1
    top = z
    while top < len(mask_column) - 1 and mask_column[top + 1]:
        top += 1
    return bottom, top


# The end cap of a leaf (``_off_axis_tail``): its points within CAP_RADII leaf radii of the tip
# in XY, in columns whose label run is at most CAP_HEIGHT body half-heights (elongation x leaf
# radius) + 1 voxel; a point of the cap is off the axis if it lies more than AXIS_TOLERANCE
# pixels from the middle of its column's run (half a pixel: the middle of a run of even length)
CAP_RADII = 1.5
CAP_HEIGHT = 1.5
AXIS_TOLERANCE = 0.5


def _off_axis_tail(points: np.ndarray, radius_map: np.ndarray, radius: float,
                   z_scale: float = 1.0, elongation: float = 1.0) -> int:
    """Number of points at the end of a leaf branch (points from the parent center to the
    tip) that climb off the vessel axis along z on the vessel's end cap.

    The axis of a vessel lying in the plane is at the middle of the label run along z of each
    column. In a label taller than wide, the end cap's medial axis is a vertical sheet, and the
    end of the skeleton climbs it (or a bump of the label surface). From the tip backwards, a
    point is counted while it lies on the end cap (within ``CAP_RADII`` leaf radii of the tip in
    XY, in a column no taller than ``CAP_HEIGHT`` body half-heights: a taller run is a vessel
    running along z, whose column middle is not its axis) and more than ``AXIS_TOLERANCE``
    pixels off the middle of its column's run. A step along z counts ``z_scale`` pixels. The
    parent center and the first path point are never counted."""
    max_half_run = CAP_HEIGHT * max(elongation, 1.0) * radius + 1
    tip_xy = points[-1, -2:]
    n_off = 0
    for point in points[:1:-1]:
        if np.linalg.norm(point[-2:] - tip_xy) > CAP_RADII * radius:
            break
        z, y, x = (int(round(value)) for value in point)
        column = radius_map[:, y, x] > 0
        if not column[z]:
            break
        bottom, top = _column_run(column, z)
        if (top - bottom) / 2 > max_half_run:
            break
        if abs(z - (bottom + top) / 2) * z_scale <= AXIS_TOLERANCE:
            break
        n_off += 1
    return n_off


def _leaf_points(graph: nx.MultiGraph, parent, tip, data: dict) -> np.ndarray:
    """Points of a leaf branch from the parent center to the tip center, without repeated
    consecutive points (after a junction merge, a path may start with its node's center)."""
    points = _points_from(graph, parent, tip, data)
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    return points[keep]


def _placed_points(points: np.ndarray, n_cut: int, radius_map: np.ndarray) -> np.ndarray:
    """The points of a leaf (parent center to tip) with its off-axis tail of ``n_cut`` points
    cut, keeping two distinct points. The tip then moves in XY, at the depth of the cut, to the
    XY of the old tip, if the straight segment lies in the mask: the end cap's medial sheet,
    which the cut tail climbed, marks where the vessel ends in XY."""
    if n_cut == 0:
        return points
    kept = points[:len(points) - min(n_cut, len(points) - 2)]
    if len(kept) < len(points):
        end = kept[-1].round().astype(np.int32)
        new_tip = np.round([end[0], *points[-1, -2:]]).astype(np.int32)
        segment = bresenham_3d(end, new_tip)
        if len(segment) > 1 and np.all(radius_map[tuple(segment.T)] > 0):
            kept = np.vstack([kept[:-1], segment])
    return kept


def place_leaf_tips(graph: nx.MultiGraph, radius_map: np.ndarray, guide: ProjectionGuide,
                    match_distance: float = 3.0, direction_length: float = 3.0,
                    z_scale: float = 1.0, elongation: float = 1.0) -> None:
    """Places the tips of the leaf branches of a 3D graph where the vessel ends (in place).

    In labels taller than wide, the end cap of a vessel is a tall half-ellipsoid whose medial
    axis is a vertical sheet. The thinning ends the skeleton somewhere on it: the tip stops
    short of the vessel end in XY, or dives along z to the top or bottom of the label (more so
    with a bump on the label surface near the end). The projected label has round end caps,
    and the tips of its graph (the ``guide``) are where the vessels end in XY. For every leaf:

    1. The points of its end cap that lie off the vessel axis along z (the middle of the label
       run along z of their column, ``_off_axis_tail``) are cut: the tip moves back onto the
       axis. The tip then moves in XY, at that depth, to where the cut tail ended
       (``_placed_points``): the cap's medial sheet marks the vessel end in XY.
    2. If a guide tip matches it (within ``match_distance`` leaf radii in XY of the new tip,
       ahead of it and pointing the same way, nearest first, one leaf per guide tip), the
       tip moves to the guide tip, at the depth of the new tip, along the straight segment,
       if the segment lies in the mask.

    Distances are in units of the mean in-plane radius along the leaf. Only tips move: the
    topology is not changed.

    Args:
        graph: Graph to modify in place.
        radius_map: ``label_geometry.vessel_radius_map`` of the binary image.
        guide: ``projection_guide`` of the binary image.
        match_distance: Largest XY distance between a tip and its guide tip, in leaf radii.
        direction_length: Length of the branch end used for its direction, in leaf radii.
        z_scale: How many pixels a step along z counts in the distance of a point to the
            axis (``refine.Context.z_step_pixels``: the slice spacing over the pixel size).
        elongation: How many times taller than wide the label is
            (``refine.Context.elongation``): the height of the end cap of a vessel lying in
            the plane.
    """
    leaves = []         # (tip, parent, key, points cut at the z tail, radius, n points cut)
    for tip in [node for node in graph.nodes if graph.degree(node) == 1]:
        ((u, v, key, data),) = graph.edges(tip, keys=True, data=True)
        parent = v if u == tip else u
        points = _leaf_points(graph, parent, tip, data)
        radius = _leaf_radius(points, radius_map)
        n_cut = _off_axis_tail(points, radius_map, radius, z_scale, elongation)
        leaves.append((tip, parent, key, _placed_points(points, n_cut, radius_map), radius, n_cut))

    candidates = []     # (distance, leaf index, guide index)
    for i, (_, _, _, points, radius, _) in enumerate(leaves):
        tip_xy = points[-1, -2:]
        back = max(len(points) - 1 - round(direction_length * radius), 0)
        direction = tip_xy - points[back, -2:]
        for j, (guide_xy, guide_direction) in enumerate(
                zip(guide.tip_positions, guide.tip_directions, strict=True)):
            offset = guide_xy - tip_xy
            distance = float(np.linalg.norm(offset))
            if (distance <= match_distance * radius and direction @ guide_direction >= 0
                    and offset @ direction >= 0):
                candidates.append((distance, i, j))
    targets: dict[int, np.ndarray] = {}
    claimed: set = set()
    for _, i, j in sorted(candidates):
        if i not in targets and j not in claimed:
            targets[i] = guide.tip_positions[j]
            claimed.add(j)

    for i, (tip, parent, key, _, _, n_cut) in enumerate(leaves):
        if n_cut == 0 and i not in targets:
            continue
        # from the current path: when both ends of an edge are leaves, the other end may have
        # changed already, and the two cuts must leave at least two distinct points
        current = _leaf_points(graph, parent, tip, graph[tip][parent][key])
        if len(current) < 2:
            continue   # tip on the parent center: nothing to cut
        points = _placed_points(current, n_cut, radius_map)
        if i in targets:
            end = points[-1].round().astype(np.int32)
            new_tip = np.round([end[0], *targets[i]]).astype(np.int32)
            segment = bresenham_3d(end, new_tip)
            if np.all(radius_map[tuple(segment.T)] > 0):
                points = np.vstack([points[:-1], segment])
        _set_leaf_path(graph, tip, parent, key, points)


def _set_leaf_path(graph: nx.MultiGraph, tip, parent, key, points: np.ndarray) -> None:
    """Sets the tip center and the path of a leaf branch from its points (parent center to
    tip center); paths are stored from the node of smaller index to the larger one."""
    points = np.round(points).astype(np.int32)
    data = graph[tip][parent][key]
    path = points[1:-1]
    if tip < parent:
        path = path[::-1]
    graph.nodes[tip]["center"] = points[-1]
    data["path"] = np.ascontiguousarray(path)
    data["length"] = float(compute_arc_length(data["path"], tip, parent, graph))
