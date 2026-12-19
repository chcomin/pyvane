"""The refinement step ``PlaceLeafTips``."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.graph.paths import arc_length, bresenham_3d, index_back_along, without_retracing
from pyvane.label_geometry import inside_junction, junction_radius
from pyvane.refinement.base import Decision
from pyvane.refinement.projection import ProjectionGuide, cached_projection_guide, points_from
from pyvane.refinement.spurs import MIN_REACH


@dataclass(frozen=True)
class PlaceLeafTips:
    """Moves the free ends of the vessels of a 3D graph to where the vessels end in the label.

    In a label made taller than wide by the microscope's blur along z, the end of a vessel is a
    tall half-ellipsoid whose medial axis is a vertical sheet. Thinning ends the skeleton somewhere
    on that sheet: its tip stops short of the vessel's end within the plane, or climbs or dives
    along z to the top or bottom of the label, all the more when a bump of the label's surface lies
    near the end. The projection of the label along z has round ends, so the tips of its graph (the
    projection guide, ``pyvane.refinement.projection``) show where the vessels end within the plane.

    For every leaf branch, the step first cuts its last points that lie more than one radius of the
    branch off the vessel's axis along z, taken as the middle of the label's extent along z in each
    column, which brings the tip back onto the axis. Then, if a tip of the guide matches the leaf,
    the tip is moved within the plane to that guide tip, along a straight segment that must lie in
    the label. A leaf that the cut leaves with nothing outside its parent's junction region, and
    that no guide tip extends, is removed: it was a spur along z that the pruning kept. Otherwise
    only the tips move. The step works in 3D only.

    Args:
        guide_min_reach: The ``PruneSpurs`` smallest reach used to prune the graph of the
            projection. None uses the ``min_reach`` of the refiner's own ``PruneSpurs`` step.
    """

    guide_min_reach: float | None = None
    name: str = field(default="PlaceLeafTips", init=False, repr=False)
    supported_ndims: tuple = field(default=(3,), init=False, repr=False)

    def prepare(self, graph, context):
        min_reach = self.guide_min_reach
        if min_reach is None:
            min_reach = context.extras.get("spur_min_reach", MIN_REACH)
        context.extras[("tips_guide", id(self))] = cached_projection_guide(context, min_reach)

    def __call__(self, graph, context):
        guide = context.extras[("tips_guide", id(self))]
        moves, removed = _place_leaf_tips(graph, context.radius_map, guide,
                                          elongation=context.elongation)
        decisions = [Decision(self.name, "move_leaf_tip", (tip,), np.vstack([old, new]))
                     for tip, old, new in moves]
        decisions += [Decision(self.name, "remove_leaf", (tip,), points) for tip, points in removed]
        if removed:
            before = set(graph.nodes)
            merge_degree_two_nodes(graph, keep_rings=context.keep_rings)
            decisions += [Decision(self.name, "merge_degree_two", (n,), np.zeros((0, 3)))
                          for n in sorted(before - set(graph.nodes))]
        return decisions


def _leaf_radius(points: np.ndarray, radius_map: np.ndarray) -> float:
    """The mean in-plane radius along a leaf branch, that is, of the branch's own vessel; at least
    1.
    """
    radii = radius_map[tuple(points.astype(int).T)]
    radii = radii[radii > 0]
    return max(float(radii.mean()), 1.0) if len(radii) else 1.0


def _column_center(mask_column: np.ndarray, z: int) -> float:
    """The middle of the run of label voxels along z that contains ``z``, in the column
    ``mask_column``.
    """
    bottom = z
    while bottom > 0 and mask_column[bottom - 1]:
        bottom -= 1
    top = z
    while top < len(mask_column) - 1 and mask_column[top + 1]:
        top += 1
    return (bottom + top) / 2


def _off_axis_tail(points: np.ndarray, radius_map: np.ndarray, radius: float) -> int:
    """The number of points at the end of a leaf branch that lie more than ``radius`` off the
    vessel's axis along z (the axis of a column is the middle of the label's run along z there). The
    points go from the parent's center to the tip; the parent's center and the first path point are
    never counted.
    """
    n_off = 0
    for point in points[:1:-1]:
        z, y, x = (int(round(value)) for value in point)
        column = radius_map[:, y, x] > 0
        if not column[z] or abs(z - _column_center(column, z)) <= radius:
            break
        n_off += 1
    return n_off


def _leaf_points(graph: nx.MultiGraph, parent, tip, data: dict) -> np.ndarray:
    """The points of a leaf branch from the parent's center to the tip's center, without consecutive
    repeated points (after junctions are merged, a path can start with its node's center).
    """
    points = points_from(graph, parent, tip, data)
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    return points[keep]


def _place_leaf_tips(graph: nx.MultiGraph, radius_map: np.ndarray, guide: ProjectionGuide,
                    match_distance: float = 3.0, direction_length: float = 3.0,
                    elongation: float = 1.0) -> tuple[list, list]:
    """Moves the tips of the leaf branches of a 3D graph, in place (the method of ``PlaceLeafTips``).

    For every leaf: (1) the points of its end that lie more than one leaf radius off the vessel's
    axis along z (``_off_axis_tail``) are cut; (2) if a guide tip lies within ``match_distance``
    leaf radii of the new tip within the plane, ahead of it and with its branch pointing the same
    way, the tip is moved to that guide tip, at the depth of the new tip, provided the straight
    segment between them lies in the label. Guide tips are matched nearest first, each to one leaf.
    All distances are in units of the mean in-plane radius along the leaf.

    Args:
        graph: The graph, changed in place.
        radius_map: The vessel radius map of the label (``label_geometry.vessel_radius_map``).
        guide: The projection guide of the label (``projection_guide``).
        match_distance: The largest in-plane distance between a tip and its guide tip, in leaf
            radii.
        direction_length: The length of the end of a branch used for its direction, in leaf radii.

        elongation: The label's elongation, for the junction regions.

    Returns:
        The tips moved, each as (tip, old center, new center), and the leaves removed, each as
        (tip, its points from the parent's center): a leaf whose cut leaves nothing outside its
        parent's junction region and that no guide tip extends was a spur along z.
    """
    leaves = []         # (tip, parent, key, points cut at the z tail, radius, n points cut)
    for tip in [node for node in graph.nodes if graph.degree(node) == 1]:
        ((u, v, key, data),) = graph.edges(tip, keys=True, data=True)
        parent = v if u == tip else u
        points = _leaf_points(graph, parent, tip, data)
        radius = _leaf_radius(points, radius_map)
        n_cut = _off_axis_tail(points, radius_map, radius)
        leaves.append((tip, parent, key, points[:len(points) - n_cut], radius, n_cut))

    candidates = []     # (distance, leaf index, guide index)
    for i, (_, _, _, points, radius, _) in enumerate(leaves):
        tip_xy = points[-1, -2:]
        back = index_back_along(points, direction_length * radius)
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

    moves, removed = [], []
    for i, (tip, parent, key, _, _, n_cut) in enumerate(leaves):
        if n_cut == 0 and i not in targets:
            continue
        # from the current path: when both ends of an edge are leaves, the other end may have
        # changed already, and the two cuts must leave at least two distinct points
        current = _leaf_points(graph, parent, tip, graph[tip][parent][key])
        if len(current) < 2:
            continue   # tip on the parent center: nothing to cut
        points = current[:len(current) - min(n_cut, len(current) - 2)]
        if i in targets:
            end = points[-1].round().astype(np.int32)
            new_tip = np.round([end[0], *targets[i]]).astype(np.int32)
            segment = bresenham_3d(end, new_tip)
            if np.all(radius_map[tuple(segment.T)] > 0):
                points = np.vstack([points[:-1], segment])
        elif n_cut and graph.degree(parent) >= 3 and _inside_parent_junction(
                graph, parent, points[1:], radius_map, elongation):
            removed.append((tip, current.copy()))
            graph.remove_node(tip)
            continue
        old_center = np.asarray(graph.nodes[tip]["center"], np.int32).copy()
        # the segment to a guide tip can run back over the end of the path
        points = without_retracing(np.round(points).astype(np.int32))
        _set_leaf_path(graph, tip, parent, key, points)
        if not np.array_equal(graph.nodes[tip]["center"], old_center):
            moves.append((tip, old_center, np.asarray(graph.nodes[tip]["center"], np.int32)))
    return moves, removed


def _inside_parent_junction(graph: nx.MultiGraph, parent, points: np.ndarray,
                            radius_map: np.ndarray, elongation: float) -> bool:
    """Whether all the points lie in the junction region of the parent node
    (``label_geometry.inside_junction``).
    """
    radius = junction_radius(graph, parent, radius_map)
    return bool(inside_junction(points, graph.nodes[parent]["center"], radius, elongation).all())


def _set_leaf_path(graph: nx.MultiGraph, tip, parent, key, points: np.ndarray) -> None:
    """Sets the center of the tip and the path of a leaf branch from its points, which go from the
    parent's center to the tip's center; the path is stored from the node of smaller index.
    """
    points = np.round(points).astype(np.int32)
    data = graph[tip][parent][key]
    path = points[1:-1]
    if tip < parent:
        path = path[::-1]
    graph.nodes[tip]["center"] = points[-1]
    data["skeleton_path"] = np.ascontiguousarray(path)
    data["skeleton_length_vox"] = float(arc_length(graph, data["skeleton_path"], tip, parent))
