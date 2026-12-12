"""The projection guide, which the 3D steps ``PruneSpurs`` and ``PlaceLeafTips`` use to tell real
vessel ends from spurs grown along z, and the matching of leaf branches to it.
"""

from __future__ import annotations

from typing import NamedTuple

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from pyvane.graph.paths import index_back_along
from pyvane.label_geometry import vessel_radius
from pyvane.refinement.base import Context


class ProjectionGuide(NamedTuple):
    """The tips of the graph of the label projected along z.

    Projecting a 3D label along z (a voxel of the projection is label if any voxel of its column
    is) removes the vertical extent that the microscope's blur gives to each vessel, so the spurs
    that thinning grows towards the top and bottom of tall labels do not appear in the projection's
    graph, while real vessel ends do, including those that point along z. A leaf of the 3D graph
    whose tip matches a tip of this guide is therefore a real vessel end.

    Attributes:
        tip_positions: The (y, x) positions of the tips, an (n, 2) array.
        tip_directions: For each tip, the unit (y, x) direction of the end of its branch, pointing
            to the tip.
    """
    tip_positions: np.ndarray
    tip_directions: np.ndarray


def points_from(graph: nx.MultiGraph, start, end, data: dict) -> np.ndarray:
    """The points of an edge from the center of node ``start`` to the center of node ``end``, both
    centers included. Paths are stored from the node of smaller index, so the path is reversed when
    ``end`` is the smaller one.
    """
    n_dims = len(graph.nodes[start]["center"])
    path = np.asarray(data["skeleton_path"], float).reshape(-1, n_dims)
    if end < start:
        path = path[::-1]
    return np.vstack([graph.nodes[start]["center"], path, graph.nodes[end]["center"]]).astype(float)


def _branch_end(graph: nx.MultiGraph, tip, parent, data: dict,
                direction_length: float) -> tuple[np.ndarray, np.ndarray]:
    """The (y, x) position of a branch's tip, and the unit (y, x) direction of the branch's last
    ``direction_length`` voxels of length (``index_back_along``), pointing to the tip.
    """
    points = points_from(graph, parent, tip, data)
    tip_position = points[-1, -2:]
    back_index = index_back_along(points, direction_length)
    direction = tip_position - points[back_index, -2:]
    norm = np.linalg.norm(direction)
    return tip_position, (direction / norm if norm else direction)


def projection_guide(label: np.ndarray, min_reach: float = 1.0,
                     direction_length: float = 3.0) -> ProjectionGuide:
    """The projection guide of a 3D label (``ProjectionGuide``).

    The projection is thinned with scikit-image's method and its graph refined with the 2D steps and
    the settings pyvane used before it had settings per dimension: spurs pruned with ``min_reach``,
    junctions collapsed at 1.5, holes merged at a width of 3, and the image's sides marked. The
    guide holds the tips of that graph.

    Args:
        label: The 3D binary label, indexed (z, y, x).
        min_reach: The ``PruneSpurs`` smallest reach used on the projected graph, in parent radii.
        direction_length: The length of the end of a branch used for its direction, in radii of
            the projected label at the branch's junction.
    """
    # Imported here: the refiner imports the steps, which import this module
    from pyvane.graph.build import build
    from pyvane.refinement.border import MarkBorder
    from pyvane.refinement.contacts import RemoveContacts
    from pyvane.refinement.degree_two import MergeDegreeTwo
    from pyvane.refinement.hole_loops import MergeHoleLoops
    from pyvane.refinement.junctions import CollapseJunctions
    from pyvane.refinement.refiner import Refiner
    from pyvane.refinement.spurs import PruneSpurs
    from pyvane.skeletonization import skeletonize

    projection = np.asarray(label, bool).any(axis=0)
    skeleton_2d = skeletonize(projection, method="skimage")
    edt_2d = distance_transform_edt(projection)
    refiner = Refiner(repeated_steps=(MergeDegreeTwo(), RemoveContacts(),
                                      PruneSpurs(min_reach=min_reach),
                                      CollapseJunctions(max_bridge_length=1.5),
                                      MergeHoleLoops(max_separation=3.0)),
                      final_steps=(MarkBorder(),), record_decisions=False)
    graph_2d = refiner.run(build(skeleton_2d), projection).graph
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


# Length of the parent vessel around a junction that gives its centerline and radius, beyond
# the junction sphere, in junction radii
PARENT_WINDOW = 3.0


def parent_vessel(graph: nx.MultiGraph, parent, radius_map: np.ndarray) -> np.ndarray:
    """The centerline points of the parent vessel of the leaf branches of a junction: the points of
    the junction's edges that are neither leaves nor loops, within ``PARENT_WINDOW`` junction radii
    beyond the junction. Empty when the junction has no such edge.
    """
    center = np.asarray(graph.nodes[parent]["center"], float)
    junction_radius = vessel_radius(radius_map, center)
    vessel_points = []
    for u, v, data in graph.edges(parent, data=True):
        other = v if u == parent else u
        if other == parent or graph.degree(other) == 1:
            continue
        points = points_from(graph, parent, other, data)[1:-1]
        distances = np.linalg.norm(points - center, axis=1)
        in_window = ((distances > junction_radius)
                     & (distances <= (1 + PARENT_WINDOW) * junction_radius))
        vessel_points.append(points[in_window])
    if not vessel_points:
        return np.zeros((0, len(center)))
    return np.vstack(vessel_points)


def mean_parent_radius(graph: nx.MultiGraph, parent, radius_map: np.ndarray) -> float:
    """The unit of distance for the leaf branches of a junction: the mean in-plane radius along the
    parent vessel (``parent_vessel``), or the radius at the junction's center when the junction has
    no parent vessel. The radius at the junction node itself is not used because the node lies off
    the vessel's axis, inside the wider region where the vessels meet.
    """
    vessel_points = parent_vessel(graph, parent, radius_map)
    radii = radius_map[tuple(vessel_points.astype(int).T)]
    radii = radii[radii > 0]
    if len(radii):
        return max(float(radii.mean()), 1.0)
    return vessel_radius(radius_map, graph.nodes[parent]["center"])


def junction_leaves(graph: nx.MultiGraph) -> list[tuple]:
    """The leaf branches attached to a node of degree three or more, as (tip, parent, edge data)."""
    leaves = []
    for u, v, data in graph.edges(data=True):
        degree_u, degree_v = graph.degree(u), graph.degree(v)
        if min(degree_u, degree_v) == 1 and max(degree_u, degree_v) >= 3:
            leaves.append((u, v, data) if degree_u == 1 else (v, u, data))
    return leaves


def match_tips(graph: nx.MultiGraph, radius_map: np.ndarray, guide: ProjectionGuide,
                kept_tips: set, claimed_guide_tips: set, match_distance: float,
                direction_length: float) -> None:
    """Matches the leaf branches not yet kept to the guide tips not yet claimed, greedily, nearest
    pair first.

    A leaf and a guide tip are paired when the tips lie within ``match_distance`` radii of the
    leaf's parent vessel of each other in the plane, and the two branch ends point the same way (the
    cosine of the angle between them is not negative). The paired leaves are added to ``kept_tips``
    (as tip nodes) and the paired guide tips to ``claimed_guide_tips`` (as indices), both changed in
    place.
    """
    leaves = [leaf for leaf in junction_leaves(graph) if leaf[0] not in kept_tips]
    if not leaves or not len(guide.tip_positions):
        return
    radii = np.array([mean_parent_radius(graph, parent, radius_map) for _, parent, _ in leaves])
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


def cached_projection_guide(context: Context, min_reach: float):
    """The projection guide of the context's label with the given ``min_reach``, computed once per
    value and kept in ``context.extras``.
    """
    key = ("guide", min_reach)
    if key not in context.extras:
        context.extras[key] = projection_guide(context.label, min_reach=min_reach)
    return context.extras[key]
