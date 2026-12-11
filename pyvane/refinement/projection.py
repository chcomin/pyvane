"""The projection guide of the 3D leaf rules: the tips of the graph of the label projected along
z, and the matching of a leaf of the 3D graph to them (``PruneSpurs``, ``PlaceLeafTips``).

Real vessel ends that point along z are short in XY, like the z-spurs of tall labels; the
projection of the label along z tells them apart: a real vessel end or branch is a tip of the
projected graph, a z-spur is not. The projected graph is pruned with the leaf rule's own
``reach``, so that a branch is judged by its reach whatever its direction.
"""

from __future__ import annotations

from typing import NamedTuple

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from pyvane.label_geometry import vessel_radius
from pyvane.refinement.base import Context


class ProjectionGuide(NamedTuple):
    """Tips of the graph of the label projected along z.

    Attributes:
        tip_positions: (n, 2) YX positions of the tips.
        tip_directions: (n, 2) unit YX directions of the branch ends, pointing to the tips.
    """
    tip_positions: np.ndarray
    tip_directions: np.ndarray


def points_from(graph: nx.MultiGraph, start, end, data: dict) -> np.ndarray:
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
    points = points_from(graph, parent, tip, data)
    tip_position = points[-1, -2:]
    back_index = max(len(points) - 1 - round(direction_length), 0)
    direction = tip_position - points[back_index, -2:]
    norm = np.linalg.norm(direction)
    return tip_position, (direction / norm if norm else direction)


def projection_guide(bin_img: np.ndarray, reach: float = 1.0,
                     direction_length: float = 3.0) -> ProjectionGuide:
    """Tips of the graph of the label projected along z (a pixel is foreground if any voxel
    of its column is).

    The projection is thinned with scikit-image and refined with the steps of the 2D
    refinement and the knob values pyvane had before the defaults per dimension: leaves
    pruned with ``reach``, junctions collapsed at 1.5, tunnels merged at 3, then the border
    marked.

    Args:
        bin_img: 3D binary image (z, y, x).
        reach: The ``PruneSpurs`` reach of the projected graph, in parent radii.
        direction_length: Length of the branch end used for its direction, in units of the
            radius of the projected label at the branch's parent node.
    """
    # Imported here: the refiner imports the steps, which import this module
    from pyvane.graph.build import build
    from pyvane.refinement.border import MarkBorder
    from pyvane.refinement.contacts import RemoveContacts
    from pyvane.refinement.degree_two import MergeDegreeTwo
    from pyvane.refinement.junctions import CollapseJunctions
    from pyvane.refinement.refiner import Refiner
    from pyvane.refinement.spurs import PruneSpurs
    from pyvane.refinement.tunnels import MergeTunnels
    from pyvane.skeletonization import skeletonize

    projection = np.asarray(bin_img, bool).any(axis=0)
    skeleton_2d = skeletonize(projection, method="skimage")
    edt_2d = distance_transform_edt(projection)
    refiner = Refiner(steps=(MergeDegreeTwo(), RemoveContacts(), PruneSpurs(reach=reach),
                             CollapseJunctions(reach=1.5), MergeTunnels(width=3.0)),
                      then=(MarkBorder(),), record=False)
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
        points = points_from(graph, parent, other, data)[1:-1]
        distances = np.linalg.norm(points - center, axis=1)
        in_window = ((distances > junction_radius)
                     & (distances <= (1 + PARENT_WINDOW) * junction_radius))
        vessel_points.append(points[in_window])
    if not vessel_points:
        return np.zeros((0, len(center)))
    return np.vstack(vessel_points)


def mean_parent_radius(graph: nx.MultiGraph, parent, radius_map: np.ndarray) -> float:
    """Distance unit of a leaf branch: the mean in-plane radius along its parent vessel
    (``parent_vessel``), or the in-plane radius at the junction center if the junction has no
    parent vessel (only leaves and self-loops). The radius at the junction node is not the
    vessel radius: the node lies off the vessel axis, inside the junction region."""
    vessel_points = parent_vessel(graph, parent, radius_map)
    radii = radius_map[tuple(vessel_points.astype(int).T)]
    radii = radii[radii > 0]
    if len(radii):
        return max(float(radii.mean()), 1.0)
    return vessel_radius(radius_map, graph.nodes[parent]["center"])


def junction_leaves(graph: nx.MultiGraph) -> list[tuple]:
    """(tip, parent, edge data) of the leaf branches attached to a node of degree >= 3."""
    leaves = []
    for u, v, data in graph.edges(data=True):
        degree_u, degree_v = graph.degree(u), graph.degree(v)
        if min(degree_u, degree_v) == 1 and max(degree_u, degree_v) >= 3:
            leaves.append((u, v, data) if degree_u == 1 else (v, u, data))
    return leaves


def match_tips(graph: nx.MultiGraph, radius_map: np.ndarray, guide: ProjectionGuide,
                kept_tips: set, claimed_guide_tips: set, match_distance: float,
                direction_length: float) -> None:
    """Matches the leaf branches not kept yet to the guide tips not claimed yet, greedily,
    nearest first. A pair needs the two branch ends to point the same way in XY (non-negative
    cosine). Distances are in units of the leaf's parent radius. Updates ``kept_tips`` (3D tip
    nodes) and ``claimed_guide_tips`` (guide indices)."""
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


def guide_for(ctx: Context, reach: float):
    """The projection guide of the label pruned with ``reach`` (3D), built once per reach."""
    key = ("guide", reach)
    if key not in ctx.extras:
        ctx.extras[key] = projection_guide(ctx.label, reach=reach)
    return ctx.extras[key]
