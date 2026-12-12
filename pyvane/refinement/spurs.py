"""The refinement step ``PruneSpurs``."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.label_geometry import vessel_radius
from pyvane.refinement.base import _pair, _run_and_record, removed_path
from pyvane.refinement.border import is_border_leaf
from pyvane.refinement.projection import (
    ProjectionGuide,
    cached_projection_guide,
    match_tips,
    mean_parent_radius,
    parent_vessel,
    points_from,
)

# The smallest reach of a kept leaf, in parent radii: the 3D default refiner's (refinement.default)
MIN_REACH = 2.0


@dataclass(frozen=True)
class PruneSpurs:
    """Removes spurs, the short side branches that thinning grows from bumps on the surface of the
    label.

    A leaf branch (a branch with a free end) attached to a junction is removed when it reaches less
    than ``min_reach`` radii of its parent vessel out of that vessel, measured in the image plane
    (``_xy_reach``). The reach is measured from the centerline of the parent vessel rather than
    from the junction node, because the node can be pulled off the vessel's axis into the branch,
    and the parent radius is the mean radius along that centerline rather than the radius at the
    node, for the same reason. Since every distance is in radii, the same setting works at any
    voxel size. A higher ``min_reach`` removes more spurs and also more short real branches.

    In 3D stacks with a coarse axial resolution, vessels are labelled several times taller than
    wide, and their skeleton grows branches towards the top and bottom of the vessel. These z-spurs
    can be as long as real branches, but they reach little within the plane. A real vessel end
    pointing along z also reaches little within the plane; to keep it, a leaf branch is kept when
    its tip matches a tip of the graph of the label projected along z
    (``pyvane.refinement.projection``), since a real branch shows in the projection and a z-spur
    does not. The projected graph is pruned with the same ``min_reach``. A leaf whose tip lies on
    the top or bottom face of the stack gets no exemption: on real stacks such leaves were mostly
    the spurs of vessels lying near the face (vasynth log E052). Leaves that reach a side of the
    image and point to it are kept, since they may be vessels leaving the image
    (``pyvane.refinement.border``). In 2D only the reach rule applies.

    The defaults (``refinement.default``) were chosen on synthetic stacks with a known vessel graph.
    """

    min_reach: float = MIN_REACH
    name: str = field(default="PruneSpurs", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        if context.ndim == 3:
            cached_projection_guide(context, self.min_reach)

    def __call__(self, graph, context):
        guide = context.extras.get(("guide", self.min_reach)) if context.ndim == 3 else None

        measured = {}

        def run():
            report = []
            changed, removed = _prune_leaves(graph, context.radius_map, guide,
                                             min_reach=self.min_reach, keep_rings=context.keep_rings,
                                             report=report, elongation=context.elongation)
            context.removed_paths.extend(removed)
            for parent, tip, value, threshold in report:
                measured[(tip,)] = measured[_pair(parent, tip)] = (value, threshold)
            return changed
        return _run_and_record(self.name, graph, run, "remove_leaf", "remove_edge", "remove_leaf",
                               measured, unmeasured=("merge_degree_two", "merge_edge"))


def _xy_reach(graph: nx.MultiGraph, tip, parent, data: dict, radius_map: np.ndarray) -> float:
    """How far a leaf branch reaches out of its parent vessel in the image plane, in voxels.

    It is the largest in-plane distance of the branch's points to the parent's centerline
    (``parent_vessel``), minus the parent's radius (``mean_parent_radius``), plus the vessel radius
    at the tip: the bulge length of Drees et al. (2021), measured in the plane. When the junction
    has no parent vessel, because all its other edges are leaves or loops, the distance is taken to
    the junction's center.
    """
    points = points_from(graph, parent, tip, data)
    vessel_points = parent_vessel(graph, parent, radius_map)
    if len(vessel_points):
        # in-plane distance of each leaf point to the nearest point of the parent centerline
        reach = cKDTree(vessel_points[:, -2:]).query(points[:, -2:])[0].max()
    else:
        reach = np.hypot(*(points[:, -2:] - points[0, -2:]).T).max()
    parent_radius = mean_parent_radius(graph, parent, radius_map)
    tip_radius = vessel_radius(radius_map, graph.nodes[tip]["center"])
    return float(reach - parent_radius + tip_radius)


def _prune_leaves(graph: nx.MultiGraph, radius_map: np.ndarray,
                  guide: ProjectionGuide | None = None, min_reach: float = MIN_REACH,
                  match_distance: float = 3.0, direction_length: float = 3.0,
                  keep_rings: bool = True, report: list | None = None,
                  elongation: float = 1.0) -> tuple[bool, list[np.ndarray]]:
    """Removes, in place, the leaf branches that do not reach out of their parent vessel (the method
    of ``PruneSpurs``).

    The removal is repeated until nothing changes. In 3D, with a ``guide``, each tip of the guide is
    first matched to at most one leaf: the one whose tip is nearest in the plane, within
    ``match_distance`` parent radii, and whose end points the same way; matched leaves are kept for
    good. Then, at every node of degree three or more, the unmatched leaves that reach less than
    ``min_reach`` parent radii are removed, except those that reach a side of the image and point
    to it (``border.is_border_leaf``). A node always keeps at least two edges, the longest leaves
    being kept for that. Finally, nodes left with two edges are merged.

    Args:
        graph: The graph, changed in place.
        radius_map: The vessel radius map of the label (``label_geometry.vessel_radius_map``).
        guide: The projection guide of the label (``projection_guide``), in 3D; None for no
            matching, as in 2D.
        min_reach: The reach, in parent radii, below which an unmatched leaf is removed.
        match_distance: The largest in-plane distance between a leaf tip and a guide tip, in parent
            radii.
        direction_length: The length of the end of a branch used for its direction, in parent radii.
        keep_rings: Whether isolated loops are kept when nodes of degree two are merged.
        report: If a list, ``(parent, tip, reach / parent radius, min_reach)`` is appended to it for
            every removed leaf.
        elongation: The label's elongation, for the junction regions trimmed off the removed paths
            (``base.removed_path``).

    Returns:
        Whether any branch was removed, and the paths of the removed branches outside the
        junctions.
    """
    kept_tips: set = set()
    claimed_guide_tips: set = set()
    removed_paths = []
    changed = False
    while True:
        if guide is not None:
            match_tips(graph, radius_map, guide, kept_tips, claimed_guide_tips,
                        match_distance, direction_length)
        edges_to_delete = []
        for node in list(graph.nodes):
            if graph.degree(node) <= 2:
                continue
            incident_edges = list(graph.edges(node, keys=True, data=True))
            radius = mean_parent_radius(graph, node, radius_map)
            removable = []      # (length, tip, u, v, key, reach in parent radii)
            for u, v, key, data in incident_edges:
                tip = v if u == node else u
                if graph.degree(tip) != 1 or tip in kept_tips:
                    continue
                reach = _xy_reach(graph, tip, node, data, radius_map)
                if reach >= min_reach * radius:
                    continue
                if is_border_leaf(graph, tip, node, data, radius_map):
                    continue
                removable.append((data["skeleton_length_vox"], tip, u, v, key, reach / radius))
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
                    report.append((u if tip == v else v, tip, relative_reach, min_reach))
                removed = removed_path(graph, u, v, key, radius_map, elongation)
                if len(removed):
                    removed_paths.append(removed)
                graph.remove_edge(u, v, key)
                if tip in graph and graph.degree(tip) == 0:
                    graph.remove_node(tip)
                changed = True
        merge_degree_two_nodes(graph, keep_rings=keep_rings)
    return changed, removed_paths
