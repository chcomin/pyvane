"""``PruneSpurs``: spurious leaf branches removed, guided in 3D by the graph of the label
projected along z.

A leaf branch is removed when it reaches less than ``reach`` parent radii out of its parent
vessel in the image plane (in 3D, in XY). The reach is measured from the centerline of the
parent vessel, not from the junction node: the node is the junction voxel nearest the mean of
the junction's skeleton voxels, pulled off the vessel axis into the branch. For the same reason
the parent radius is the mean radius along that centerline, not the radius at the node, which
depends on where the node falls. Higher ``reach``: more spurs and more short real branches
removed.

In 3D, with a low axial resolution (widefield or confocal 10x), vessels in the label are several
times taller than wide. The skeleton of such a cross-section grows short branches towards the
top and bottom of the vessel (z-spurs). Their 3D lengths overlap those of real branches, but
their reach in XY is small. So, in 3D, a leaf branch is also kept if a tip of the projected
graph matches it (``pyvane.refinement.projection``). A leaf whose tip lies on the top or bottom
face of the stack gets no exemption: on real stacks such leaves were mostly the spurs of vessels
lying near the face (vasynth E052). Leaves whose mask reaches an XY face and whose end points to
it are not removed (``pyvane.refinement.border``). In 2D only the reach rule applies.

Every distance is relative to the vessel size: the unit of a leaf branch is the radius of its
parent vessel (``label_geometry.vessel_radius_map``, in-plane in 3D). The default was chosen on
synthetic stacks with ground truth (widefield 10x and 20x, confocal 10x).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.label_geometry import vessel_radius
from pyvane.refinement.base import _pair, _recorded, removed_path
from pyvane.refinement.border import is_border_leaf
from pyvane.refinement.projection import (
    ProjectionGuide,
    guide_for,
    match_tips,
    mean_parent_radius,
    parent_vessel,
    points_from,
)

# pyvane 2's default reach, chosen on synthetic stacks with ground truth (the default refiners
# set their own reach per dimension; see refinement.default)
SPUR_REACH = 2.5


@dataclass(frozen=True)
class PruneSpurs:
    """Removes leaf branches that reach less than ``reach`` parent radii out of their parent
    vessel in the image plane (``_prune_leaves``). In 3D, a leaf matched by a tip of the
    label's projection along z (pruned with the same reach) is kept. Higher ``reach``: fewer spurs, more short real branches lost."""

    reach: float = SPUR_REACH
    name: str = field(default="PruneSpurs", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        if ctx.ndim == 3:
            guide_for(ctx, self.reach)

    def __call__(self, graph, ctx):
        guide = ctx.extras.get(("guide", self.reach)) if ctx.ndim == 3 else None

        measured = {}

        def run():
            report = []
            changed, removed = _prune_leaves(graph, ctx.edt_bg, ctx.radius_map, guide, spur_reach=self.reach,
                                          keep_rings=ctx.keep_rings, report=report)
            ctx.removed_paths.extend(removed)
            for parent, tip, value, threshold in report:
                measured[(tip,)] = measured[_pair(parent, tip)] = (value, threshold)
            return changed
        return _recorded(self.name, graph, run, "remove_leaf", "remove_edge", measured,
                         unmeasured=("merge_degree_two", "merge_edge"))


def _xy_reach(graph: nx.MultiGraph, tip, parent, data: dict, radius_map: np.ndarray) -> float:
    """How far a leaf branch reaches out of its parent vessel in the image plane (voxels): the
    largest in-plane distance of its points to the parent centerline (``parent_vessel``),
    minus the parent radius (``mean_parent_radius``), plus the vessel radius at the tip (the bulge
    length of Drees et al. 2021, measured in the plane). Without a parent vessel (a junction
    of leaves and self-loops), the distance is taken to the junction center."""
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


def _prune_leaves(graph: nx.MultiGraph, edt_bg: np.ndarray, radius_map: np.ndarray,
                 guide: ProjectionGuide | None = None, spur_reach: float = 2.5,
                 match_distance: float = 3.0, direction_length: float = 3.0,
                 keep_rings: bool = True, report: list | None = None) -> tuple[bool, list[np.ndarray]]:
    """Removes the leaf branches that do not reach out of their parent vessel (in place).

    Distances are in units of the vessel radius at the leaf's parent junction. Repeats until
    nothing changes:
    1. (3D, with a ``guide``) Each guide tip is matched to at most one leaf branch: the one
       whose tip is the nearest in XY, within ``match_distance``, and whose end points the same
       way in XY. Matched leaves are kept for good.
    2. At every node of degree >= 3, the leaf branches that are not matched are removed if
       they reach less than ``spur_reach`` out of their parent in the image plane, except
       those that reach an XY face of the image and point to it (``border.is_border_leaf``:
       possibly vessels leaving the image). A node keeps at least two edges (the longest
       leaves are kept for that).
    3. Nodes of degree 2 are merged.
    Only leaf branches are removed.

    Args:
        graph: Graph to modify in place.
        edt_bg: Euclidean distance transform of the background, for the removed paths.
        radius_map: ``label_geometry.vessel_radius_map`` of the binary image.
        guide: ``projection_guide`` of the binary image the graph was made from (3D only);
            None for no matching (as in 2D).
        spur_reach: Leaves reaching less than this far out of their parent in the image plane
            are removed (unless matched).
        match_distance: Largest XY distance between a leaf tip and its guide tip.
        direction_length: Length of the branch end used for its direction.
        keep_rings: Passed to ``merge_degree_two_nodes``.
        report: If a list, one ``(parent, tip, reach / parent radius, spur_reach)`` is appended
            per removed leaf.

    Returns:
        A tuple (changed, removed_paths), as the other refinement steps: whether any branch was
        removed, and the removed paths outside the junction spheres.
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
                if reach >= spur_reach * radius:
                    continue
                if is_border_leaf(graph, tip, node, data, radius_map):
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
                removed = removed_path(graph, u, v, key, edt_bg)
                if len(removed):
                    removed_paths.append(removed)
                graph.remove_edge(u, v, key)
                if tip in graph and graph.degree(tip) == 0:
                    graph.remove_node(tip)
                changed = True
        merge_degree_two_nodes(graph, keep_rings=keep_rings)
    return changed, removed_paths
