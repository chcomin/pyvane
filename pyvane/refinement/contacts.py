"""The refinement step ``RemoveContacts``."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from pyvane.graph.paths import arc_length
from pyvane.label_geometry import junction_trims, vessel_radius
from pyvane.refinement.base import _pair, _run_and_record, removed_path


@dataclass(frozen=True)
class RemoveContacts:
    """Removes thin, short bridges between two vessels.

    Where two vessels touch or nearly touch in the image, the label joins them through a narrow
    neck, and the skeleton joins them by a short edge between two junctions. Such an edge is removed
    when its smallest radius is below 0.7 times the radius of the smaller of its two junctions and
    its length outside the two junctions is below one radius of that junction: a real vessel
    connecting two others is longer, or not thinner than them. Lengths along z are counted as set by
    ``Refiner.z_length_scaling``. The step has no setting.
    """

    name: str = field(default="RemoveContacts", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        measured = {}

        def run():
            report = []
            changed, removed = _remove_contacts(graph, context.radius_map, z_scale=context.z_scale,
                                                elongation=context.elongation, report=report)
            context.removed_paths.extend(removed)
            measured.update({_pair(u, v): (value, threshold) for u, v, value, threshold in report})
            return changed
        return _run_and_record(self.name, graph, run, "remove_isolated_node", "remove_contact",
                               "remove_contact", measured)


def _remove_contacts(
        graph: nx.MultiGraph,
        radius_map: np.ndarray,
        radius_ratio_threshold: float = 0.7,
        length_ratio_threshold: float = 1.0,
        z_scale: float = 1.0,
        elongation: float = 1.0,
        report: list | None = None,
        ) -> tuple[bool, list[np.ndarray]]:
    """Removes thin, short H-bridge edges that spuriously connect two thicker vessels.

    An edge between two junctions is removed when its minimum radius outside the two junction
    regions (``label_geometry.junction_trims``) is below ``radius_ratio_threshold`` times the
    smaller junction radius and its exposed length (its length minus the two junction radii) is
    below ``length_ratio_threshold`` times the smaller junction radius. Long capillary connections
    are preserved.

    Edges that share both nodes with another edge (the two paths around a hole in the label,
    or a real loop) are left to ``_merge_hole_loops``: both can look thin and short, and removing
    both would cut the vessel. The candidates are removed one at a time, each only while its
    two nodes are still junctions.

    Args:
        graph: The graph to modify in-place.
        radius_map: Vessel radius map (``label_geometry.vessel_radius_map``).
        radius_ratio_threshold: Fraction of the smaller junction radius below which the
            bridge minimum radius is considered thin.
        length_ratio_threshold: Largest exposed length of a removed bridge, in units of the
            smaller junction radius.
        z_scale: How many in-plane voxels a step along z counts in the bridge length (3D;
            ``Context.z_scale``: one over the label's elongation).
        elongation: The label's elongation, for the junction regions.
        report: If a list, one ``(u, v, bridge min radius / smaller junction radius,
            radius_ratio_threshold)`` is appended per removed bridge.

    Returns:
        A tuple (changed, removed_paths) where ``changed`` is True if the topology was
        altered and ``removed_paths`` is a list of removed voxel coordinate arrays.
    """

    if radius_ratio_threshold <= 0 or length_ratio_threshold <= 0:
        return False, []

    edges_to_delete = []
    removed_paths = []
    
    for u, v, key, data in list(graph.edges(keys=True, data=True)):
        if u == v:
            continue
        if graph.number_of_edges(u, v) > 1:
            continue  # Paths around a hole, or a loop: decided by _merge_hole_loops

        if graph.degree(u) > 2 and graph.degree(v) > 2:
            r_u = vessel_radius(radius_map, graph.nodes[u]["center"])
            r_v = vessel_radius(radius_map, graph.nodes[v]["center"])

            min_radius = _min_radius_outside_junctions(graph, u, v, key, radius_map, elongation,
                                                       (r_u + r_v) / 2)
                
            r_min = min(r_u, r_v)
            is_thin = min_radius < radius_ratio_threshold * r_min
            length = arc_length(graph, graph[u][v][key]["skeleton_path"], u, v, z_scale)
            is_short = max(0.0, length - (r_u + r_v)) < length_ratio_threshold * r_min
            
            if is_thin and is_short:
                edges_to_delete.append((u, v, key, min_radius / r_min))
                
    changed = False
    for u, v, key, radius_ratio in edges_to_delete:
        if graph.has_edge(u, v, key) and graph.degree(u) > 2 and graph.degree(v) > 2:
            if report is not None:
                report.append((u, v, radius_ratio, radius_ratio_threshold))
            removed = removed_path(graph, u, v, key, radius_map, elongation)
            if len(removed) > 0:
                removed_paths.append(removed)
            graph.remove_edge(u, v, key)
            changed = True
    return changed, removed_paths


def _min_radius_outside_junctions(graph: nx.MultiGraph, u, v, key, radius_map: np.ndarray,
                                  elongation: float, empty_value: float) -> float:
    """The smallest vessel radius along an edge's skeleton path outside the junction regions at its
    ends; at the path's middle voxel when the regions cover the whole path, and ``empty_value`` for
    an edge without path voxels.
    """
    path = np.asarray(graph[u][v][key]["skeleton_path"], int)
    if len(path) == 0:
        return empty_value
    trim_start, trim_end = junction_trims(graph, u, v, key, radius_map, elongation)
    if trim_start + trim_end >= len(path):
        return float(radius_map[tuple(path[len(path) // 2])])
    outside = path[trim_start:len(path) - trim_end]
    return float(radius_map[tuple(outside.T)].min())
