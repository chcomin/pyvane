"""The refinement step ``CollapseJunctions``."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from pyvane.graph.edit import edge_flags
from pyvane.graph.paths import arc_length, cumulative_lengths, without_retracing, scalar
from pyvane.label_geometry import vessel_radius
from pyvane.refinement.base import _pair, _run_and_record

# The longest bridge merged, in sums of the two junction radii: the 3D default refiner's
# (refinement.default)
MAX_BRIDGE_LENGTH = 1.0


@dataclass(frozen=True)
class CollapseJunctions:
    """Merges two junctions that are so close that they are likely one junction split by the
    thinning.

    Where three or more vessels meet, the label forms a blob, and thinning often splits it into two
    junctions joined by a short edge, so that a single branch point is counted twice. Two junctions
    are merged when the edge between them is shorter than ``max_bridge_length`` times the sum of
    their radii,
    that is, when their regions overlap. The merged node is placed halfway along the edge and is
    marked ``merged=True``; it may be one junction split by the thinning, two vessels crossing or
    touching, or two real junctions close together, which the merge cannot tell apart. Lengths along
    z are counted as set by ``Refiner.z_length_scaling``. A higher ``max_bridge_length`` leaves
    fewer junctions split in two and merges more close real junctions.
    """

    max_bridge_length: float = MAX_BRIDGE_LENGTH
    name: str = field(default="CollapseJunctions", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        measured = {}

        def run():
            report = []
            changed = _collapse_junctions(graph, context.radius_map, self.max_bridge_length,
                                          z_scale=context.z_scale, report=report)
            for kept, merged, value, threshold in report:
                measured[(merged,)] = measured[_pair(kept, merged)] = (value, threshold)
            return changed
        return _run_and_record(self.name, graph, run, "merge_junctions", "remove_edge",
                               "merge_junctions", measured,
                               unmeasured=("merge_junctions", "move_edge"))


def _halfway_index(chain: np.ndarray) -> int:
    """The index of the voxel of a chain of adjacent voxels that is nearest half the chain's length
    along it.
    """
    along = cumulative_lengths(chain)
    return int(np.argmin(np.abs(along - along[-1] / 2)))


def _is_collapsible_bridge(graph: nx.MultiGraph, u: int, v: int) -> bool:
    """Checks, on the current graph, whether the edge u-v is a candidate bridge.

    Both nodes must exist and be branching nodes (degree > 2), they must be joined by exactly one
    edge, and ``v`` must not have a self-loop.
    """
    if u == v or u not in graph or v not in graph:
        return False
    if graph.degree(u) <= 2 or graph.degree(v) <= 2:
        return False
    if graph.number_of_edges(u, v) != 1:
        return False
    return not graph.has_edge(v, v)


def _collapse_junctions(
        graph: nx.MultiGraph, 
        radius_map: np.ndarray, 
        collapse_length_ratio_threshold: float = 1.5,
        z_scale: float = 1.0,
        report: list | None = None,
        ) -> bool:
    """Collapses short internal bridges between adjacent branching junctions.

    When two high-degree nodes are connected by an edge whose length is less than
    ``collapse_length_ratio_threshold`` times the sum of their radii, the edge is
    collapsed and the two nodes are merged into one, which gets ``merged=True``. Iterates
    until stable.

    A bridge u-v is only collapsed when u and v are joined by exactly one edge and v has no
    self-loop. These conditions are checked on the current graph right before each
    collapse, since earlier collapses in the same pass change the graph. When a bridge is
    collapsed, u moves to the voxel halfway along the bridge (from the center of u along the
    path to the center of v), or stays if it has a self-loop; the edges of u and v are joined
    to the new center along the bridge, without going back over the same voxels
    (``without_retracing``), so they stay on the graph's own voxels. The merged node's
    ``skeleton_voxels`` become those of both nodes and the bridge's.

    Args:
        graph: The graph to modify in-place.
        radius_map: Vessel radius map (``label_geometry.vessel_radius_map``).
        collapse_length_ratio_threshold: An edge is collapsed if its length divided by
            the sum of the connected node radii is below this value.
        z_scale: How many voxels a step along z counts in the bridge length (3D;
            ``Context.z_scale``: one over the label's elongation).
        report: If a list, one ``(u, v, bridge length / (r_u + r_v),
            collapse_length_ratio_threshold)`` is appended per collapse (v is merged into u).

    Returns:
        True if at least one bridge was collapsed, False otherwise.
    """
    if collapse_length_ratio_threshold <= 0:
        return False

    graph_changed = False
    iteration_changed = True    

    while iteration_changed:
        iteration_changed = False

        cand_bridge_edges = [
            (u, v) for u, v in graph.edges() if _is_collapsible_bridge(graph, u, v)
        ]

        for u, v in cand_bridge_edges:
            # Earlier collapses in this pass may have changed the graph.
            if not _is_collapsible_bridge(graph, u, v):
                continue

            bridge = next(iter(graph[u][v].values()))
            bridge_length = arc_length(graph, bridge["skeleton_path"], u, v, z_scale)

            r_u = vessel_radius(radius_map, graph.nodes[u]["center"])
            r_v = vessel_radius(radius_map, graph.nodes[v]["center"])
            
            if bridge_length >= (r_u + r_v) * collapse_length_ratio_threshold:
                continue
            if report is not None:
                report.append((u, v, bridge_length / (r_u + r_v), collapse_length_ratio_threshold))

            # The merged node: halfway along the bridge, or u itself if u has a self-loop (the
            # loop keeps its node)
            n_dims = len(graph.nodes[u]["center"])
            bridge_path = np.asarray(bridge["skeleton_path"]).reshape(-1, n_dims)
            chain = np.vstack([graph.nodes[u]["center"],
                               bridge_path if u < v else bridge_path[::-1],
                               graph.nodes[v]["center"]])
            k = 0 if graph.has_edge(u, u) else _halfway_index(chain)
            new_center = chain[k].astype(np.int32)
            to_old_center = {u: chain[:k][::-1], v: chain[k + 1:]}

            graph.nodes[u]["center"] = new_center
            graph.nodes[u]["merged"] = True
            # The merged node stands for both clusters of skeleton voxels and the bridge
            clusters = [np.asarray(graph.nodes[w].get("skeleton_voxels", np.zeros((0, n_dims))),
                                   np.int32).reshape(-1, n_dims) for w in (u, v)]
            graph.nodes[u]["skeleton_voxels"] = np.unique(
                np.vstack([*clusters, chain.astype(np.int32)]), axis=0)

            # Re-join the edges of u and transfer the edges of v to u, along the bridge. The
            # bridge u-v is dropped together with v. v has no self-loops (checked above).
            for ref_node in (u, v):
                for neighbor in list(graph.neighbors(ref_node)):
                    if neighbor in (u, v):
                        continue

                    for edge_key, edge_data in list(graph[ref_node][neighbor].items()):
                        path = np.asarray(edge_data["skeleton_path"]).reshape(-1, n_dims)
                        ordered_path = path if ref_node < neighbor else path[::-1]
                        joined = without_retracing(np.vstack([
                            new_center, to_old_center[ref_node], ordered_path,
                            graph.nodes[neighbor]["center"]]))
                        new_path = joined[1:-1]
                        if u > neighbor:
                            new_path = new_path[::-1]

                        new_length = arc_length(graph, new_path, u, neighbor)
                        # Edges of u keep their key; edges of v get a new one.
                        graph.add_edge(
                            u,
                            neighbor,
                            key=edge_key if ref_node == u else None,
                            skeleton_path=new_path.astype(np.int32),
                            skeleton_length_vox=scalar(new_length),
                            **edge_flags(edge_data),
                        )

            graph.remove_node(v)
            graph_changed = True
            iteration_changed = True

    return graph_changed
