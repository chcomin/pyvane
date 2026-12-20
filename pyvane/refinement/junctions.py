"""The refinement steps that merge junctions: ``CollapseJunctions`` (3D) and
``MergeJunctionClusters`` (2D)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from pyvane.graph.edit import add_path_edge, edge_flags, merge_degree_two_nodes
from pyvane.graph.paths import (
    arc_length,
    cumulative_lengths,
    shortest_voxel_path,
    without_retracing,
    scalar,
)
from pyvane.label_geometry import vessel_radius
from pyvane.refinement.base import _pair, _run_and_record

# The longest bridge merged, in sums of the two junction radii: the 3D default refiner's
# (refinement.default)
MAX_BRIDGE_LENGTH = 1.0

# The longest edge that links two junctions into a cluster, in voxels: a straight and a diagonal
# step, from one node center through a single path voxel to the other (1 + sqrt 2, about 2.41)
MAX_LINK_LENGTH = 1.0 + math.sqrt(2.0)

# Lengths are sums of 1 and sqrt 2, so a length can equal the limit exactly and still come out a
# rounding error above it; a length exceeds the limit when it is larger by more than this
TIE = 1e-6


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

    The step works in 3D only. In 2D, junctions are merged by ``MergeJunctionClusters``, whose rule
    does not use the junction radius, which is noisy at the scale of a junction.
    """

    max_bridge_length: float = MAX_BRIDGE_LENGTH
    name: str = field(default="CollapseJunctions", init=False, repr=False)
    supported_ndims: tuple = field(default=(3,), init=False, repr=False)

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


@dataclass(frozen=True)
class MergeJunctionClusters:
    """Merges each cluster of junctions joined by very short edges into one junction, in 2D.

    Thinning often splits a place where vessels meet or cross into several junctions joined by
    edges of a voxel or two. Two junctions (nodes of degree 3 or more) are linked when an edge
    between them is no longer than ``max_link_length`` voxels, its length being measured from one
    node center along the skeleton path to the other (``arc_length``). A cluster is a group of
    junctions connected by links, and each cluster becomes one node, marked ``merged=True``. The
    junction radius plays no part, because at the scale of a junction it is too noisy to decide
    whether two junctions overlap.

    The default, 1 + sqrt 2 (about 2.41) voxels, links only junctions whose edge has a single path
    voxel, reached by straight steps or by one straight and one diagonal step. Over the 2D
    projections of the surgery review, the clusters it makes are almost all pairs; a longer link
    makes clusters of three or more junctions steadily more common, with no length at which they
    suddenly appear, and merging large clusters compounds errors. A merged pair may be one junction
    split by the thinning, two vessels crossing, two vessels touching, or two real junctions close
    together, which the step cannot tell apart, so it is not part of the default refiner: it is
    added with ``default(2).insert(MergeJunctionClusters(), before="BridgeGaps")``, which runs it
    once, after the leaves have been pruned. A junction made by a merge is not linked again, so
    that, run among the repeated steps, the step does not grow its clusters pass after pass.

    The merged node keeps the id of the smallest node of the cluster. Its ``skeleton_voxels`` are
    those of the cluster's nodes, their centers and the voxels of the links, and its center is the
    voxel of these nearest their centroid. Each other edge of the cluster's nodes is joined to the
    new center through these voxels (``shortest_voxel_path``), without going back over the same
    voxels (``without_retracing``), and keeps its flags (``edge_flags``). An edge between two
    nodes of the cluster that is not a link becomes a loop of the merged node, and is dropped when
    nothing of its path is left. The links are removed. A merged node left with two edges is merged
    into a single edge (``merge_degree_two_nodes``).
    """

    max_link_length: float = MAX_LINK_LENGTH
    name: str = field(default="MergeJunctionClusters", init=False, repr=False)
    supported_ndims: tuple = field(default=(2,), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        measured = {}

        def run():
            report = []
            changed = _merge_junction_clusters(graph, self.max_link_length, context.keep_rings,
                                               report=report)
            for nodes, value in report:
                measured[nodes] = (value, self.max_link_length)
            return changed
        return _run_and_record(self.name, graph, run, "merge_junctions", "remove_edge",
                               "merge_junctions", measured,
                               unmeasured=("merge_junctions", "move_edge"))


def junction_clusters(graph: nx.MultiGraph, max_link_length: float = MAX_LINK_LENGTH) -> list[dict]:
    """The clusters of junctions that ``MergeJunctionClusters`` merges: the groups of two or more
    junctions (nodes of degree 3 or more, not made by an earlier merge) connected by links, edges
    between two different junctions no longer than ``max_link_length`` voxels from one node
    center along the skeleton path to the other (``arc_length``).

    Returns:
        One dictionary per cluster: its ``nodes`` (a set) and its ``links``, the (u, v, key,
        length) of each linking edge.
    """
    def linkable(node):
        return graph.degree(node) >= 3 and not graph.nodes[node].get("merged", False)

    linked = nx.MultiGraph()
    for u, v, key, path in graph.edges(keys=True, data="skeleton_path"):
        if u == v or not (linkable(u) and linkable(v)):
            continue
        length = arc_length(graph, path, u, v)
        if length <= max_link_length + TIE:
            linked.add_edge(u, v, key, length=length)
    return [{"nodes": set(component),
             "links": [(u, v, key, length) for u, v, key, length
                       in linked.subgraph(component).edges(keys=True, data="length")]}
            for component in nx.connected_components(linked)]


def _merge_junction_clusters(graph: nx.MultiGraph, max_link_length: float = MAX_LINK_LENGTH,
                             keep_rings: bool = True, report: list | None = None) -> bool:
    """Merges each cluster of junctions (``junction_clusters``) into one node, in place, as
    ``MergeJunctionClusters`` describes.

    Args:
        graph: The 2D graph, changed in place.
        max_link_length: The longest link, in voxels.
        keep_rings: Whether a node left with only a loop to itself is kept when merged nodes of
            degree two are merged (``merge_degree_two_nodes``).
        report: If a list, the measurements of the decisions are appended: for each node merged
            into another, ``((node,), length of the longest link of its cluster)``, and for each
            link, ``((u, v) sorted, its length)``.

    Returns:
        Whether any cluster was merged.
    """
    clusters = junction_clusters(graph, max_link_length)
    for cluster in clusters:
        _merge_cluster(graph, cluster["nodes"], {(u, v, key) for u, v, key, _ in cluster["links"]})
        if report is not None:
            longest = max(length for *_, length in cluster["links"])
            report.extend(((node,), longest) for node in sorted(cluster["nodes"])[1:])
            report.extend((_pair(u, v), length) for u, v, _, length in cluster["links"])
    if clusters and any(graph.degree(n) == 2 for n in graph.nodes if graph.nodes[n].get("merged")):
        merge_degree_two_nodes(graph, keep_rings=keep_rings)
    return bool(clusters)


def _merge_cluster(graph: nx.MultiGraph, nodes: set, links: set) -> None:
    """Merges the junctions ``nodes`` into the smallest of them, in place; ``links`` are the
    (u, v, key) of the edges that link them, which are removed.
    """
    kept = min(nodes)
    n_dims = len(graph.nodes[kept]["center"])
    centers = {node: np.asarray(graph.nodes[node]["center"], np.int32) for node in nodes}
    parts = [np.asarray(graph.nodes[node].get("skeleton_voxels", np.zeros((0, n_dims))),
                        np.int32).reshape(-1, n_dims) for node in nodes]
    parts += [np.atleast_2d(center) for center in centers.values()]
    parts += [np.asarray(graph[u][v][key]["skeleton_path"], np.int32).reshape(-1, n_dims)
              for u, v, key in links]
    voxels = np.unique(np.vstack(parts), axis=0)
    new_center = voxels[np.argmin(((voxels - voxels.mean(axis=0)) ** 2).sum(axis=1))]

    # The way from the new center to each node's center through the cluster's voxels; the
    # centers and the links connect them through sides and corners
    allowed = set(map(tuple, voxels.tolist()))
    routes = {}
    for node, center in centers.items():
        goal = tuple(center.tolist())
        routes[node] = shortest_voxel_path(new_center, lambda voxel, goal=goal: voxel == goal,
                                           lambda voxel: voxel in allowed)

    edges = []
    for u, v, key, data in graph.edges(nodes, keys=True, data=True):
        if (u, v, key) in links or (v, u, key) in links:
            continue
        first, last = sorted((u, v))
        path = np.asarray(data["skeleton_path"]).reshape(-1, n_dims)    # from first to last
        if first in nodes and last in nodes:
            ring = np.vstack([routes[first], path, routes[last][::-1]])
            edges.append((kept, without_retracing(ring[:-1])[1:], data))
        else:
            inside, outside = (first, last) if first in nodes else (last, first)
            from_inside = path if inside == first else path[::-1]
            chain = np.vstack([routes[inside], from_inside, graph.nodes[outside]["center"]])
            edges.append((outside, without_retracing(chain)[1:-1], data))

    graph.remove_edges_from(list(graph.edges(nodes, keys=True)))
    graph.remove_nodes_from(nodes - {kept})
    graph.nodes[kept].update(center=new_center.astype(np.int32), skeleton_voxels=voxels,
                             merged=True)
    for other, points, data in edges:
        if other == kept and len(points) == 0:
            continue                # a loop with nothing of its path left
        add_path_edge(graph, kept, other, points, **edge_flags(data))
