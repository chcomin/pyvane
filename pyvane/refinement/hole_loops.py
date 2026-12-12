"""The refinement step ``MergeHoleLoops``."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from pyvane.graph.paths import arc_length, scalar
from pyvane.label_geometry import (
    inside_junction,
    is_junction,
    junction_radius,
    paths_close,
    paths_separation,
)
from pyvane.refinement.base import _pair, _run_and_record, removed_path

# The largest separation of two paths around a hole, in label widths: the default refiners'
HOLE_LOOP_SEPARATION = 3.0


@dataclass(frozen=True)
class MergeHoleLoops:
    """Merges the two paths that the skeleton makes around a hole in the label into one.

    A hole through a vessel's label, often from uneven staining, makes its skeleton split into two
    paths around the hole: two edges between the same nodes, or an edge from a node to itself. The
    two paths are recognized not by their length but by staying close to each other along their
    whole length: within ``max_separation`` local label widths, the label width being twice the
    vessel radius plus one voxel. The most central path is kept. A loop from a node to itself whose
    two halves are close becomes a branch ending where the loop turned back. In 3D, distances along
    z are divided by the label's elongation (``Context.elongation``), so that the vertical extent
    the blur gives to the label does not count. Real loops, two vessels joining the same two
    junctions, stay apart by more than a vessel width and are kept. A higher ``max_separation``
    closes more holes and merges more tight real loops.
    """

    max_separation: float = HOLE_LOOP_SEPARATION
    name: str = field(default="MergeHoleLoops", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        elongation = context.elongation
        measured = {}

        def run():
            report = []
            changed, removed = _merge_hole_loops(graph, context.distance_to_background,
                                                 context.radius_map, elongation,
                                                 self.max_separation, report=report)
            context.removed_paths.extend(removed)
            measured.update({_pair(u, v): (value, threshold) for u, v, value, threshold in report})
            return changed
        return _run_and_record(self.name, graph, run, "remove_isolated_node", "merge_hole_loop",
                               "open_hole_loop", measured)


def _path_centrality(path: np.ndarray, distance_to_background: np.ndarray) -> float:
    """The mean distance to the background along a path; 0 for an empty path."""
    path = np.asarray(path, int)
    return float(np.mean(distance_to_background[tuple(path.T)])) if len(path) else 0.0


def _merge_hole_loops(
        graph: nx.MultiGraph, distance_to_background: np.ndarray, radius_map: np.ndarray,
        elongation: float, max_separation: float = 3.0,
        report: list | None = None) -> tuple[bool, list[np.ndarray]]:
    """Merges the edges that run around a hole in the label into one (in place).

    A hole through a vessel's label makes its skeleton split into two paths
    around the hole: two edges between the same nodes, or a self-loop. Rather than by the
    edge length, a pair of paths goes around a hole when they stay close to each other everywhere,
    in units of the local label width:

    - for each pair of nodes joined by several edges, the most central edge (largest mean
      distance to the background) is kept, and every other edge whose path stays within
      ``max_separation`` label widths of it is removed;
    - a self-loop is split at its far point (the path voxel farthest from its node); when the
      two halves stay within ``max_separation`` label widths of each other, the loop is one
      vessel that goes around a hole and ends there: the most central half is kept as a leaf
      edge to a new node at the far point, and the other half is removed. Whether that leaf
      is a vessel or a spur is left to the leaf rule (``_prune_leaves``) in the next round.

    Real loops (two vessels joining the same junctions, rings) stay apart by more than a
    vessel width and are kept. The label width is 2 x the vessel radius + 1 voxel
    (``label_geometry.paths_close``); in 3D, z distances are divided by ``elongation``, the
    ratio of the label's half-height to its in-plane radius.

    Args:
        graph: The graph to modify in-place.
        distance_to_background: Euclidean distance transform of the background (path centrality and
            the removed paths).
        radius_map: Vessel radius map (``label_geometry.vessel_radius_map``).
        elongation: Label elongation (``label_geometry.label_elongation``); ignored in 2D.
        max_separation: Largest distance between the two paths, in local label widths.
        report: If a list, one ``(u, v, largest distance between the two paths in label
            widths, max_separation)`` is appended per removed edge or opened self-loop (u = v);
            ``label_geometry.paths_separation``.

    Returns:
        A tuple (changed, removed_paths) where ``changed`` is True if any edge was removed or
        turned into a leaf and ``removed_paths`` lists the removed paths outside the junction
        spheres.
    """
    if max_separation <= 0:
        return False, []
    elongation = max(1.0, float(elongation))
    n_dims = radius_map.ndim
    to_remove = []
    pairs = {(min(u, v), max(u, v)) for u, v in graph.edges() if u != v}
    for u, v in pairs:
        if graph.number_of_edges(u, v) < 2:
            continue
        def centrality(key, u=u, v=v):
            return _path_centrality(graph[u][v][key]["skeleton_path"], distance_to_background)
        keys = sorted(graph[u][v], key=lambda key: -centrality(key))
        main_path = np.asarray(graph[u][v][keys[0]]["skeleton_path"]).reshape(-1, n_dims)
        for key in keys[1:]:
            path = np.asarray(graph[u][v][key]["skeleton_path"]).reshape(-1, n_dims)
            if paths_close(main_path, path, radius_map, elongation, max_separation):
                to_remove.append((u, v, key))
                if report is not None:
                    report.append((u, v, paths_separation(main_path, path, radius_map, elongation),
                                   max_separation))
    loops_to_open = []
    for node in [n for n in graph.nodes if graph.has_edge(n, n)]:
        center = np.asarray(graph.nodes[node]["center"])
        for key, data in graph[node][node].items():
            path = np.asarray(data["skeleton_path"]).reshape(-1, n_dims)
            if len(path) < 2:                   # not a loop around a hole: removed
                to_remove.append((node, node, key))
                if report is not None:
                    report.append((node, node, 0.0, max_separation))
                continue
            far = _far_point_index(path, center)
            if paths_close(path[:far + 1], path[far:], radius_map, elongation, max_separation):
                loops_to_open.append((node, key, far))
                if report is not None:
                    report.append((node, node, paths_separation(path[:far + 1], path[far:], radius_map,
                                                                elongation), max_separation))
    removed_paths = []
    for u, v, key in to_remove:
        if graph.has_edge(u, v, key):
            removed = removed_path(graph, u, v, key, radius_map, elongation)
            if len(removed) > 0:
                removed_paths.append(removed)
            graph.remove_edge(u, v, key)
    for node, key, far in loops_to_open:
        removed = _open_self_loop(graph, node, key, far, distance_to_background, radius_map,
                                  elongation)
        if len(removed) > 0:
            removed_paths.append(removed)
    graph.remove_nodes_from([n for n in list(graph.nodes) if graph.degree(n) == 0])
    return bool(to_remove or loops_to_open), removed_paths


def _far_point_index(path: np.ndarray, center: np.ndarray) -> int:
    """Index of the path voxel farthest from ``center``: where a self-loop around a hole turns
    back to its node.
    """
    return int(np.argmax(((path - center) ** 2).sum(axis=1)))


def _open_self_loop(graph: nx.MultiGraph, node: int, key: int, far: int,
                    distance_to_background: np.ndarray, radius_map: np.ndarray,
                    elongation: float) -> np.ndarray:
    """Replaces a self-loop of ``node`` by a leaf edge to a new node at the loop's far point
    (path index ``far``), along the more central of the loop's two halves (in place).

    The new node gets the next free index, its ``center`` at the far point and ``skeleton_voxels``
    that voxel alone (a one-voxel cluster). The returned removed path is the removed half without its part
    inside the node's junction region (``label_geometry.inside_junction``), when the node remains a
    junction.
    """
    path = np.asarray(graph[node][node][key]["skeleton_path"])
    first, second = path[:far], path[far + 1:][::-1]        # both from the node to the far point
    first_centrality = _path_centrality(first, distance_to_background)
    if first_centrality >= _path_centrality(second, distance_to_background):
        kept, removed = first, second
    else:
        kept, removed = second, first
    center = np.asarray(graph.nodes[node]["center"], np.int32)
    far_point = path[far].astype(np.int32)
    graph.remove_edge(node, node, key)
    leaf = scalar(max(graph.nodes) + 1)                     # larger than node: kept flows node -> leaf
    graph.add_node(leaf, center=far_point, skeleton_voxels=far_point[None])
    graph.add_edge(node, leaf, skeleton_path=kept.astype(np.int32),
                   skeleton_length_vox=scalar(arc_length(graph, kept, node, leaf)))
    if len(removed) == 0:
        return np.array([])
    if not is_junction(graph, node):
        return removed.copy()
    inside = inside_junction(removed, center, junction_radius(graph, node, radius_map), elongation)
    outside = np.flatnonzero(~inside)
    return removed[outside[0]:].copy() if len(outside) else np.array([])
