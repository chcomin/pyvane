"""The refinement step ``MergeTunnels``."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from pyvane.graph.paths import compute_arc_length, get_euclidean_trim_indices, scalar
from pyvane.label_geometry import paths_close, paths_separation
from pyvane.refinement.base import _pair, _recorded, removed_path

TUNNEL_WIDTH = 3.0


@dataclass(frozen=True)
class MergeTunnels:
    """Merges the two paths that the skeleton makes around a hole in the label into one.

    A hole through a vessel's label, often from uneven staining, makes its skeleton split into two
    paths around the hole: two edges between the same nodes, or an edge from a node to itself. The
    two paths are recognized not by their length but by staying close to each other along their
    whole length: within ``width`` local label widths, the label width being twice the vessel radius
    plus one voxel. The most central path is kept. A loop from a node to itself whose two halves are
    close becomes a branch ending where the loop turned back. In 3D, distances along z are divided
    by the label's elongation (``Context.elongation``), so that the vertical extent the blur gives
    to the label does not count. Real loops, two vessels joining the same two junctions, stay apart
    by more than a vessel width and are kept. A higher ``width`` closes more holes and merges more
    tight real loops.
    """

    width: float = TUNNEL_WIDTH
    name: str = field(default="MergeTunnels", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        elongation = ctx.elongation
        measured = {}

        def run():
            report = []
            changed, removed = _merge_tunnels(graph, ctx.edt_bg, ctx.radius_map, elongation, self.width,
                                           report=report)
            ctx.removed_paths.extend(removed)
            measured.update({_pair(u, v): (value, threshold) for u, v, value, threshold in report})
            return changed
        return _recorded(self.name, graph, run, "remove_node", "merge_tunnel", measured)


def _path_centrality(path: np.ndarray, edt_bg: np.ndarray) -> float:
    """The mean distance to the background along a path; 0 for an empty path."""
    path = np.asarray(path, int)
    return float(np.mean(edt_bg[tuple(path.T)])) if len(path) else 0.0


def _merge_tunnels(
        graph: nx.MultiGraph, edt_bg: np.ndarray, radius_map: np.ndarray, elongation: float,
        tunnel_width: float = 3.0, report: list | None = None) -> tuple[bool, list[np.ndarray]]:
    """Merges the edges that run around a hole in the label into one (in place).

    A hole through a vessel's label (a tunnel) makes its skeleton split into two paths
    around the hole: two edges between the same nodes, or a self-loop. Rather than by the
    edge length, a pair of paths is a tunnel when they stay close to each other everywhere,
    in units of the local label width:

    - for each pair of nodes joined by several edges, the most central edge (largest mean
      distance to the background) is kept, and every other edge whose path stays within
      ``tunnel_width`` label widths of it is removed;
    - a self-loop is split at its far point (the path voxel farthest from its node); when the
      two halves stay within ``tunnel_width`` label widths of each other, the loop is one
      vessel that goes around a hole and ends there: the most central half is kept as a leaf
      edge to a new node at the far point, and the other half is removed. Whether that leaf
      is a vessel or a spur is left to the leaf rule (``_prune_leaves``) in the next round.

    Real loops (two vessels joining the same junctions, rings) stay apart by more than a
    vessel width and are kept. The label width is 2 x the vessel radius + 1 voxel
    (``label_geometry.paths_close``); in 3D, z distances are divided by ``elongation``, the
    ratio of the label's half-height to its in-plane radius.

    Args:
        graph: The graph to modify in-place.
        edt_bg: Euclidean distance transform of the background (path centrality and the
            removed paths).
        radius_map: Vessel radius map (``label_geometry.vessel_radius_map``).
        elongation: Label elongation (``label_geometry.label_elongation``); ignored in 2D.
        tunnel_width: Largest distance between the two paths, in local label widths.
        report: If a list, one ``(u, v, largest distance between the two paths in label
            widths, tunnel_width)`` is appended per removed edge or opened self-loop (u = v);
            ``label_geometry.paths_separation``.

    Returns:
        A tuple (changed, removed_paths) where ``changed`` is True if any edge was removed or
        turned into a leaf and ``removed_paths`` lists the removed paths outside the junction
        spheres.
    """
    if tunnel_width <= 0:
        return False, []
    elongation = max(1.0, float(elongation))
    n_dims = radius_map.ndim
    to_remove = []
    pairs = {(min(u, v), max(u, v)) for u, v in graph.edges() if u != v}
    for u, v in pairs:
        if graph.number_of_edges(u, v) < 2:
            continue
        keys = sorted(graph[u][v],
                      key=lambda key: -_path_centrality(graph[u][v][key]["path"], edt_bg))
        main_path = np.asarray(graph[u][v][keys[0]]["path"]).reshape(-1, n_dims)
        for key in keys[1:]:
            path = np.asarray(graph[u][v][key]["path"]).reshape(-1, n_dims)
            if paths_close(main_path, path, radius_map, elongation, tunnel_width):
                to_remove.append((u, v, key))
                if report is not None:
                    report.append((u, v, paths_separation(main_path, path, radius_map, elongation),
                                   tunnel_width))
    loops_to_open = []
    for node in [n for n in graph.nodes if graph.has_edge(n, n)]:
        center = np.asarray(graph.nodes[node]["center"])
        for key, data in graph[node][node].items():
            path = np.asarray(data["path"]).reshape(-1, n_dims)
            if len(path) < 2:                   # not a loop around a hole: removed
                to_remove.append((node, node, key))
                if report is not None:
                    report.append((node, node, 0.0, tunnel_width))
                continue
            far = _far_point_index(path, center)
            if paths_close(path[:far + 1], path[far:], radius_map, elongation, tunnel_width):
                loops_to_open.append((node, key, far))
                if report is not None:
                    report.append((node, node, paths_separation(path[:far + 1], path[far:], radius_map,
                                                                elongation), tunnel_width))
    removed_paths = []
    for u, v, key in to_remove:
        if graph.has_edge(u, v, key):
            removed = removed_path(graph, u, v, key, edt_bg)
            if len(removed) > 0:
                removed_paths.append(removed)
            graph.remove_edge(u, v, key)
    for node, key, far in loops_to_open:
        removed = _open_self_loop(graph, node, key, far, edt_bg)
        if len(removed) > 0:
            removed_paths.append(removed)
    graph.remove_nodes_from([n for n in list(graph.nodes) if graph.degree(n) == 0])
    return bool(to_remove or loops_to_open), removed_paths


def _far_point_index(path: np.ndarray, center: np.ndarray) -> int:
    """Index of the path voxel farthest from ``center``: where a self-loop around a hole turns
    back to its node."""
    return int(np.argmax(((path - center) ** 2).sum(axis=1)))


def _open_self_loop(graph: nx.MultiGraph, node: int, key: int, far: int,
                    edt_bg: np.ndarray) -> np.ndarray:
    """Replaces a self-loop of ``node`` by a leaf edge to a new node at the loop's far point
    (path index ``far``), along the more central of the loop's two halves (in place).

    The new node gets the next free index, its ``center`` at the far point and ``pixels`` that voxel
    alone (a one-voxel cluster). The returned removed path is the removed half without its part
    inside the node's junction sphere.
    """
    path = np.asarray(graph[node][node][key]["path"])
    first, second = path[:far], path[far + 1:][::-1]        # both from the node to the far point
    if _path_centrality(first, edt_bg) >= _path_centrality(second, edt_bg):
        kept, removed = first, second
    else:
        kept, removed = second, first
    center = np.asarray(graph.nodes[node]["center"], np.int32)
    far_point = path[far].astype(np.int32)
    graph.remove_edge(node, node, key)
    leaf = scalar(max(graph.nodes) + 1)                     # larger than node: kept flows node -> leaf
    graph.add_node(leaf, center=far_point, pixels=far_point[None])
    graph.add_edge(node, leaf, path=kept.astype(np.int32),
                   length=scalar(compute_arc_length(kept, node, leaf, graph)))
    if len(removed) == 0:
        return np.array([])
    trim_node, _ = get_euclidean_trim_indices(removed, center, far_point,
                                              float(edt_bg[tuple(center)]), 0.0)
    return removed[trim_node:].copy()
