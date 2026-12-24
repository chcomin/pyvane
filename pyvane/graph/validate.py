"""Checks that a graph follows pyvane's conventions, used in tests and to debug the refinement."""

import itertools

import networkx as nx
import numpy as np

from pyvane.graph.paths import arc_length
from pyvane.label_geometry import (
    inside_junction,
    junction_radius,
    skeleton_elongation,
    vessel_radius_map,
)


def find_repeated_voxels(graph: nx.MultiGraph) -> list[tuple[tuple, str]]:
    """Lists the edges along which a voxel appears twice, from one node center, along the
    path, to the other center (the two ends of a self-loop are its single center).

    A skeleton voxel belongs to one place of one edge: a repeated voxel is a path that steps
    back (A, B, A), a path that contains a node center, or an edge between two nodes with the
    same center (length 0). Gaps (non-adjacent consecutive voxels) are checked by
    ``find_inconsistent_edges``.

    One repetition is allowed, on a self-loop: the voxels its two ends share next to the center
    inside the node's cluster (``self_loop_shared_start``). Both ends of the loop enter the
    cluster and are joined to the center through it; where the cluster is too thin for two
    separate ways, the ways share their first voxels from the center.

    Args:
        graph: Graph with node ``center`` and edge ``path`` attributes.

    Returns:
        A list of ((u, v, key), message), with u <= v.
    """
    problems = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        a, b = min(u, v), max(u, v)
        center_a = np.atleast_2d(graph.nodes[a]["center"])
        path = np.asarray(data["skeleton_path"]).reshape(-1, center_a.shape[1])
        if a == b:
            path = path[:len(path) - self_loop_shared_start(graph, a, path)]   # one way only
            ends = [center_a]
        else:
            ends = [center_a, np.atleast_2d(graph.nodes[b]["center"])]
        voxels = np.vstack([ends[0], path, *ends[1:]])
        if len(np.unique(voxels, axis=0)) < len(voxels):
            problems.append(((a, b, key), "path repeats a voxel"))
    return problems


def self_loop_shared_start(graph: nx.MultiGraph, node, path: np.ndarray) -> int:
    """The number of voxels that the two ends of a self-loop of ``node`` share next to the
    center, inside the node's cluster (``skeleton_voxels``): the path leaves the center through
    these voxels and comes back through them in reverse order. 0 when the two ends leave the
    center by different voxels, or when the node has no ``skeleton_voxels``.

    Args:
        graph: Graph with node ``center`` and, for the cluster, ``skeleton_voxels``.
        node: The node of the self-loop.
        path: The voxels of the loop's path, an (n, ndim) array.
    """
    cluster = {tuple(voxel) for voxel in
               np.atleast_2d(graph.nodes[node].get("skeleton_voxels", np.zeros((0, path.shape[1]))))
               .tolist()}
    shared = 0
    while (shared < (len(path) - 1) / 2
           and np.array_equal(path[shared], path[len(path) - 1 - shared])
           and tuple(path[shared].tolist()) in cluster):
        shared += 1
    return shared


def find_touching_edges(graph: nx.MultiGraph, label: np.ndarray) -> list[tuple[tuple, str]]:
    """Lists the pairs of edges whose paths share a voxel, or run in neighbouring voxels, outside
    the junction regions of their nodes.

    Each vessel segment is one edge, so two edges should touch only where they meet: in the
    region of a junction (``pyvane.label_geometry.inside_junction``) or in the cluster of skeleton
    voxels its node stands for (``skeleton_voxels``), where the skeleton of the blob can make them
    run side by side. Elsewhere, two edges on the same or on neighbouring
    voxels are one vessel counted twice, or two paths that should be one. Edges marked
    ``crossing=True``, which pass another edge without a node by design, are not checked.

    Args:
        graph: The graph, with node ``center`` and edge ``skeleton_path`` attributes.
        label: The binary label the graph was made from, for the junction regions.

    Returns:
        A list of ((edge, edge), message), each edge as (u, v, key) with u <= v.
    """
    label = np.asarray(label, bool)
    radius_map = vessel_radius_map(label)
    elongation = graph.graph.get("elongation")
    if elongation is None:
        elongation = skeleton_elongation(label, radius_map, graph)
    ndim = label.ndim
    owners: dict[tuple, list] = {}
    for u, v, key, data in graph.edges(keys=True, data=True):
        if data.get("crossing"):
            continue
        edge = (min(u, v), max(u, v), key)
        for voxel in np.asarray(data["skeleton_path"], int).reshape(-1, ndim):
            owners.setdefault(tuple(voxel.tolist()), []).append(edge)

    regions = {}

    def in_a_region(voxel, edges) -> bool:
        """Whether the voxel lies in the junction region of a node of one of the edges, or in the
        cluster of skeleton voxels the node replaced.
        """
        for node in {n for edge in edges for n in edge[:2]}:
            if node not in regions:
                cluster = np.asarray(graph.nodes[node].get("skeleton_voxels", []), int)
                regions[node] = (graph.nodes[node]["center"],
                                 junction_radius(graph, node, radius_map),
                                 {tuple(v) for v in cluster.reshape(-1, ndim).tolist()})
            center, radius, cluster = regions[node]
            if voxel in cluster or inside_junction(np.asarray([voxel]), center, radius,
                                                   elongation)[0]:
                return True
        return False

    offsets = list(itertools.product((-1, 0, 1), repeat=ndim))
    found = {}
    for voxel, edges in owners.items():
        for offset in offsets:
            other = tuple(c + o for c, o in zip(voxel, offset))
            for edge in edges:
                for other_edge in owners.get(other, ()):
                    if other_edge <= edge or (edge, other_edge) in found:
                        continue
                    pair = (edge, other_edge)
                    if in_a_region(voxel, pair) or in_a_region(other, pair):
                        continue
                    found[(edge, other_edge)] = ("share voxels" if other == voxel
                                                 else "run in neighbouring voxels")
    return [(pair, f"{how} outside the junction regions") for pair, how in found.items()]


def check_graph(
        graph: nx.MultiGraph,
        label: np.ndarray | None = None,
        min_fraction_inside: float = 1.0,
        allow_degree_two: bool = False,
        added_voxels: np.ndarray | None = None,
        ) -> list[tuple[object, str]]:
    """Lists the violations of the invariants a refined graph should satisfy.

    Checked:
    - the path and length conventions of every edge (``find_inconsistent_edges``), which
      include that consecutive path voxels are adjacent (no gaps);
    - no voxel repeated along an edge (``find_repeated_voxels``);
    - edge lengths are finite and positive;
    - no node of degree 0, and no node of degree 2 except the anchor of a pure ring (a node
      whose only edge is one self-loop), unless ``allow_degree_two``;
    - if ``label`` is given, every node center and at least ``min_fraction_inside`` (by default all)
      of the voxels of each edge path are foreground: the graph lies in the label. Edges that
      contain a bridge over a gap in the label (``bridge=True``, see
      ``pyvane.refinement.BridgeGaps``) do not lie inside the label: they are checked against the
      label with ``added_voxels`` when it is given (``RefineResult.added_voxels``, in 2D), and not
      checked otherwise;
    - if ``label`` is given, no two edges share a voxel or run in neighbouring voxels outside the
      junctions of their nodes (``find_touching_edges``).

    Args:
        graph: Graph with node ``center`` and edge ``path`` and ``length`` attributes.
        label: Optional binary image the graph was made from.
        min_fraction_inside: Minimum fraction of the path voxels of an edge that must be foreground.
        allow_degree_two: Do not report degree-2 nodes (e.g. on an intermediate graph).
        added_voxels: Optional mask of the background voxels the refinement added to the label,
            for the edges with ``bridge=True``.

    Returns:
        A list of (node or edge, message). Empty if the graph is valid.
    """
    problems: list[tuple[object, str]] = list(find_inconsistent_edges(graph))
    problems += find_repeated_voxels(graph)

    for u, v, key, data in graph.edges(keys=True, data=True):
        length = data.get("skeleton_length_vox")
        if length is None or not np.isfinite(length) or length <= 0:
            problems.append(((u, v, key), f"invalid length {length}"))

    for n in graph.nodes:
        deg = graph.degree(n)
        if deg == 0:
            problems.append((n, "isolated node"))
        elif deg == 2 and not allow_degree_two:
            is_ring = graph.number_of_edges(n, n) == 1
            if not is_ring:
                problems.append((n, "degree-2 node"))

    if label is not None:
        fg = np.asarray(label, bool)
        for n, c in graph.nodes(data="center"):
            if not fg[tuple(np.asarray(c, int))]:
                problems.append((n, "node center outside the mask"))
        with_added = fg if added_voxels is None else fg | np.asarray(added_voxels, bool)
        for u, v, key, data in graph.edges(keys=True, data=True):
            path = np.asarray(data["skeleton_path"], int).reshape(-1, fg.ndim)
            if len(path) == 0 or (data.get("bridge") and added_voxels is None):
                continue
            inside = (with_added if data.get("bridge") else fg)[tuple(path.T)].mean()
            if inside < min_fraction_inside:
                problems.append(((u, v, key), f"only {inside:.0%} of the path is foreground"))
        problems += find_touching_edges(graph, fg)

    return problems


def find_inconsistent_edges(
        graph: nx.MultiGraph, length_tol: float = 1e-4) -> list[tuple[tuple, str]]:
    """Checks that every edge follows the path and length conventions of pyvane.

    The conventions are: the ``path`` of an edge excludes the node centers and runs from the
    node of smaller index to the node of larger index; consecutive path voxels, and each path
    end and its node center, are adjacent (Chebyshev distance <= 1); ``length`` is the arc
    length from one center, along the path, to the other center.

    Args:
        graph: Graph whose nodes have ``center`` and whose edges have ``path`` and
            ``length`` attributes.
        length_tol: Tolerance for the comparison between the stored and the recomputed
            length.

    Returns:
        A list of ((u, v, key), message) for the edges that break a convention. Empty if the
        graph is consistent.
    """
    problems = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        a, b = min(u, v), max(u, v)
        path = np.asarray(data["skeleton_path"])
        c_a = np.asarray(graph.nodes[a]["center"])
        c_b = np.asarray(graph.nodes[b]["center"])
        edge = (a, b, key)

        if len(path) > 0:
            if np.abs(path[0] - c_a).max() > 1:
                problems.append((edge, "path start is not adjacent to center of min node"))
            if np.abs(path[-1] - c_b).max() > 1:
                problems.append((edge, "path end is not adjacent to center of max node"))
            if len(path) > 1 and np.abs(np.diff(path, axis=0)).max() > 1:
                problems.append((edge, "path is not connected"))
        elif np.abs(c_a - c_b).max() > 1:
            problems.append((edge, "empty path between non-adjacent centers"))

        if "skeleton_length_vox" in data:
            expected = arc_length(graph, path.reshape(-1, len(c_a)), a, b)
            if abs(data["skeleton_length_vox"] - expected) > length_tol:
                stored = data["skeleton_length_vox"]
                problems.append((edge, f"stored length {stored:.4f} != arc length {expected:.4f}"))

    return problems
