"""Checks that a graph follows pyvane's conventions, used in tests and to debug the refinement."""

import networkx as nx
import numpy as np

from pyvane.graph.paths import arc_length


def find_repeated_voxels(graph: nx.MultiGraph) -> list[tuple[tuple, str]]:
    """Lists the edges along which a voxel appears twice, from one node center, along the
    path, to the other center (the two ends of a self-loop are its single center).

    A skeleton voxel belongs to one place of one edge: a repeated voxel is a path that steps
    back (A, B, A), a path that contains a node center, or an edge between two nodes with the
    same center (length 0). Gaps (non-adjacent consecutive voxels) are checked by
    ``find_inconsistent_edges``.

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
        ends = [center_a] if a == b else [center_a, np.atleast_2d(graph.nodes[b]["center"])]
        voxels = np.vstack([ends[0], path, *ends[1:]])
        if len(np.unique(voxels, axis=0)) < len(voxels):
            problems.append(((a, b, key), "path repeats a voxel"))
    return problems


def check_graph(
        graph: nx.MultiGraph,
        label: np.ndarray | None = None,
        min_fraction_inside: float = 1.0,
        allow_degree_two: bool = False,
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
      ``pyvane.refinement.BridgeGaps``) are not checked since they usually do not lie inside
      the label.

    Args:
        graph: Graph with node ``center`` and edge ``path`` and ``length`` attributes.
        label: Optional binary image the graph was made from.
        min_fraction_inside: Minimum fraction of the path voxels of an edge that must be foreground.
        allow_degree_two: Do not report degree-2 nodes (e.g. on an intermediate graph).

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
        for u, v, key, data in graph.edges(keys=True, data=True):
            path = np.asarray(data["skeleton_path"], int).reshape(-1, fg.ndim)
            if len(path) == 0 or data.get("bridge"):
                continue
            inside = fg[tuple(path.T)].mean()
            if inside < min_fraction_inside:
                problems.append(((u, v, key), f"only {inside:.0%} of the path is foreground"))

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
