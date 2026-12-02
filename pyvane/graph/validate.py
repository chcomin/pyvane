"""Consistency checks of a graph made by pyvane, for testing and debugging the refinement."""

import networkx as nx
import numpy as np

from pyvane.graph.util import find_inconsistent_edges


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
        path = np.asarray(data["path"]).reshape(-1, center_a.shape[1])
        ends = [center_a] if a == b else [center_a, np.atleast_2d(graph.nodes[b]["center"])]
        voxels = np.vstack([ends[0], path, *ends[1:]])
        if len(np.unique(voxels, axis=0)) < len(voxels):
            problems.append(((a, b, key), "path repeats a voxel"))
    return problems


def check_graph(
        graph: nx.MultiGraph,
        bin_img: np.ndarray | None = None,
        min_inside: float = 1.0,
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
    - if ``bin_img`` is given, every node center and at least ``min_inside`` (by default all)
      of the voxels of each edge path are foreground: the graph lies in the label.

    Args:
        graph: Graph with node ``center`` and edge ``path`` and ``length`` attributes.
        bin_img: Optional binary image the graph was made from.
        min_inside: Minimum fraction of the path voxels of an edge that must be foreground.
        allow_degree_two: Do not report degree-2 nodes (e.g. on an intermediate graph).

    Returns:
        A list of (node or edge, message). Empty if the graph is valid.
    """
    problems: list[tuple[object, str]] = list(find_inconsistent_edges(graph))
    problems += find_repeated_voxels(graph)

    for u, v, key, data in graph.edges(keys=True, data=True):
        length = data.get("length")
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

    if bin_img is not None:
        fg = np.asarray(bin_img, bool)
        for n, c in graph.nodes(data="center"):
            if not fg[tuple(np.asarray(c, int))]:
                problems.append((n, "node center outside the mask"))
        for u, v, key, data in graph.edges(keys=True, data=True):
            path = np.asarray(data["path"], int).reshape(-1, fg.ndim)
            if len(path) == 0:
                continue
            inside = fg[tuple(path.T)].mean()
            if inside < min_inside:
                problems.append(((u, v, key), f"only {inside:.0%} of the path is foreground"))

    return problems
