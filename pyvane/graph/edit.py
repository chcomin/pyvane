"""Changes made to a graph in place that keep pyvane's conventions for edges (see
``pyvane.graph.build``): merging nodes of degree two, adding an edge along a path, setting the edge
lengths and node radii, and converting to a simple graph.
"""

import networkx as nx
import numpy as np

from pyvane.graph.paths import compute_arc_length, get_euclidean_trim_indices, loop_erased, scalar


def merge_degree_two_nodes(graph: nx.MultiGraph, keep_rings: bool = True) -> bool:
    """Merges every node of degree two into a single edge, in place, until none is left.

    The two paths of the node are joined through the node's center, keeping the stored orientation
    of paths, and the parts of the joined path that come back to a voxel already visited are dropped
    (``loop_erased``).

    Args:
        graph: The graph, changed in place.
        keep_rings: Whether a node whose only edge is a loop to itself is kept. Such a node stands
            for an isolated ring and has degree two in networkx.

    Returns:
        Whether any node was merged.
    """

    graph_changed = False
    iteration_changed = True
    
    while iteration_changed:
        iteration_changed = False

        deg_2_nodes = [n for n in graph.nodes() if graph.degree(n) == 2]

        for n in deg_2_nodes:
            if n not in graph or graph.degree(n) != 2:
                continue

            if graph.number_of_edges(n, n) == 1 and len(list(graph.neighbors(n))) == 1:
                if not keep_rings:
                    graph.remove_node(n) # Remove the node and its self-loop edge
                    graph_changed = True
                    iteration_changed = True
                continue # Skip merging for this node since it's a pure ring

            edges = list(graph.edges(n, keys=True, data=True))
            
            _, u, _, d1 = edges[0]
            _, w, _, d2 = edges[1]

            path1 = d1["path"]
            path2 = d2["path"]
            
            center_n = np.atleast_2d(graph.nodes[n]["center"])

            ordered_path1 = path1 if u < n else path1[::-1]

            ordered_path2 = path2 if n < w else path2[::-1]

            # Stack into a single continuous path: u -> n -> w, without the parts that come
            # back to a voxel (the two paths may leave n the same way)
            n_dims = center_n.shape[1]
            chain = np.vstack([graph.nodes[u]["center"], ordered_path1.reshape(-1, n_dims),
                               center_n, ordered_path2.reshape(-1, n_dims),
                               graph.nodes[w]["center"]])
            if u == w:
                new_path = loop_erased(chain[:-1])[1:]
            else:
                new_path = loop_erased(chain)[1:-1]

            # paths are stored from the node of smaller index
            if u > w:
                new_path = new_path[::-1]

            new_length = compute_arc_length(new_path, min(u, w), max(u, w), graph)
            graph.add_edge(
                scalar(u), scalar(w), path=new_path.astype(np.int32), length=scalar(new_length))

            graph.remove_node(n)

            graph_changed = True
            iteration_changed = True

    return graph_changed


def to_simple_graph(graph: nx.MultiGraph) -> None:
    """Turns a multigraph into a simple graph, in place: every edge from a node to itself is removed
    and, of the edges joining the same two nodes, only the longest is kept. The nodes left with two
    edges are then merged.

    This is a conversion for analyses that need a simple graph, not a refinement step: the edges it
    removes may be real vessels, such as two vessels that join the same two junctions.
    """
    graph.remove_edges_from(list(nx.selfloop_edges(graph, keys=True)))
    pairs = {(min(u, v), max(u, v)) for u, v in graph.edges() if graph.number_of_edges(u, v) > 1}
    for u, v in pairs:
        keys = sorted(graph[u][v], key=lambda key: graph[u][v][key]["length"], reverse=True)
        graph.remove_edges_from([(u, v, key) for key in keys[1:]])
    merge_degree_two_nodes(graph, keep_rings=False)


def add_path_edge(graph: nx.MultiGraph, u, v, points_from_u: np.ndarray, **attrs) -> None:
    """Adds the edge (u, v) along a path given from ``u``, following pyvane's conventions: the path
    is stored from the node of smaller index to the other, and ``length`` is the length of the line
    from one center along the path to the other center. Steps that add edges must use it, because
    other functions, such as the merging of nodes of degree two, rely on the path's orientation.

    Args:
        graph: The graph, changed in place.
        u: The node the path starts next to.
        v: The node the path ends next to.
        points_from_u: The voxels between the two centers, ordered from ``u``.
        **attrs: Other attributes of the edge.
    """
    ndim = len(graph.nodes[u]["center"])
    path = np.asarray(points_from_u).reshape(-1, ndim).astype(int)
    chain = np.vstack([np.asarray(graph.nodes[u]["center"], float), path,
                       np.asarray(graph.nodes[v]["center"], float)])
    attrs["length"] = float(np.linalg.norm(np.diff(chain, axis=0), axis=1).sum())
    if v < u:
        path = path[::-1]
    graph.add_edge(u, v, path=path, **attrs)


def set_edge_lengths(graph: nx.MultiGraph) -> None:
    """Sets the ``length`` of every edge, in place: the length in voxels of the line from one node
    center along the path to the other center.
    """
    for u, v, key, data in graph.edges(keys=True, data=True):
        graph[u][v][key]["length"] = compute_arc_length(data["path"], u, v, graph)


def set_node_radii(graph: nx.MultiGraph, edt_bg: np.ndarray) -> None:
    """Sets, in place, the radius of every node and the parts of every edge that lie inside the
    junctions at its ends.

    Each node gets ``radius``, the distance of its center to the background. Each edge gets
    ``trim_amount``, the number of path voxels at each end that lie inside the sphere of the
    junction there (a sphere of the junction's radius; the ends of a leaf are not trimmed), and
    ``outer_length``, the length of the path minus those two radii.

    Args:
        graph: The graph, changed in place.
        edt_bg: The distance of each label voxel to the background.
    """

    for n in graph.nodes():
        center = tuple(graph.nodes[n]["center"])
        graph.nodes[n]["radius"] = float(edt_bg[center])
        
    for u, v, _, data in graph.edges(keys=True, data=True):
        path = data["path"]
        path_len = len(path)
        
        if path_len == 0:
            data["trim_amount"] = (0, 0)
            data["outer_length"] = 0.0
            continue
            
        node_start, node_end = (u, v) if u < v else (v, u)
        
        # Determine the effective trimming radius (0.0 if not a junction)
        r_start = graph.nodes[node_start]["radius"] if graph.degree(node_start) > 2 else 0.0
        r_end = graph.nodes[node_end]["radius"] if graph.degree(node_end) > 2 else 0.0
        
        center_start = np.array(graph.nodes[node_start]["center"], dtype=np.int32)
        center_end = np.array(graph.nodes[node_end]["center"], dtype=np.int32)
        
        trim_start, trim_end = get_euclidean_trim_indices(
            path, center_start, center_end, r_start, r_end
        )
        
        data["trim_amount"] = (int(trim_start), int(trim_end))
        data["outer_length"] = max(0.0, float(path_len - r_start - r_end))
