"""Changes to a graph in place that keep pyvane's path conventions (``pyvane.graph.paths``):
merging degree-2 nodes, adding an edge along a path, the edge lengths and node radii, and the
conversion to a simple graph."""

import networkx as nx
import numpy as np

from pyvane.graph.paths import compute_arc_length, get_euclidean_trim_indices, loop_erased, scalar


def merge_degree_two_nodes(graph: nx.MultiGraph, keep_rings: bool = True) -> bool:
    """Iteratively removes all degree-2 nodes by merging them into their incident edges.

    Each removal concatenates the two incident paths through the degree-2 node's center,
    respecting path orientation, and drops the parts that come back to a voxel
    (``loop_erased``). Repeats until no degree-2 nodes remain.

    Args:
        graph: The graph to simplify in-place.
        keep_rings: If True, isolated self-loop nodes (pure rings) are preserved.

    Returns:
        True if at least one node was removed, False if the graph was unchanged.
    """

    graph_changed = False
    iteration_changed = True
    
    while iteration_changed:
        iteration_changed = False

        deg_2_nodes = [n for n in graph.nodes() if graph.degree(n) == 2]

        for n in deg_2_nodes:
            if n not in graph or graph.degree(n) != 2:
                continue

            # Check for pure isolated ring 
            if graph.number_of_edges(n, n) == 1 and len(list(graph.neighbors(n))) == 1:
                if not keep_rings:
                    graph.remove_node(n) # Remove the node and its self-loop edge
                    graph_changed = True
                    iteration_changed = True
                continue # Skip merging for this node since it's a pure ring

            edges = list(graph.edges(n, keys=True, data=True))
            
            # Since degree is 2 and it's not a single self-loop, there must be exactly 2 
            # distinct edges.
            _, u, _, d1 = edges[0]
            _, w, _, d2 = edges[1]

            path1 = d1["path"]
            path2 = d2["path"]
            
            # center_n needs an expanded dimension to vstack cleanly
            center_n = np.atleast_2d(graph.nodes[n]["center"])

            # Orient path1 so it strictly flows u -> n
            ordered_path1 = path1 if u < n else path1[::-1]

            # Orient path2 so it strictly flows n -> w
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

            # Rule: Path must flow from min(node_index) to max(node_index)
            if u > w:
                new_path = new_path[::-1]

            # Calculate the new accumulated length and add the edge
            new_length = compute_arc_length(new_path, min(u, w), max(u, w), graph)
            graph.add_edge(
                scalar(u), scalar(w), path=new_path.astype(np.int32), length=scalar(new_length))

            # Deleting the node automatically deletes the two old edges
            graph.remove_node(n)

            graph_changed = True
            iteration_changed = True

    return graph_changed


def to_simple_graph(graph: nx.MultiGraph) -> None:
    """Turns a multigraph into a simple graph in-place: every self-loop is removed and, for
    each pair of nodes joined by several edges, only the longest edge is kept.

    This is a conversion for analyses that need a simple graph, not a refinement heuristic:
    the removed edges may be real vessels (e.g. two vessels joining the same junctions).
    Degree-2 nodes left by the removals are merged into their edges.

    Args:
        graph: The graph to modify in-place.
    """
    graph.remove_edges_from(list(nx.selfloop_edges(graph, keys=True)))
    pairs = {(min(u, v), max(u, v)) for u, v in graph.edges() if graph.number_of_edges(u, v) > 1}
    for u, v in pairs:
        keys = sorted(graph[u][v], key=lambda key: graph[u][v][key]["length"], reverse=True)
        graph.remove_edges_from([(u, v, key) for key in keys[1:]])
    merge_degree_two_nodes(graph, keep_rings=False)


def add_path_edge(graph: nx.MultiGraph, u, v, points_from_u: np.ndarray, **attrs) -> None:
    """Adds edge (u, v) whose path (the voxels between the two centers) is given from u, with
    pyvane's conventions: the path is stored from the node of smaller id to the larger one, and
    ``length`` is the arc length of the centers joined by the path. Every step that adds edges
    must follow them: other functions (e.g. the degree-2 merge) rely on the path's direction."""
    ndim = len(graph.nodes[u]["center"])
    path = np.asarray(points_from_u).reshape(-1, ndim).astype(int)
    chain = np.vstack([np.asarray(graph.nodes[u]["center"], float), path,
                       np.asarray(graph.nodes[v]["center"], float)])
    attrs["length"] = float(np.linalg.norm(np.diff(chain, axis=0), axis=1).sum())
    if v < u:
        path = path[::-1]
    graph.add_edge(u, v, path=path, **attrs)


def set_edge_lengths(graph: nx.MultiGraph) -> None:
    """Computes and assigns arc-length to every edge in the graph in-place.

    Args:
        graph: Graph whose edges are annotated with a ``length`` attribute.
    """
    for u, v, key, data in graph.edges(keys=True, data=True):
        graph[u][v][key]["length"] = compute_arc_length(data["path"], u, v, graph)


def set_node_radii(graph: nx.MultiGraph, edt_bg: np.ndarray) -> None:
    """Calculates and stores radius and trim information for all nodes and edges.

    For each node, the Euclidean distance transform value at the node's center is
    stored as ``radius``. For each edge, the indices at which the path exits the
    bounding junction spheres are stored as ``trim_amount``, along with the
    exposed ``outer_length``.

    Args:
        graph: The graph to annotate in-place. Nodes must have a ``center`` attribute
            and edges must have a ``path`` attribute.
        edt_bg: Euclidean distance transform of the background, with the same spatial
            shape as the original image.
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
            
        # Enforce min -> max ordering to perfectly align with the path array
        node_start, node_end = (u, v) if u < v else (v, u)
        
        # Determine the effective trimming radius (0.0 if not a junction)
        r_start = graph.nodes[node_start]["radius"] if graph.degree(node_start) > 2 else 0.0
        r_end = graph.nodes[node_end]["radius"] if graph.degree(node_end) > 2 else 0.0
        
        center_start = np.array(graph.nodes[node_start]["center"], dtype=np.int32)
        center_end = np.array(graph.nodes[node_end]["center"], dtype=np.int32)
        
        trim_start, trim_end = get_euclidean_trim_indices(
            path, center_start, center_end, r_start, r_end
        )
        
        # Store the indices on the edge dictionary
        data["trim_amount"] = (int(trim_start), int(trim_end))
        data["outer_length"] = max(0.0, float(path_len - r_start - r_end))
