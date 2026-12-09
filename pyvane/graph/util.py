"""Utility functions for graph processing, including path tracing and arc-length calculations."""

import heapq
import itertools
import math
from typing import Callable

import networkx as nx
import numpy as np
from numba import njit


@njit
def bresenham_3d(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Computes all integer voxel coordinates along the 3D Bresenham line between two points.

    Args:
        p1: Starting point as a 1D array of length 3 in [z, y, x] order.
        p2: Ending point as a 1D array of length 3 in [z, y, x] order.

    Returns:
        Array of shape (N, 3) containing integer voxel coordinates, including both
        endpoints.
    """
    z1, y1, x1 = p1[0], p1[1], p1[2]
    z2, y2, x2 = p2[0], p2[1], p2[2]
    
    dz = abs(z2 - z1)
    dy = abs(y2 - y1)
    dx = abs(x2 - x1)
    
    sz = 1 if z1 < z2 else -1
    sy = 1 if y1 < y2 else -1
    sx = 1 if x1 < x2 else -1
    
    max_len = max(dz, dy, dx) + 1
    line = np.zeros((max_len, 3), dtype=np.int32)
    
    if dx >= dy and dx >= dz:
        err_1 = 2 * dy - dx
        err_2 = 2 * dz - dx
        for i in range(max_len):
            line[i, 0], line[i, 1], line[i, 2] = z1, y1, x1
            if x1 == x2: 
                break
            if err_1 > 0:
                y1 += sy
                err_1 -= 2 * dx
            if err_2 > 0:
                z1 += sz
                err_2 -= 2 * dx
            err_1 += 2 * dy
            err_2 += 2 * dz
            x1 += sx
            
    elif dy >= dx and dy >= dz:
        err_1 = 2 * dx - dy
        err_2 = 2 * dz - dy
        for i in range(max_len):
            line[i, 0], line[i, 1], line[i, 2] = z1, y1, x1
            if y1 == y2: 
                break
            if err_1 > 0:
                x1 += sx
                err_1 -= 2 * dy
            if err_2 > 0:
                z1 += sz
                err_2 -= 2 * dy
            err_1 += 2 * dx
            err_2 += 2 * dz
            y1 += sy
            
    else:
        err_1 = 2 * dy - dz
        err_2 = 2 * dx - dz
        for i in range(max_len):
            line[i, 0], line[i, 1], line[i, 2] = z1, y1, x1
            if z1 == z2: 
                break
            if err_1 > 0:
                y1 += sy
                err_1 -= 2 * dz
            if err_2 > 0:
                x1 += sx
                err_2 -= 2 * dz
            err_1 += 2 * dy
            err_2 += 2 * dx
            z1 += sz
            
    return line

def line_between(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Voxels of the Bresenham line from ``start`` to ``end`` (2D or 3D), both excluded. The
    result may be empty."""
    start, end = np.asarray(start, np.int32), np.asarray(end, np.int32)
    if len(start) == 2:
        line = bresenham_3d(np.r_[0, start].astype(np.int32), np.r_[0, end].astype(np.int32))
        return line[1:-1, 1:]
    return bresenham_3d(start, end)[1:-1]


def shortest_voxel_path(
        start, is_goal: Callable[[tuple], bool], is_allowed: Callable[[tuple], bool],
        ) -> np.ndarray | None:
    """Shortest path of adjacent voxels (26-neighbors in 3D, 8 in 2D; each step weighs its
    length) from ``start`` to the nearest voxel for which ``is_goal`` holds, through voxels
    for which ``is_allowed`` holds.

    Args:
        start: Start voxel; it need not be allowed.
        is_goal: Tells whether a voxel (a tuple) ends the path.
        is_allowed: Tells whether the path may go through a voxel (a tuple).

    Returns:
        Array of shape (N, D) from the start to the goal, both included, or None if no goal
        can be reached.
    """
    start = tuple(int(c) for c in start)
    steps = [(offset, math.sqrt(sum(o * o for o in offset)))
             for offset in itertools.product((-1, 0, 1), repeat=len(start)) if any(offset)]
    distance = {start: 0.0}
    previous = {}
    queue = [(0.0, start)]
    while queue:
        dist, voxel = heapq.heappop(queue)
        if dist > distance[voxel]:
            continue
        if is_goal(voxel):
            path = [voxel]
            while path[-1] != start:
                path.append(previous[path[-1]])
            return np.array(path[::-1], np.int32)
        for offset, length in steps:
            neighbor = tuple(c + o for c, o in zip(voxel, offset))
            if dist + length < distance.get(neighbor, math.inf) and is_allowed(neighbor):
                distance[neighbor] = dist + length
                previous[neighbor] = voxel
                heapq.heappush(queue, (dist + length, neighbor))
    return None


def mask_voxel_test(mask: np.ndarray, low, high) -> Callable[[tuple], bool]:
    """Tells whether a voxel lies in the box from ``low`` to ``high`` (both included, clipped
    to the image) and in the mask."""
    low = np.maximum(np.asarray(low, int), 0)
    high = np.minimum(np.asarray(high, int), np.array(mask.shape) - 1)

    def test(voxel: tuple) -> bool:
        return all(lo <= c <= hi for c, lo, hi in zip(voxel, low, high)) and bool(mask[voxel])
    return test


def loop_erased(points: np.ndarray) -> np.ndarray:
    """The sequence of voxels without the parts that come back to a voxel: when a voxel
    appears again, the voxels since its first appearance are dropped. Consecutive voxels stay
    adjacent if they were."""
    points = np.asarray(points)
    kept, position = [], {}
    for point in map(tuple, points):
        if point in position:
            for dropped in kept[position[point] + 1:]:
                del position[dropped]
            del kept[position[point] + 1:]
        else:
            position[point] = len(kept)
            kept.append(point)
    return np.array(kept, np.int32).reshape(-1, points.shape[-1] if points.ndim == 2 else 3)


@njit
def _compute_arc_length_numba(
        path: np.ndarray, center_u: np.ndarray, center_v: np.ndarray) -> float:
    """Computes the arc-length of a path including the gaps to bounding node centers.

    Bridges the distance from ``center_u`` to the first path pixel and from the last
    path pixel to ``center_v``. Zero-pixel paths (direct node-to-node edges) are
    handled as a special case.

    Args:
        path: Array of shape (N, D) of path pixel coordinates.
        center_u: Coordinate array of length D for the source node center.
        center_v: Coordinate array of length D for the target node center.

    Returns:
        Total arc-length as a float.
    """
    D = center_u.shape[0]
    n_points = path.shape[0]
    
    # Base case: 0-pixel path (direct connection between nodes)
    if n_points == 0:
        dist_sq = 0.0
        for j in range(D):
            diff = center_u[j] - center_v[j]
            dist_sq += diff * diff
        return np.sqrt(dist_sq)
        
    length = 0.0
    
    # Distance from center_u to the start of the path
    dist_sq = 0.0
    for j in range(D):
        diff = center_u[j] - path[0, j]
        dist_sq += diff * diff
    length += np.sqrt(dist_sq)
    
    # Distance strictly along the path array
    for i in range(1, n_points):
        dist_sq = 0.0
        for j in range(D):
            diff = path[i, j] - path[i-1, j]
            dist_sq += diff * diff
        length += np.sqrt(dist_sq)
        
    # Distance from the end of the path to center_v
    dist_sq = 0.0
    for j in range(D):
        diff = path[n_points-1, j] - center_v[j]
        dist_sq += diff * diff
    length += np.sqrt(dist_sq)
        
    return length

def compute_arc_length(path: np.ndarray, u: int, v: int, graph: nx.MultiGraph) -> float:
    """Computes the arc-length of an edge, bridging the gaps to node centers.

    Edge paths are stored from the node with the smaller index to the node with the larger
    index. The nodes are therefore ordered here, so that the result does not depend on the
    order in which ``u`` and ``v`` are given.

    Args:
        path: Array of shape (N, D) of the edge's path pixel coordinates, oriented from
            ``min(u, v)`` to ``max(u, v)``.
        u: One endpoint of the edge.
        v: The other endpoint of the edge.
        graph: Graph containing node attributes; nodes must have a ``center`` attribute.

    Returns:
        Total arc-length of the edge as a float.
    """

    if u > v:
        u, v = v, u

    center_u = np.array(graph.nodes[u]["center"], dtype=np.int32)
    center_v = np.array(graph.nodes[v]["center"], dtype=np.int32)

    return _compute_arc_length_numba(path, center_u, center_v)    

def edge_length_in_pixels(graph: nx.MultiGraph, u: int, v: int, key, z_scale: float = 1.0) -> float:
    """Arc length of an edge, from one node center along the path to the other (as ``length``),
    in units of the pixel size, with a step along z counted as ``z_scale`` pixels. With
    ``z_scale`` 1 it is the stored ``length``."""
    data = graph[u][v][key]
    if z_scale == 1.0:
        return float(data["length"])
    first, last = min(u, v), max(u, v)
    n_dims = len(graph.nodes[first]["center"])
    points = np.vstack([graph.nodes[first]["center"], np.asarray(data["path"]).reshape(-1, n_dims),
                        graph.nodes[last]["center"]]).astype(float)
    points[:, 0] *= z_scale
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

def calculate_edge_lengths(graph: nx.MultiGraph) -> None:
    """Computes and assigns arc-length to every edge in the graph in-place.

    Args:
        graph: Graph whose edges are annotated with a ``length`` attribute.
    """
    for u, v, key, data in graph.edges(keys=True, data=True):
        graph[u][v][key]["length"] = compute_arc_length(data["path"], u, v, graph)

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
        path = np.asarray(data["path"])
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

        if "length" in data:
            expected = compute_arc_length(path.reshape(-1, len(c_a)), a, b, graph)
            if abs(data["length"] - expected) > length_tol:
                problems.append(
                    (edge, f"stored length {data['length']:.4f} != arc length {expected:.4f}"))

    return problems

@njit
def get_euclidean_trim_indices(
        path: np.ndarray,
        center_u: np.ndarray,
        center_v: np.ndarray,
        r_u: float,
        r_v: float,
        ) -> tuple[int, int]:
    """Computes the trim indices that exclude path segments inside junction spheres.

    Walks cumulatively from each node center along the path until the arc-length
    exceeds the respective node radius. Handles both 2D and 3D paths.

    Args:
        path: Array of shape (N, D) of path pixel coordinates.
        center_u: Coordinate array of the source node center.
        center_v: Coordinate array of the target node center.
        r_u: Radius of the source junction sphere.
        r_v: Radius of the target junction sphere.

    Returns:
        A tuple (trim_u, trim_v) of non-negative integers such that
        ``path[trim_u : N - trim_v]`` is the exposed outer path segment.
    """
    n_points = path.shape[0]
    D = path.shape[1]

    if n_points == 0:
        return 0, 0

    # --- Forward pass for trim_u ---
    trim_u = 0
    dist_u = 0.0
    
    # Distance from center_u to path[0]
    dist_sq = 0.0
    for j in range(D):
        diff = center_u[j] - path[0, j]
        dist_sq += diff * diff
    dist_u += np.sqrt(dist_sq)

    if dist_u > r_u:
        trim_u = 0
    else:
        for i in range(1, n_points):
            dist_sq = 0.0
            for j in range(D):
                diff = path[i, j] - path[i-1, j]
                dist_sq += diff * diff
            dist_u += np.sqrt(dist_sq)

            if dist_u > r_u:
                trim_u = i
                break
        else:
            trim_u = n_points # Entire path is swallowed by r_u

    # --- Backward pass for trim_v ---
    trim_v = 0
    dist_v = 0.0
    
    # Distance from center_v to path[-1]
    dist_sq = 0.0
    for j in range(D):
        diff = center_v[j] - path[n_points-1, j]
        dist_sq += diff * diff
    dist_v += np.sqrt(dist_sq)

    if dist_v > r_v:
        trim_v = 0
    else:
        for i in range(n_points - 1, 0, -1):
            dist_sq = 0.0
            for j in range(D):
                diff = path[i, j] - path[i-1, j]
                dist_sq += diff * diff
            dist_v += np.sqrt(dist_sq)

            if dist_v > r_v:
                trim_v = n_points - i
                break
        else:
            trim_v = n_points # Entire path is swallowed by r_v

    return trim_u, trim_v

def get_outer_path_radii(
        graph: nx.MultiGraph,
        u: int,
        v: int,
        key: int,
        r_u: float,
        r_v: float,
        edt_bg: np.ndarray,
        ) -> tuple[float, float]:
    """Samples mean and minimum radius statistics from the exposed outer path of an edge.

    Trims path segments inside junction spheres and queries the Euclidean distance
    transform only on the remaining exposed section.

    Args:
        graph: Graph containing node and edge attributes.
        u: Source node identifier.
        v: Target node identifier.
        key: Edge key in the multigraph.
        r_u: Radius of the source node.
        r_v: Radius of the target node.
        edt_bg: Euclidean distance transform of the background.

    Returns:
        A tuple (mean_radius, min_radius) sampled from the outer path.
    """
    path = graph[u][v][key]["path"]
    path_len = len(path)
    if path_len == 0:
        val = (r_u + r_v) / 2.0
        return val, val
    
    node_start, node_end = (u, v) if u < v else (v, u)
    r_start, r_end = (r_u, r_v) if u < v else (r_v, r_u)
        
    center_start = np.array(graph.nodes[node_start]["center"], dtype=np.int32)
    center_end = np.array(graph.nodes[node_end]["center"], dtype=np.int32)
    
    # Use exact Euclidean trimming
    trim_start, trim_end = get_euclidean_trim_indices(
        path, center_start, center_end, r_start, r_end)
    
    # If the path is entirely swallowed by the two junctions
    if trim_start + trim_end >= path_len:
        mid_idx = path_len // 2
        val = edt_bg[tuple(path[mid_idx])]
        return val, val
        
    # Sample only the exposed "core" path
    outer_path = path[trim_start : path_len - trim_end]
    edt_vals = edt_bg[tuple(outer_path.T)]
    
    return np.mean(edt_vals), np.min(edt_vals)

def map_centerline_labels_to_edges(
        labeled_volume: np.ndarray, id_cl_map: dict) -> tuple[np.ndarray, dict]:
    """Collapses per-pixel centerline labels into per-edge labels.

    Replaces each per-pixel label in ``labeled_volume`` with a single shared label for
    the entire edge, so all pixels belonging to the same edge share one ID.

    Args:
        labeled_volume: Integer array with one unique label per centerline pixel, as
            produced by ``map_foreground_to_graph``.
        id_cl_map: Mapping from per-pixel label IDs to edge and centerline-index data.

    Returns:
        A tuple (labeled_elems, id_edge_map). ``labeled_elems`` is a new integer array
        with per-edge labels. ``id_edge_map`` maps each new label ID to the
        corresponding edge identifier tuple (u, v, key).
    """

    # Create map from edge_id to list of label_ids (multiple labels usually belong to the same edge)
    edge_ids_map = {}
    for label_id, edge_data in id_cl_map.items():
        edge_id = edge_data["edge"]
        if edge_id not in edge_ids_map:
            edge_ids_map[edge_id] = []    
        edge_ids_map[edge_id].append(label_id)

    # Initialize mapping array where index == value (Nodes inherently map to themselves)
    max_id = labeled_volume.max()
    mapping = np.arange(max_id + 1, dtype=np.int32)
    
    # Find node IDs (for calculating current_id)
    ids = set(np.unique(labeled_volume).tolist())
    ids.discard(0)
    node_ids = ids - set(id_cl_map.keys())

    # Update mapping array for edges
    current_id = max(node_ids) + 1 if node_ids else 1    
    id_edge_map = {}
    
    for edge_id, label_ids in edge_ids_map.items():
        for label_id in label_ids:
            mapping[label_id] = current_id # Instant 1D update
        id_edge_map[current_id] = edge_id
        current_id += 1

    # 4. Instantly project to 3D volume
    labeled_elems = mapping[labeled_volume]

    return labeled_elems, id_edge_map

def construct_attribute_volume(
        graph: nx.MultiGraph, 
        labeled_volume: np.ndarray, 
        id_cl_map: dict | None = None,
        id_edge_map: dict | None = None, 
        edge_attr: str | None = None,
        id_node_map: dict | None = None, 
        node_attr: str | None = None, 
        ) -> np.ndarray:
    """Constructs a volume where each voxel holds the value of a graph attribute.

    Uses a lookup table indexed by ``labeled_volume`` to map each label ID to the
    specified edge or node attribute. Background voxels (label 0) are set to NaN.

    Args:
        graph: The graph containing the attribute values.
        labeled_volume: Integer array assigning each foreground voxel to a label ID.
        id_cl_map: Per-pixel centerline label map (mutually exclusive with
            ``id_edge_map``).
        id_edge_map: Per-edge label map (mutually exclusive with ``id_cl_map``).
        edge_attr: Name of the edge attribute to map. Required when ``id_edge_map`` or
            ``id_cl_map`` is provided.
        id_node_map: Per-node label map.
        node_attr: Name of the node attribute to map. Required when ``id_node_map`` is
            provided.

    Returns:
        Float32 array with the same shape as ``labeled_volume`` where each voxel holds
        the attribute value of its assigned graph element, or NaN for background.

    Raises:
        ValueError: If required arguments are missing or mutually exclusive arguments
            are both provided.
    """
    
    if id_node_map is None and id_edge_map is None and id_cl_map is None:
        raise ValueError("At least one of id_node_map, id_edge_map, or id_cl_map must be provided.")
    
    if id_cl_map is not None and id_edge_map is not None:
        raise ValueError("id_cl_map and id_edge_map are mutually exclusive.")
    
    if id_node_map is not None and node_attr is None:
        raise ValueError("node_attr must be specified if id_node_map is provided.")
    
    if (id_edge_map is not None or id_cl_map is not None) and edge_attr is None:
        raise ValueError("edge_attr must be specified if id_edge_map or id_cl_map is provided.")
    
    # Build a lookup table up to the max ID found in the volume
    max_id = max(
        max(id_map) for id_map in [id_node_map, id_edge_map, id_cl_map] if id_map is not None
        )
    
    lookup = np.zeros(max_id + 1, dtype=np.float32)

    # Set Background to NaN
    lookup[:] = np.nan

    if id_node_map is not None:
        for label_id, node_id in id_node_map.items():
            val = graph.nodes[node_id][node_attr]
            lookup[label_id] = val

    if id_edge_map is not None:
        for label_id, edge_data in id_edge_map.items():
            u, v, key = edge_data
            val = graph[u][v][key][edge_attr]            
            lookup[label_id] = val

    elif id_cl_map is not None:
        for label_id, edge_data in id_cl_map.items():
            u, v, key = edge_data["edge"]
            idx = edge_data["abs_idx"]
            val = graph[u][v][key][edge_attr][idx]
            lookup[label_id] = val

    # Project it to the full 3D volume
    attribute_volume = lookup[labeled_volume]

    return attribute_volume

def oriented_points(graph: nx.MultiGraph, u, v, k, start) -> np.ndarray:
    """The voxels of edge (u, v, k) from node ``start`` to the other node, both centers included
    (2D or 3D)."""
    data = graph.edges[u, v, k]
    other = v if start == u else u
    a = np.asarray(graph.nodes[start]["center"], float)
    b = np.asarray(graph.nodes[other]["center"], float)
    path = np.asarray(data.get("path", np.zeros((0, len(a)))), float).reshape(-1, len(a))
    if len(path) and np.linalg.norm(path[0] - a) > np.linalg.norm(path[-1] - a):
        path = path[::-1]
    return np.vstack([a, path, b])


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
