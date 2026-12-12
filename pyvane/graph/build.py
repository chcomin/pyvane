"""Construction of the graph of a skeleton."""

import networkx as nx
import numpy as np
from numba import njit, prange
from scipy.ndimage import binary_dilation, generate_binary_structure, label

from pyvane.graph.edit import merge_degree_two_nodes, set_edge_lengths
from pyvane.graph.paths import line_between, scalar, shortest_voxel_path
from pyvane.volume import as_volume


def build(skeleton, spacing=None, keep_rings: bool = True) -> nx.MultiGraph:
    """The graph of a skeleton, before any refinement.

    Every branch of the skeleton becomes an edge. The voxels where branches meet often form a small
    cluster rather than a single voxel; each cluster becomes one node, placed on the cluster's voxel
    nearest the mean position of its voxels. Nodes left with exactly two edges are then merged
    into a single edge. No heuristic runs here: the artifacts of the skeleton are removed
    afterwards by ``pyvane.refinement``.

    The graph is a networkx ``MultiGraph``, since two nodes can be joined by several edges and an
    edge can join a node to itself. Each node has a ``center``, the voxel that represents it, and
    ``skeleton_voxels``, the skeleton voxels it replaces. Each edge has a ``skeleton_path``, the
    skeleton voxels between the two node centers, excluding the centers and ordered from the node
    with the smaller index to the other, and a ``skeleton_length_vox``, the length in voxels of the
    line from one center along the path to the other center. The dictionary ``graph.graph`` records
    the number of dimensions (``ndim``), the voxel size (``spacing``) and its unit (``unit``), the
    axial correction of the measures (``axial_correction``) and the shape of the image
    (``image_shape``).

    Args:
        skeleton: The skeleton, a binary array or a Volume, in 2D or 3D.
        spacing: The voxel size, for an array (default: 1 along every axis).
        keep_rings: Whether isolated loops, skeleton components with no junction, are kept.
    """
    vol = as_volume(skeleton, spacing)
    graph = _remove_clusters(_graph_from_skeleton(vol.data, keep_rings=keep_rings), remove_degree_two=True,
                             keep_rings=keep_rings)
    graph.graph.update({"ndim": vol.ndim, "spacing": vol.spacing, "unit": vol.unit,
                        "axial_correction": vol.axial_correction})
    return graph


@njit(parallel=True)
def classify_voxels(img_padded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classifies voxels in a 3D binary skeleton into node (V) and path (P) types.

    A path voxel has exactly two neighbors that are not adjacent to each other. All other
    foreground voxels are classified as node voxels.

    Args:
        img_padded: 3D binary array padded by 1 on all sides to avoid boundary checks.

    Returns:
        A tuple (mask_P, mask_V) of boolean arrays with the same shape as ``img_padded``.
        ``mask_P`` marks path voxels and ``mask_V`` marks node voxels.
    """
    Z, Y, X = img_padded.shape
    mask_V = np.zeros_like(img_padded, dtype=np.bool_)
    mask_P = np.zeros_like(img_padded, dtype=np.bool_)
    
    offsets = np.zeros((26, 3), dtype=np.int32)
    idx = 0
    for dz in range(-1, 2):
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                offsets[idx, 0] = dz
                offsets[idx, 1] = dy
                offsets[idx, 2] = dx
                idx += 1
                
    for z in prange(1, Z - 1):
        for y in range(1, Y - 1):
            for x in range(1, X - 1):
                if not img_padded[z, y, x]:
                    continue
                
                neighbors_z = np.zeros(26, dtype=np.int32)
                neighbors_y = np.zeros(26, dtype=np.int32)
                neighbors_x = np.zeros(26, dtype=np.int32)
                count = 0
                
                for i in range(26):
                    dz, dy, dx = offsets[i]
                    nz, ny, nx = z + dz, y + dy, x + dx
                    if img_padded[nz, ny, nx]:
                        neighbors_z[count] = nz
                        neighbors_y[count] = ny
                        neighbors_x[count] = nx
                        count += 1
                
                if count != 2:
                    mask_V[z, y, x] = True
                else:
                    # Check if the two neighbors are adjacent to each other
                    dz = abs(neighbors_z[0] - neighbors_z[1])
                    dy = abs(neighbors_y[0] - neighbors_y[1])
                    dx = abs(neighbors_x[0] - neighbors_x[1])
                    
                    if max(dz, dy, dx) <= 1: # Chebyshev distance <= 1 means adjacent
                        mask_V[z, y, x] = True
                    else:
                        mask_P[z, y, x] = True
                        
    return mask_P, mask_V


@njit
def trace_path(path_coords: np.ndarray) -> np.ndarray:
    """Traces an unordered array of path coordinates into an ordered sequence.

    Finds an endpoint (degree-1 voxel) and walks the chain to produce a sorted
    coordinate array from one end to the other.

    Args:
        path_coords: Array of shape (N, 3) containing unordered path voxel coordinates.

    Returns:
        Array of shape (N, 3) with the same coordinates reordered along the path.
    """
    n_points = path_coords.shape[0]
    if n_points <= 1:
        return path_coords
        
    # Find the endpoint by checking degrees within this specific segment
    degrees = np.zeros(n_points, dtype=np.int32)
    for i in range(n_points):
        for j in range(i + 1, n_points):
            dz = abs(path_coords[i, 0] - path_coords[j, 0])
            dy = abs(path_coords[i, 1] - path_coords[j, 1])
            dx = abs(path_coords[i, 2] - path_coords[j, 2])
            if max(dz, dy, dx) <= 1:
                degrees[i] += 1
                degrees[j] += 1
                
    # Start at the first point with exactly 1 neighbor
    start_idx = 0
    for i in range(n_points):
        if degrees[i] == 1:
            start_idx = i
            break
            
    ordered = np.zeros_like(path_coords)
    visited = np.zeros(n_points, dtype=np.bool_)
    
    curr_idx = start_idx
    ordered[0] = path_coords[curr_idx]
    visited[curr_idx] = True
    
    for step in range(1, n_points):
        for j in range(n_points):
            if not visited[j]:
                dz = abs(path_coords[curr_idx, 0] - path_coords[j, 0])
                dy = abs(path_coords[curr_idx, 1] - path_coords[j, 1])
                dx = abs(path_coords[curr_idx, 2] - path_coords[j, 2])
                
                if max(dz, dy, dx) <= 1:
                    ordered[step] = path_coords[j]
                    visited[j] = True
                    curr_idx = j
                    break
                    
    return ordered


def group_coordinates_by_label(labels: np.ndarray) -> dict[int, np.ndarray]:
    """Extracts voxel coordinates for each labelled region in a single pass.

    Args:
        labels: 3D integer array where each non-zero voxel value identifies its label.

    Returns:
        Dictionary mapping each label ID to an (N, 3) array of voxel coordinates.
    """
    flat_indices = np.flatnonzero(labels)
    
    valid_labels = labels.ravel()[flat_indices]
    
    sort_order = np.argsort(valid_labels)
    sorted_labels = valid_labels[sort_order]
    sorted_flat_indices = flat_indices[sort_order]
    
    _, split_indices = np.unique(sorted_labels, return_index=True)
    
    grouped_flat_indices = np.split(sorted_flat_indices, split_indices[1:])
    unique_labels = sorted_labels[split_indices]
    
    shape = labels.shape
    grouped_coords = {}
    for label_id, flat_idx_array in zip(unique_labels, grouped_flat_indices):
        coords = np.column_stack(np.unravel_index(flat_idx_array, shape))
        grouped_coords[label_id] = coords
        
    return grouped_coords


def _graph_from_skeleton(skel_img: np.ndarray, keep_rings: bool = True) -> nx.MultiGraph:
    """Extracts an exact MultiGraph from a binary skeleton image.

    Classifies skeleton voxels into nodes and paths, traces each path component, and
    connects them to form graph edges. Handles both 2D and 3D arrays.

    Args:
        skel_img: 2D or 3D binary skeleton array.
        keep_rings: If True, isolated loops with no junction voxels are preserved as
            self-loop edges. If False, these ring components are removed.

    Returns:
        A MultiGraph representing the skeleton topology. Each node has a
        ``skeleton_voxels`` attribute with the coordinates of its voxels and each edge has a
        ``skeleton_path`` attribute with ordered voxel coordinates.
    """

    image_shape = skel_img.shape
    is_2d = skel_img.ndim == 2
    if is_2d:
        skel_img = skel_img[np.newaxis, ...] # Promote to 3D
        
    img_padded = np.pad(skel_img, 1, mode="constant", constant_values=0)
    
    mask_P_padded, mask_V_padded = classify_voxels(img_padded)
    
    mask_P = mask_P_padded[1:-1, 1:-1, 1:-1]
    mask_V = mask_V_padded[1:-1, 1:-1, 1:-1]
    
    struct_26 = generate_binary_structure(3, 3)

    # A path component that touches no node voxel is an isolated ring: one of its voxels becomes
    # a node, so that the ring becomes an edge from that node to itself.
    labels_P, num_P = label(mask_P, structure=struct_26) # type: ignore
    if num_P > 0:
        dilated_V = binary_dilation(mask_V, structure=struct_26)
        node_coords_dict = group_coordinates_by_label(labels_P)
        for _, coords in node_coords_dict.items():
            if not np.any(dilated_V[tuple(coords.T)]):
                if keep_rings:
                    first_voxel = coords[0]
                    mask_V[tuple(first_voxel)] = True
                    mask_P[tuple(first_voxel)] = False
                else:
                    mask_P[tuple(coords.T)] = False
                
    labels_V, _ = label(mask_V, structure=struct_26) # type: ignore
    labels_P, _ = label(mask_P, structure=struct_26) # type: ignore
    
    graph = nx.MultiGraph()
    graph.graph = {
        "image_shape": image_shape,
    }
    
    node_coords_dict = group_coordinates_by_label(labels_V)
    for label_id, node_coords in node_coords_dict.items():
        if is_2d:
            node_coords = node_coords[:, 1:] # Drop Z coordinate for 2D
        
        graph.add_node(scalar(label_id), skeleton_voxels=node_coords.astype(np.int32))

    label_shape: tuple[int, int, int] = labels_V.shape # type: ignore
        
    # Each path component becomes an edge between the nodes its two ends touch
    path_coords_dict = group_coordinates_by_label(labels_P)
    for _, path_coords in path_coords_dict.items():
        ordered_path = trace_path(path_coords)
        
        end_A = ordered_path[0]
        end_B = ordered_path[-1]
        
        # Look at the 26-neighborhood of the endpoints in labels_V
        neighbors_A = []
        neighbors_B = []
        for dz in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    nzA, nyA, nxA = end_A[0]+dz, end_A[1]+dy, end_A[2]+dx
                    if (
                        0 <= nzA < label_shape[0] and 
                        0 <= nyA < label_shape[1] and 
                        0 <= nxA < label_shape[2]
                        ):
                        val_A = labels_V[nzA, nyA, nxA]
                        if val_A > 0: 
                            neighbors_A.append(val_A)
                        
                    nzB, nyB, nxB = end_B[0]+dz, end_B[1]+dy, end_B[2]+dx
                    if (
                        0 <= nzB < label_shape[0] and 
                        0 <= nyB < label_shape[1] and 
                        0 <= nxB < label_shape[2]
                        ):
                        val_B = labels_V[nzB, nyB, nxB]
                        if val_B > 0: 
                            neighbors_B.append(val_B)

        if not neighbors_A:
            raise ValueError(f"Start of path coords {ordered_path} do touch any nodes")
        
        if not neighbors_B:
            raise ValueError(f"End of path coords {ordered_path} do touch any nodes")
        
        neighbors = set(neighbors_A + neighbors_B)

        if len(neighbors) > 2:
            raise ValueError(
                f"Path coords {ordered_path} do not touch exactly one or two nodes")
        
        neighbors = list(neighbors)
        if len(neighbors) == 1:
            # Pure ring case: both endpoints touch the same node
            node_A = node_B = neighbors[0]
        elif len(path_coords) == 1:
            # Single-voxel path with two neighbors, node_A and node_B are arbitrarily assigned
            node_A, node_B = neighbors
        else:
            # Multi-voxel path with two neighbors
            node_A, node_B = neighbors_A[0], neighbors_B[0]
        
        # paths are stored from the node of smaller index
        if node_A > node_B:
            node_A, node_B = node_B, node_A
            ordered_path = ordered_path[::-1] # Reverse path to match node order
            
        if is_2d:
            ordered_path = ordered_path[:, 1:]
            
        graph.add_edge(scalar(node_A), scalar(node_B), skeleton_path=ordered_path.astype(np.int32))

    return graph


def _cluster_center(voxels: np.ndarray) -> np.ndarray:
    """The voxel of a node cluster nearest the mean of its voxels (a voxel of the skeleton)."""
    offsets = voxels - voxels.mean(axis=0)
    return voxels[np.argmin((offsets ** 2).sum(axis=1))].astype(np.int32)


def _path_in_cluster(voxels: np.ndarray, center: np.ndarray, path_end: np.ndarray,
                     avoid: frozenset = frozenset()) -> np.ndarray:
    """Voxels from the center of a node cluster (excluded) to the cluster voxel next to
    ``path_end`` (included), along the shortest path through the cluster, avoiding the voxels
    in ``avoid`` if possible. Empty if the center is next to ``path_end``. If no cluster voxel
    is next to ``path_end`` (a graph not made by ``_graph_from_skeleton``), the straight line.
    """
    cluster = set(map(tuple, voxels.tolist()))
    end = tuple(int(c) for c in path_end)

    def next_to_end(voxel):
        return max(abs(a - b) for a, b in zip(voxel, end)) == 1

    for allowed in (cluster - avoid, cluster):
        path = shortest_voxel_path(center, next_to_end, allowed.__contains__)
        if path is not None:
            return path[1:]
    return line_between(center, path_end)


def _remove_clusters(
        full_graph: nx.MultiGraph, 
        remove_degree_two: bool = True, 
        keep_rings: bool = True
        ) -> nx.MultiGraph:
    """Collapses multi-voxel node clusters to single center nodes.

    The center of a node is the voxel of its cluster nearest the mean of the cluster voxels,
    and each edge is joined to it by the shortest path through the cluster voxels (the two
    ends of a self-loop by different voxels where the cluster allows). The graph then lies on
    the skeleton. Optionally merges any resulting degree-2 nodes.

    Args:
        full_graph: The raw graph produced by ``_graph_from_skeleton``.
        remove_degree_two: If True, degree-2 nodes are merged into their incident edges
            after cluster collapse.
        keep_rings: If True, isolated loop nodes are preserved during degree-2 removal.

    Returns:
        A new MultiGraph with a ``center`` attribute on every node and a ``length``
        attribute on every edge.
    """
    graph = full_graph.copy()

    for node, data in graph.nodes(data=True):
        graph.nodes[node]["center"] = _cluster_center(np.asarray(data["skeleton_voxels"]))

    for u, v, key, data in graph.edges(keys=True, data=True):
        path = np.asarray(data["skeleton_path"], np.int32)
        center_u, center_v = graph.nodes[u]["center"], graph.nodes[v]["center"]
        if len(path) == 0:
            # not made by _graph_from_skeleton (two clusters are never adjacent there)
            graph[u][v][key]["skeleton_path"] = line_between(center_u, center_v)
            continue
        path = path.reshape(-1, len(center_u))
        start = _path_in_cluster(graph.nodes[u]["skeleton_voxels"], center_u, path[0])
        used = frozenset(map(tuple, start.tolist())) if u == v else frozenset()
        end = _path_in_cluster(graph.nodes[v]["skeleton_voxels"], center_v, path[-1], avoid=used)
        graph[u][v][key]["skeleton_path"] = np.vstack([start, path, end[::-1]]).astype(np.int32)

    set_edge_lengths(graph)

    if remove_degree_two:
        merge_degree_two_nodes(graph, keep_rings = keep_rings)
        
    return graph
