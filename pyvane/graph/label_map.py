"""Assignment of the voxels of a label to the edges and junctions of its refined graph, and the
images made from that assignment.
"""

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import watershed

from pyvane.graph.paths import get_euclidean_trim_indices
from pyvane.volume import as_volume


def map_label_to_centerline(
        graph: nx.MultiGraph,
        label,
        removed_paths: list[np.ndarray] | None = None,
        junctions: bool = False,
        compactness: float = 0.1,
        ) -> tuple[np.ndarray, dict, dict]:
    """Assigns every voxel of the label to the nearest centerline voxel of the refined graph,
    measured along the label.

    Every voxel of every edge's path is given its own id and used as a seed of a watershed of the
    label's distance transform (flooding from the centerline outwards to the label's surface), so
    each label voxel receives the id of the centerline voxel it is closest to through the label: a
    geodesic Voronoi partition of the label. With ``junctions``, the voxels around each junction
    (node of degree three or more) get the junction's id instead, and the edge paths are seeded only
    outside the junctions, taken as spheres whose radius is the junction center's distance to the
    background. The paths the refinement removed are seeded with an id that is set to 0 at the end,
    so that the voxels around a removed spur are not given to the vessel next to it.

    Args:
        graph: The refined graph.
        label: The binary label the graph was made from, an array or a Volume.
        removed_paths: The skeleton paths the refinement removed (``RefineResult.removed_paths`` or
            ``Extraction.removed_paths``).
        junctions: Whether the voxels of the junctions get their own ids.
        compactness: The compactness of the watershed (``skimage.segmentation.watershed``).

    Returns:
        The image of ids, which is 0 outside the label and around removed paths; ``id_cl_map``,
        which maps an id to its centerline voxel as ``{"edge": (u, v, key), "abs_idx": index in the
        path, "outer_idx": index counted from the end of the junction, "coord": voxel}``; and
        ``id_node_map``, which maps an id to its junction node (empty without ``junctions``).
    """
    bin_img = np.asarray(as_volume(label).data, bool)
    edt_bg = distance_transform_edt(bin_img)
    edges_only = not junctions
    junction_radius = {n: float(edt_bg[tuple(graph.nodes[n]["center"])]) if graph.degree(n) > 2 else 0.0
                       for n in graph.nodes}

    # TODO: id_cl_map has more ids than marker_volume because there are graph paths passing on the 
    # same pixels. This means that some pixels in id_cl_map do not have a marker in marker_volume. 
    # Need to verify that this is a problem for the downstream processing.
    # TODO: marker_volume has more ids than labeled_volume because the watershed algorithm removes
    # some ids. Need to verify that this is a problem for the downstream processing.
    marker_volume = np.zeros_like(bin_img, dtype=np.int32)
    
    id_node_map = {}
    id_cl_map = {}
    
    REMOVED_ID = -1
    
    if removed_paths:
        for path_removed in removed_paths:
            if len(path_removed) > 0:
                marker_volume[tuple(path_removed.T)] = REMOVED_ID
                
    current_id = 1
    
    node_to_id = {}
    
    if not edges_only:
        for n in graph.nodes():
            if graph.degree(n) > 2:
                id_node_map[current_id] = n
                node_to_id[n] = current_id
                
                center = tuple(graph.nodes[n]["center"])
                marker_volume[center] = current_id
                current_id += 1
            
    for u, v, key, data in graph.edges(keys=True, data=True):
        path = data["path"]
        path_len = len(path)
        
        if path_len == 0:
            continue
            
        node_start, node_end = (u, v) if u < v else (v, u)
        edge_id = (node_start, node_end, key)
        
        if edges_only:
            trim_start, trim_end = 0, 0
        else:
            trim_start, trim_end = get_euclidean_trim_indices(
                np.asarray(path), np.asarray(graph.nodes[node_start]["center"], np.int32),
                np.asarray(graph.nodes[node_end]["center"], np.int32),
                junction_radius[node_start], junction_radius[node_end])

        # The junctions cover the whole path: each half of it goes to the junction at its end
        if trim_start + trim_end >= path_len:
            mid_idx = path_len // 2
            if graph.degree(node_start) > 2 and mid_idx > 0:
                marker_volume[tuple(path[:mid_idx].T)] = node_to_id[node_start]
            if graph.degree(node_end) > 2:
                marker_volume[tuple(path[mid_idx:].T)] = node_to_id[node_end]
                
        # The parts of the path inside the junctions go to the junctions
        else:
            if trim_start > 0 and graph.degree(node_start) > 2:
                marker_volume[tuple(path[:trim_start].T)] = node_to_id[node_start]
            if trim_end > 0 and graph.degree(node_end) > 2:
                marker_volume[tuple(path[path_len - trim_end:].T)] = node_to_id[node_end]
            
            # Each voxel of the path outside the junctions gets its own id, mapped to its index in
            # the path
            for i in range(trim_start, path_len - trim_end):
                coord = tuple(path[i].tolist())
                marker_volume[coord] = current_id
                id_cl_map[current_id] = {
                    "edge": edge_id,
                    "abs_idx": i,                 
                    "outer_idx": i - trim_start,  
                    "coord": coord                
                }
                current_id += 1

    topography = -edt_bg
    labeled_volume = watershed(
        topography, marker_volume, mask=bin_img, connectivity=3, compactness=compactness) # type: ignore
    
    labeled_volume[labeled_volume == REMOVED_ID] = 0

    return labeled_volume, id_cl_map, id_node_map


def centerline_map_to_edges(
        labeled_volume: np.ndarray, id_cl_map: dict) -> tuple[np.ndarray, dict]:
    """Replaces the ids of the centerline voxels, as given by ``map_label_to_centerline``, by one id
    per edge, so that all the voxels assigned to an edge share an id. Junction ids are kept.

    Args:
        labeled_volume: The image of ids from ``map_label_to_centerline``.
        id_cl_map: The map from ids to centerline voxels from ``map_label_to_centerline``.

    Returns:
        The image of edge ids, and ``id_edge_map``, which maps each new id to its edge (u, v, key).
    """

    edge_ids_map = {}
    for label_id, edge_data in id_cl_map.items():
        edge_id = edge_data["edge"]
        if edge_id not in edge_ids_map:
            edge_ids_map[edge_id] = []    
        edge_ids_map[edge_id].append(label_id)

    max_id = labeled_volume.max()
    mapping = np.arange(max_id + 1, dtype=np.int32)
    
    ids = set(np.unique(labeled_volume).tolist())
    ids.discard(0)
    node_ids = ids - set(id_cl_map.keys())

    current_id = max(node_ids) + 1 if node_ids else 1    
    id_edge_map = {}
    
    for edge_id, label_ids in edge_ids_map.items():
        for label_id in label_ids:
            mapping[label_id] = current_id # Instant 1D update
        id_edge_map[current_id] = edge_id
        current_id += 1

    labeled_elems = mapping[labeled_volume]

    return labeled_elems, id_edge_map


def attribute_volume(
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
        id_cl_map: Per-pixel centerline label map (mutually exclusive with ``id_edge_map``).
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
    
    max_id = max(
        max(id_map) for id_map in [id_node_map, id_edge_map, id_cl_map] if id_map is not None
        )
    
    lookup = np.zeros(max_id + 1, dtype=np.float32)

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

    attribute_volume = lookup[labeled_volume]

    return attribute_volume
