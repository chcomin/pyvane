"""Assignment of the voxels of a label to the edges and junctions of its refined graph, and the
images made from that assignment.
"""

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import watershed

from pyvane.label_geometry import junction_trims, skeleton_elongation, vessel_radius_map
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

    Every voxel of every edge's skeleton path is given its own id and used as a seed of a watershed
    of the label's distance transform (flooding from the centerline outwards to the label's
    surface), so each label voxel receives the id of the centerline voxel it is closest to through
    the label: a geodesic Voronoi partition of the label. With ``junctions``, the voxels around each
    junction (a node of degree three or more) get the junction's id instead: the path voxels inside
    the junction regions (``pyvane.label_geometry.junction_trims``) seed the junction rather than
    the edge. The paths the refinement
    removed are seeded with an id that is set to 0 at the end, so that the voxels around a removed
    spur are not given to the vessel next to it.

    Args:
        graph: The refined graph. The label's elongation, which sets the height of the junction
            regions, is read from ``graph.graph["elongation"]`` when the graph was measured
            (``pyvane.metrics.measure_edges``), and measured otherwise.
        label: The binary label the graph was made from, an array or a Volume.
        removed_paths: The skeleton paths the refinement removed (``RefineResult.removed_paths`` or
            ``Extraction.removed_paths``).
        junctions: Whether the voxels of the junctions get their own ids.
        compactness: The compactness of the watershed (``skimage.segmentation.watershed``).

    Returns:
        The image of ids, which is 0 outside the label and around removed paths;
        ``centerline_of_id``, which maps an id to its centerline voxel as
        ``{"edge": (u, v, key), "path_index": index in the skeleton path, "index_after_junction":
        index counted from the end of the junction region, "voxel": coordinates}``; and
        ``node_of_id``, which maps an id to its junction node (empty without ``junctions``).
    """
    label = np.asarray(as_volume(label).data, bool)
    distance_to_background = distance_transform_edt(label)
    if junctions:
        radius_map = vessel_radius_map(label)
        elongation = graph.graph.get("elongation")
        if elongation is None:
            elongation = skeleton_elongation(label, radius_map, graph)

    # TODO: centerline_of_id has more ids than markers because graph paths can pass on the same
    # voxels, so some ids have no marker. Check whether this matters downstream.
    # TODO: markers has more ids than the result because the watershed drops some ids. Check
    # whether this matters downstream.
    markers = np.zeros_like(label, dtype=np.int32)
    node_of_id = {}
    centerline_of_id = {}
    removed_id = -1
    for removed in removed_paths or []:
        if len(removed) > 0:
            markers[tuple(removed.T)] = removed_id

    next_id = 1
    id_of_node = {}
    if junctions:
        for node in graph.nodes():
            if graph.degree(node) > 2:
                node_of_id[next_id] = node
                id_of_node[node] = next_id
                markers[tuple(graph.nodes[node]["center"])] = next_id
                next_id += 1

    for u, v, key, data in graph.edges(keys=True, data=True):
        path = data["skeleton_path"]
        path_len = len(path)
        if path_len == 0:
            continue
        node_start, node_end = (u, v) if u < v else (v, u)
        trim_start, trim_end = (junction_trims(graph, u, v, key, radius_map, elongation)
                                if junctions else (0, 0))

        # The junctions cover the whole path: each half of it goes to the junction at its end
        if trim_start + trim_end >= path_len:
            mid_index = path_len // 2
            if node_start in id_of_node and mid_index > 0:
                markers[tuple(path[:mid_index].T)] = id_of_node[node_start]
            if node_end in id_of_node:
                markers[tuple(path[mid_index:].T)] = id_of_node[node_end]
            continue

        # The parts of the path inside the junctions go to the junctions
        if trim_start > 0:
            markers[tuple(path[:trim_start].T)] = id_of_node[node_start]
        if trim_end > 0:
            markers[tuple(path[path_len - trim_end:].T)] = id_of_node[node_end]
        # Each voxel of the path outside the junctions gets its own id
        for i in range(trim_start, path_len - trim_end):
            voxel = tuple(path[i].tolist())
            markers[voxel] = next_id
            centerline_of_id[next_id] = {"edge": (node_start, node_end, key), "path_index": i,
                                         "index_after_junction": i - trim_start, "voxel": voxel}
            next_id += 1

    labeled = watershed(-distance_to_background, markers, mask=label, connectivity=3,
                        compactness=compactness)  # type: ignore
    labeled[labeled == removed_id] = 0
    return labeled, centerline_of_id, node_of_id


def centerline_map_to_edges(
        labeled_image: np.ndarray, centerline_of_id: dict) -> tuple[np.ndarray, dict]:
    """Replaces the ids of the centerline voxels, as given by ``map_label_to_centerline``, by one id
    per edge, so that all the voxels assigned to an edge share an id. Junction ids are kept.

    Args:
        labeled_image: The image of ids from ``map_label_to_centerline``.
        centerline_of_id: The map from ids to centerline voxels from ``map_label_to_centerline``.

    Returns:
        The image of edge ids, and ``edge_of_id``, which maps each new id to its edge (u, v, key).
    """

    edge_ids_map = {}
    for label_id, edge_data in centerline_of_id.items():
        edge_id = edge_data["edge"]
        if edge_id not in edge_ids_map:
            edge_ids_map[edge_id] = []    
        edge_ids_map[edge_id].append(label_id)

    max_id = labeled_image.max()
    mapping = np.arange(max_id + 1, dtype=np.int32)
    
    ids = set(np.unique(labeled_image).tolist())
    ids.discard(0)
    node_ids = ids - set(centerline_of_id.keys())

    current_id = max(node_ids) + 1 if node_ids else 1    
    edge_of_id = {}
    
    for edge_id, label_ids in edge_ids_map.items():
        for label_id in label_ids:
            mapping[label_id] = current_id # Instant 1D update
        edge_of_id[current_id] = edge_id
        current_id += 1

    labeled_elems = mapping[labeled_image]

    return labeled_elems, edge_of_id


def attribute_image(
        graph: nx.MultiGraph, 
        labeled_image: np.ndarray, 
        centerline_of_id: dict | None = None,
        edge_of_id: dict | None = None, 
        edge_attribute: str | None = None,
        node_of_id: dict | None = None, 
        node_attribute: str | None = None, 
        ) -> np.ndarray:
    """An image in which each voxel of the label holds the value of an attribute of the edge, the
    centerline voxel or the junction it was assigned to (``map_label_to_centerline``), in 2D or 3D.
    Voxels with id 0 are NaN.

    Args:
        graph: The graph containing the attribute values.
        labeled_image: Integer array assigning each foreground voxel to a label ID.
        centerline_of_id: The map from ids to centerline voxels of ``map_label_to_centerline``; the
            edge attribute is then indexed by the voxel's position in the skeleton path, as
            ``radii`` is (mutually exclusive with ``edge_of_id``).
        edge_of_id: Per-edge label map (mutually exclusive with ``centerline_of_id``).
        edge_attribute: Name of the edge attribute to map. Required when ``edge_of_id`` or
            ``centerline_of_id`` is provided.
        node_of_id: Per-node label map.
        node_attribute: Name of the node attribute to map. Required when ``node_of_id`` is
            provided.

    Returns:
        Float32 array with the same shape as ``labeled_image`` where each voxel holds
        the attribute value of its assigned graph element, or NaN for background.

    Raises:
        ValueError: If required arguments are missing or mutually exclusive arguments
            are both provided.
    """
    
    if node_of_id is None and edge_of_id is None and centerline_of_id is None:
        raise ValueError("give node_of_id, edge_of_id or centerline_of_id")
    
    if centerline_of_id is not None and edge_of_id is not None:
        raise ValueError("centerline_of_id and edge_of_id are mutually exclusive.")
    
    if node_of_id is not None and node_attribute is None:
        raise ValueError("node_attribute must be specified if node_of_id is provided.")
    
    if (edge_of_id is not None or centerline_of_id is not None) and edge_attribute is None:
        raise ValueError("edge_attribute must be given with edge_of_id or centerline_of_id")
    
    max_id = max(
        max(id_map) for id_map in [node_of_id, edge_of_id, centerline_of_id] if id_map is not None
        )
    
    lookup = np.zeros(max_id + 1, dtype=np.float32)

    lookup[:] = np.nan

    if node_of_id is not None:
        for label_id, node_id in node_of_id.items():
            val = graph.nodes[node_id][node_attribute]
            lookup[label_id] = val

    if edge_of_id is not None:
        for label_id, edge_data in edge_of_id.items():
            u, v, key = edge_data
            val = graph[u][v][key][edge_attribute]            
            lookup[label_id] = val

    elif centerline_of_id is not None:
        for label_id, edge_data in centerline_of_id.items():
            u, v, key = edge_data["edge"]
            idx = edge_data["path_index"]
            val = graph[u][v][key][edge_attribute][idx]
            lookup[label_id] = val

    return lookup[labeled_image]
