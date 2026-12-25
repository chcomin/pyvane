"""Assignment of the voxels of a label to the edges and junctions of its refined graph, and the
images made from that assignment.
"""

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import watershed

from pyvane.label_geometry import (
    is_junction,
    junction_trims,
    skeleton_elongation,
    vessel_radius_map,
)
from pyvane.volume import as_volume


def map_label_to_centerline(
        graph: nx.MultiGraph,
        label,
        junctions: bool = False,
        compactness: float = 0.1,
        ) -> tuple[np.ndarray, dict, dict]:
    """Assigns every voxel of the label to the nearest centerline voxel of the refined graph,
    measured along the label.

    Every voxel of every edge's skeleton path is given its own id and used as a seed of a watershed
    of the label's distance transform (flooding from the centerline outwards to the label's
    surface), so each label voxel receives the id of a centerline voxel it is reached from without
    going deeper into the label: roughly the centerline voxel whose cross-section it lies in. Unlike
    the nearest centerline voxel, this keeps a thin branch from taking voxels of the thicker vessel
    it leaves, and puts the boundary between two regions where the label is thinnest between their
    paths. The outside of the image counts as background. The label around a branch the refinement
    removed goes, like every other voxel, to the nearest centerline that remains. With
    ``junctions``, the voxels around each junction (a node of degree three or more) get the
    junction's id instead: the junction's center and the path voxels inside the junction regions
    (``pyvane.label_geometry.junction_trims``) seed the junction rather than the edge. Where the
    regions of the two ends of an edge overlap, the path is split in the middle of the overlap.

    A voxel is seeded once: where several paths run over the same voxels, as they can after the
    refinement joins two junctions, the voxel goes to the junction, or else to the first edge that
    reaches it. Path voxels outside the label, such as those of a bridge over a gap, are not
    seeded. Every id returned is therefore present in the image, and an edge none of whose path
    voxels is visible in the label has no id.

    Args:
        graph: The refined graph. The label's elongation, which sets the height of the junction
            regions, is read from ``graph.graph["elongation"]`` when the graph was measured
            (``pyvane.metrics.measure_edges``), and measured otherwise.
        label: The binary label the graph was made from, an array or a Volume.
        junctions: Whether the voxels of the junctions get their own ids.
        compactness: The compactness of the watershed (``skimage.segmentation.watershed``).

    Returns:
        The image of ids, which is 0 outside the label and in the parts of the label that hold no
        path of the graph; ``centerline_of_id``, which maps an id to its centerline voxel as
        ``{"edge": (u, v, key), "path_index": index in the skeleton path, "index_after_junction":
        index counted from the end of the junction region, "voxel": coordinates}``; and
        ``node_of_id``, which maps an id to its junction node (empty without ``junctions``).
    """
    label = np.asarray(as_volume(label).data, bool)
    # the outside of the image counts as background: otherwise the label voxels on the image's side
    # look deep, and that deep part, holding no path, goes to whichever region reaches it first
    inside = tuple(slice(1, -1) for _ in range(label.ndim))
    distance_to_background = distance_transform_edt(np.pad(label, 1))[inside]
    markers = np.zeros(label.shape, np.int32)

    def seed(voxel: tuple, seed_id: int) -> bool:
        """Seeds a free voxel of the label with ``seed_id``; whether it did."""
        if not label[voxel] or markers[voxel]:
            return False
        markers[voxel] = seed_id
        return True

    edges = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        path = np.asarray(data["skeleton_path"], int).reshape(-1, label.ndim)
        node_start, node_end = sorted((u, v))
        edges.append(((node_start, node_end, key), path, 0, len(path)))

    id_of_node, node_of_id = {}, {}
    if junctions:
        radius_map = vessel_radius_map(label)
        elongation = graph.graph.get("elongation")
        if elongation is None:
            elongation = skeleton_elongation(label, radius_map, graph)
        id_of_node = {node: i for i, node in enumerate(
            (n for n in graph.nodes if is_junction(graph, n)), start=1)}
        seeded = {node: seed(tuple(np.asarray(graph.nodes[node]["center"], int)), node_id)
                  for node, node_id in id_of_node.items()}
        for index, ((node_start, node_end, key), path, _, path_len) in enumerate(edges):
            trim_start, trim_end = junction_trims(graph, node_start, node_end, key, radius_map,
                                                  elongation)
            if trim_start + trim_end >= path_len:
                trim_start = (trim_start + path_len - trim_end) // 2
                trim_end = path_len - trim_start
            for voxel in path[:trim_start]:
                seeded[node_start] |= seed(tuple(voxel), id_of_node[node_start])
            for voxel in path[path_len - trim_end:]:
                seeded[node_end] |= seed(tuple(voxel), id_of_node[node_end])
            edges[index] = ((node_start, node_end, key), path, trim_start, path_len - trim_end)
        node_of_id = {node_id: node for node, node_id in id_of_node.items() if seeded[node]}

    centerline_of_id = {}
    next_id = len(id_of_node) + 1
    for edge, path, first, stop in edges:
        for i in range(first, stop):
            voxel = tuple(path[i].tolist())
            if seed(voxel, next_id):
                centerline_of_id[next_id] = {"edge": edge, "path_index": i,
                                             "index_after_junction": i - first, "voxel": voxel}
                next_id += 1

    labeled = watershed(-distance_to_background, markers, mask=label, connectivity=3,
                        compactness=compactness)  # type: ignore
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

    max_id = max(int(labeled_image.max()), max(centerline_of_id, default=0))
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
        invalid_value: float = np.nan,
        ) -> np.ndarray:
    """An image in which each voxel of the label holds the value of an attribute of the edge, the
    centerline voxel or the junction it was assigned to (``map_label_to_centerline``), in 2D or 3D.
    Voxels with id 0 are NaN, and so are the voxels whose ids the maps given do not cover, such as
    the edges' voxels when only the junctions are painted. A graph element can have no value, as
    the ``radii`` inside the junction regions and the radius statistics of an edge lying entirely
    inside them are NaN (``pyvane.metrics.measure_edges``); its voxels get ``invalid_value``, so
    that they can be told apart from the background, for example drawn in their own color.

    Each map goes with its own image: ``centerline_of_id`` with the image of
    ``map_label_to_centerline``, where every centerline voxel has its own id, and ``edge_of_id``
    with the image of ``centerline_map_to_edges``, where all the voxels of an edge share one id.
    The two images cannot be told apart by their ids, so mixing them paints wrong values without
    an error: with the per-edge image, ``centerline_of_id`` gives every voxel of an edge the value
    of one unrelated centerline voxel.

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
        invalid_value: The value of the voxels whose graph element has a NaN value; NaN, like the
            background, by default.

    Returns:
        Float32 array with the same shape as ``labeled_image`` where each voxel holds
        the attribute value of its assigned graph element, ``invalid_value`` where that value is
        NaN, and NaN for the background and for the ids that the maps given do not cover.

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
    
    # ids of the image that the maps given do not cover, such as edges when only junctions are
    # painted, are NaN like the background
    max_id = max(int(labeled_image.max()), *(
        max(id_map, default=0) for id_map in [node_of_id, edge_of_id, centerline_of_id]
        if id_map is not None))
    
    lookup = np.zeros(max_id + 1, dtype=np.float32)

    lookup[:] = np.nan
    covered = np.zeros(max_id + 1, dtype=bool)

    if node_of_id is not None:
        for label_id, node_id in node_of_id.items():
            val = graph.nodes[node_id][node_attribute]
            lookup[label_id] = val
            covered[label_id] = True

    if edge_of_id is not None:
        for label_id, edge_data in edge_of_id.items():
            u, v, key = edge_data
            val = graph[u][v][key][edge_attribute]            
            lookup[label_id] = val
            covered[label_id] = True

    elif centerline_of_id is not None:
        for label_id, edge_data in centerline_of_id.items():
            u, v, key = edge_data["edge"]
            idx = edge_data["path_index"]
            val = graph[u][v][key][edge_attribute][idx]
            lookup[label_id] = val
            covered[label_id] = True

    lookup[covered & np.isnan(lookup)] = invalid_value
    return lookup[labeled_image]


def local_radius_image(graph: nx.MultiGraph, label) -> np.ndarray:
    """An image of the local radius of the label, for drawing: each label voxel holds the vessel
    radius at the centerline voxel it is assigned to (``map_label_to_centerline``), which is the
    half-width of the cross-section the voxel lies in.

    The radius is read from ``pyvane.label_geometry.vessel_radius_map``, the distance to the
    background within the slice, at every voxel of the refined graph's paths, including those
    inside the junctions. It is a picture of the label, not a measure: the junctions show the width
    of the blob where the vessels meet, which ``pyvane.metrics.measure_edges`` leaves out of the
    edges' radii, and the label around a branch the refinement removed takes the radius of the
    vessel it is assigned to.

    Args:
        graph: The refined graph.
        label: The binary label the graph was made from, a Volume or an array; an array's voxel
            size is the one the graph records (``spacing``), or 1 when it records none.

    Returns:
        A float32 array of the label's shape holding the radius in the unit of the spacing (the
        mean of the in-plane voxel sizes), NaN outside the label and at the label voxels assigned
        to no centerline voxel.
    """
    volume = label if hasattr(label, "spacing") else as_volume(np.asarray(label), graph.graph.get("spacing"))
    labeled, centerline_of_id, _ = map_label_to_centerline(graph, volume)
    radius_map = vessel_radius_map(np.asarray(volume.data, bool))
    lookup = np.full(max(centerline_of_id, default=0) + 1, np.nan, dtype=np.float32)
    for seed_id, entry in centerline_of_id.items():
        lookup[seed_id] = radius_map[entry["voxel"]]
    radius_scale = float(np.mean(np.asarray(volume.spacing, float)[-2:]))
    return lookup[labeled] * np.float32(radius_scale)
