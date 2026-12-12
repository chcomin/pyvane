"""Measures of the shape of a binary vessel label that the refinement and the measures share: the
vessel radius map, the elongation of the label along z, the regions of the junctions, and the
distance between two paths in units of the label's width.
"""

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

# Cap for distance values (voxels), so that a label touching no background gives finite radii
MAX_RADIUS = 1e3


def inplane_distance_to_background(label: np.ndarray) -> np.ndarray:
    """The distance of every label voxel to the background of its own z slice, in voxels.

    Args:
        label: The 3D binary label, indexed (z, y, x).

    Returns:
        A float32 array; voxels of a slice that has no background get 1e6.
    """
    distances = np.zeros(label.shape, np.float32)
    for z in range(label.shape[0]):
        plane = label[z]
        if not plane.any():
            continue
        if plane.all():
            distances[z] = np.float32(1e6)
        else:
            distances[z] = ndi.distance_transform_edt(plane)
    return distances


def vessel_radius_map(label: np.ndarray) -> np.ndarray:
    """The map of the local vessel radius, in voxels, which the refinement uses as its unit of
    length.

    In 3D the radius is the distance to the background within the voxel's slice
    (``inplane_distance_to_background``). The microscope's blur along z makes a vessel's label
    taller than wide, so the distance within the slice measures the vessel's radius, while the 3D
    distance would be limited by the label's height for vessels that run along z. In 2D it is the
    distance transform of the label. Values are capped at ``MAX_RADIUS``, so that a label without
    background gives finite radii.

    Args:
        label: The 2D or 3D binary label.
    """
    label = np.asarray(label, bool)
    if label.ndim == 3:
        radii = inplane_distance_to_background(label)
    else:
        radii = ndi.distance_transform_edt(label).astype(np.float32)
    return np.minimum(radii, np.float32(MAX_RADIUS))


def vessel_radius(radius_map: np.ndarray, voxel) -> float:
    """The vessel radius at ``voxel``, read from a ``vessel_radius_map`` and at least 1 voxel."""
    return min(max(float(radius_map[tuple(np.asarray(voxel, int))]), 1.0), MAX_RADIUS)


def half_height(label: np.ndarray, voxel) -> float:
    """Half the length, in voxels, of the run of label voxels along z that passes through
    ``voxel``.
    """
    column = label[:, int(voxel[1]), int(voxel[2])]
    z = int(voxel[0])
    if not column[z]:
        return 0.5
    bottom = z
    while bottom > 0 and column[bottom - 1]:
        bottom -= 1
    top = z
    while top < len(column) - 1 and column[top + 1]:
        top += 1
    return (top - bottom + 1) / 2.0


def label_elongation(label: np.ndarray, inplane_distance: np.ndarray, points: np.ndarray,
                     n: int = 2000, seed: int = 0) -> float:
    """How many times taller than wide the label is: the median, over a sample of skeleton points,
    of the label's half-height along z divided by its radius within the plane.

    It is about 1 for round cross-sections (0.7 to 0.75 once the shape is discretized in voxels)
    and 2.5 to 5 for the labels of widefield or confocal stacks, which the blur along z stretches.

    Args:
        label: The 3D binary label.
        inplane_distance: The distance to the background within each slice
            (``inplane_distance_to_background``).
        points: The skeleton voxels, an (n, 3) array.
        n: The number of points sampled.
        seed: The seed of the random sample.
    """
    if len(points) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), min(n, len(points)), replace=False)]
    ratios = [half_height(label, voxel) / max(float(inplane_distance[tuple(voxel)]), 0.5)
              for voxel in sample]
    return float(np.median(ratios))


def skeleton_elongation(label: np.ndarray, inplane_distance: np.ndarray,
                        graph: nx.MultiGraph) -> float:
    """``label_elongation`` at the voxels of the skeleton paths of a graph's edges; 1 for a 2D
    label.
    """
    if np.ndim(label) != 3:
        return 1.0
    paths = [np.asarray(d["skeleton_path"], int).reshape(-1, 3) for *_, d in graph.edges(data=True)]
    voxels = np.vstack(paths) if paths else np.zeros((0, 3), int)
    return label_elongation(label, inplane_distance, voxels)


def is_junction(graph: nx.MultiGraph, node) -> bool:
    """Whether a node is a junction, a node with three or more edges."""
    return graph.degree(node) >= 3


def junction_radius(graph: nx.MultiGraph, node, radius_map: np.ndarray) -> float:
    """The radius of a node's junction region, in voxels: the vessel radius at the node's center
    (``vessel_radius_map``). When the center lies outside the label, it is the largest radius along
    the skeleton paths of the node's edges, or 1 if they have none.
    """
    center = tuple(np.asarray(graph.nodes[node]["center"], int))
    if radius_map[center] > 0:
        return min(float(radius_map[center]), MAX_RADIUS)
    radii = [radius_map[tuple(np.asarray(d["skeleton_path"], int).reshape(-1, radius_map.ndim).T)]
             for *_, d in graph.edges(node, data=True)]
    radii = np.concatenate(radii) if radii else np.zeros(0)
    return min(float(radii.max()), MAX_RADIUS) if radii.size and radii.max() > 0 else 1.0


def inside_junction(points: np.ndarray, center, radius: float,
                    elongation: float = 1.0) -> np.ndarray:
    """Whether each point lies in the region of a junction: closer to the junction's center than
    its radius, with distances along z divided by the label's elongation in 3D, since the blur makes
    the label, and the blob where vessels meet, taller than wide by that factor.

    Args:
        points: The points, an (n, ndim) array in voxel coordinates.
        center: The junction's center.
        radius: The junction's radius in voxels (``junction_radius``).
        elongation: The label's elongation (``label_elongation``); values below 1 count as 1.
    """
    offsets = np.asarray(points, float) - np.asarray(center, float)
    if offsets.shape[1] == 3:
        offsets[:, 0] /= max(1.0, elongation)
    return np.linalg.norm(offsets, axis=1) <= radius


def junction_trims(graph: nx.MultiGraph, u, v, key, radius_map: np.ndarray,
                   elongation: float = 1.0) -> tuple[int, int]:
    """The numbers of voxels at the start and at the end of an edge's skeleton path that lie in the
    junction regions there (``inside_junction``); 0 at an end whose node is not a junction. The path
    runs from node min(u, v) to max(u, v). The regions can overlap on a short edge, so the two
    numbers can add up to more than the path's length.

    Args:
        graph: The graph.
        u: One node of the edge.
        v: The other node.
        key: The edge's key.
        radius_map: The vessel radius map of the label (``vessel_radius_map``).
        elongation: The label's elongation (``label_elongation``).
    """
    first, last = sorted((u, v))
    path = np.asarray(graph[u][v][key]["skeleton_path"], float).reshape(-1, radius_map.ndim)

    def trimmed(node, points):
        if not is_junction(graph, node) or len(points) == 0:
            return 0
        inside = inside_junction(points, graph.nodes[node]["center"],
                                 junction_radius(graph, node, radius_map), elongation)
        outside = np.flatnonzero(~inside)
        return int(outside[0]) if len(outside) else len(points)

    return trimmed(first, path), trimmed(last, path[::-1])


def paths_separation(path_a: np.ndarray, path_b: np.ndarray, inplane_distance: np.ndarray,
                     elongation: float) -> float:
    """The largest distance from a point of either path to the other path, in local label widths, as
    ``paths_close`` measures it; 0 when a path is empty.
    """
    if len(path_a) == 0 or len(path_b) == 0:
        return 0.0
    scale = np.ones(inplane_distance.ndim)
    if inplane_distance.ndim == 3:
        scale[0] = 1.0 / elongation
    largest = 0.0
    for path, other_path in ((path_a, path_b), (path_b, path_a)):
        distances, _ = cKDTree(other_path * scale).query(path * scale)
        inplane_radii = np.minimum(inplane_distance[tuple(np.asarray(path, int).T)], MAX_RADIUS)
        largest = max(largest, float(np.max(distances / (2.0 * inplane_radii + 1.0))))
    return largest


def paths_close(path_a: np.ndarray, path_b: np.ndarray, inplane_distance: np.ndarray,
                elongation: float, width: float = 1.0) -> bool:
    """Whether two paths stay within ``width`` local label widths of each other along their whole
    length.

    The local label width at a point is twice its distance to the background plus one voxel, the
    distance being taken within the point's slice in 3D (``inplane_distance``) and in the plane in
    2D. In 3D, distances along z are divided by ``elongation``, so that the extent the blur adds to
    the label along z does not count.
    """
    if len(path_a) == 0 or len(path_b) == 0:
        return True
    scale = np.ones(inplane_distance.ndim)
    if inplane_distance.ndim == 3:
        scale[0] = 1.0 / elongation
    for path, other_path in ((path_a, path_b), (path_b, path_a)):
        distances, _ = cKDTree(other_path * scale).query(path * scale)
        inplane_radii = np.minimum(inplane_distance[tuple(np.asarray(path, int).T)], MAX_RADIUS)
        label_widths = 2.0 * inplane_radii + 1.0
        if np.any(distances > width * label_widths):
            return False
    return True

