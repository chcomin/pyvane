"""Measures of each centerline point taken from the surface voxels of the label assigned to it,
after Drees et al. (2021) and their implementation in Voreen (``ProtoVesselGraph``).

Every label voxel is assigned to an edge by the label map (``pyvane.graph.label_map``, nearest
centerline measured through the label) and, within its edge, to the nearest point of the edge's
skeleton path in straight line, as in Voreen. (The label map alone does not assign voxels evenly
to the points of one edge: it floods the label by depth, so the far side of a vessel goes to a few
points.) A surface voxel is a label voxel with a
background face neighbor; the image's sides do not count as background, as in Voreen. For each
point of an edge's skeleton path, the distances to its assigned surface voxels give its minimum,
mean and maximum radius. Unlike the distance transform at the skeleton voxel, which is the
distance to the nearest side only, the mean and maximum reach the far side of a vessel whose
skeleton runs off its axis. A point is "inner" when one of its surface voxels touches (as a full
neighbor) a voxel assigned to another edge, which happens where vessels meet. Points to which no
surface voxel is assigned have no measures (NaN) and are not inner, as in Voreen.

Distances are in voxels and include half a voxel, since the surface lies between a surface voxel
and the background (Voreen adds half the mean spacing). Voxels are taken as cubic.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from pyvane.graph.label_map import centerline_map_to_edges, map_label_to_centerline

__all__ = ["annotate_surface", "measure_surface"]

# Added to the distance between a centerline voxel and a surface voxel, in voxels
HALF_VOXEL = 0.5


def _surface_voxels(label: np.ndarray) -> np.ndarray:
    """The label voxels with a background face neighbor; outside the image counts as label."""
    cross = ndi.generate_binary_structure(label.ndim, 1)
    return label & ~ndi.binary_erosion(label, cross, border_value=1)


def _touches_other_edge(edge_image: np.ndarray) -> np.ndarray:
    """For each voxel, whether a full neighbor (8 in 2D, 26 in 3D) belongs to another edge."""
    padded = np.pad(edge_image, 1)
    center = tuple(slice(1, -1) for _ in edge_image.shape)
    touches = np.zeros(edge_image.shape, bool)
    for offset in np.ndindex(*(3,) * edge_image.ndim):
        if all(o == 1 for o in offset):
            continue
        shifted = padded[tuple(slice(o, o + n) for o, n in zip(offset, edge_image.shape))]
        touches |= (shifted != 0) & (shifted != padded[center])
    return touches & (edge_image != 0)


def measure_surface(graph: nx.MultiGraph, label: np.ndarray) -> dict:
    """The surface measures of every point of every edge's skeleton path.

    Args:
        graph: The graph of the label, whose edges have ``skeleton_path``.
        label: The binary label (an array), on the graph's grid.

    Returns:
        A dictionary from each edge (u, v, key), with u < v as in ``map_label_to_centerline``, to a
        dictionary of arrays along its skeleton path, in the path's stored order:
        ``min_radius_vox``, ``mean_radius_vox`` and ``max_radius_vox`` (NaN for points without
        surface voxels), ``surface_count`` (the number of surface voxels assigned) and ``inner``.
        The graph is not changed.
    """
    label = np.asarray(label, bool)
    labeled, centerline_of_id, _ = map_label_to_centerline(graph, label)
    edge_image, edge_of_id = centerline_map_to_edges(labeled, centerline_of_id)
    surface = _surface_voxels(label) & (edge_image > 0)
    positions = np.argwhere(surface)
    edge_ids = edge_image[surface]
    near_other = _touches_other_edge(edge_image)[surface]

    measures = {}
    id_of_edge = {edge: edge_id for edge_id, edge in edge_of_id.items()}
    for u, v, key, data in graph.edges(keys=True, data=True):
        edge = (min(u, v), max(u, v), key)
        path = np.asarray(data["skeleton_path"], float).reshape(-1, label.ndim)
        n_points = len(path)
        minimum = np.full(n_points, np.inf)
        maximum = np.full(n_points, -np.inf)
        total = np.zeros(n_points)
        count = np.zeros(n_points, np.int64)
        inner = np.zeros(n_points, bool)
        mine = edge_ids == id_of_edge.get(edge, -1)
        if n_points and mine.any():
            distance, point = cKDTree(path).query(positions[mine])
            distance = distance + HALF_VOXEL
            np.minimum.at(minimum, point, distance)
            np.maximum.at(maximum, point, distance)
            np.add.at(total, point, distance)
            np.add.at(count, point, 1)
            inner[point[near_other[mine]]] = True
        valid = count > 0
        measures[edge] = {
            "min_radius_vox": np.where(valid, minimum, np.nan),
            "mean_radius_vox": np.where(valid, total / np.maximum(count, 1), np.nan),
            "max_radius_vox": np.where(valid, maximum, np.nan),
            "surface_count": count,
            "inner": inner,
        }
    return measures


def annotate_surface(graph: nx.MultiGraph, label: np.ndarray) -> None:
    """Writes the surface measures (``measure_surface``) on the graph's edges, in place.

    Each edge gets the per-point arrays ``surface_min_radius_vox``, ``surface_mean_radius_vox``,
    ``surface_max_radius_vox`` and ``surface_inner`` (along its ``skeleton_path``), and the edge
    values ``surface_radius_vox``, the mean over its points of their mean radius (Voreen's
    "avgRadiusAvg"), and ``roundness``, the mean over its points of min radius / max radius (1 for
    a round cross-section centered on the skeleton). Edges without surface voxels get NaN.
    """
    measures = measure_surface(graph, label)
    for u, v, key, data in graph.edges(keys=True, data=True):
        m = measures[(min(u, v), max(u, v), key)]
        valid = m["surface_count"] > 0
        data["surface_min_radius_vox"] = m["min_radius_vox"]
        data["surface_mean_radius_vox"] = m["mean_radius_vox"]
        data["surface_max_radius_vox"] = m["max_radius_vox"]
        data["surface_inner"] = m["inner"]
        if valid.any():
            data["surface_radius_vox"] = float(np.mean(m["mean_radius_vox"][valid]))
            data["roundness"] = float(np.mean(m["min_radius_vox"][valid] / m["max_radius_vox"][valid]))
        else:
            data["surface_radius_vox"] = data["roundness"] = float("nan")
