"""The measurement of the length, radius and tortuosity of every edge of the graph."""

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from pyvane.graph.paths import path_length, step_lengths
from pyvane.label_geometry import (
    MAX_RADIUS,
    inplane_distance_to_background,
    junction_radius,
    junction_trims,
    skeleton_elongation,
)
from pyvane.volume import Volume, require_cubic_voxels

# Smallest radius assigned to a point inside the label
MIN_RADIUS = 0.5

def measure_edges(graph: nx.MultiGraph, label) -> None:
    """Measures the length, radius and tortuosity of every edge of a refined graph, in place, in 2D
    or 3D. It adds the measures listed below and changes nothing else in the graph.

    The length is measured on the smoothed centerline that the refinement stores as
    ``smoothed_path`` (``smoothed_centerline``), rather than on the skeleton's voxels: a path of
    voxels is a staircase, whose length overestimates the vessel's by 7 to 11 percent and its
    tortuosity by 11 to 14 percent on exact masks. For a graph that was not refined, the smoothed
    centerline is computed here and not stored. The centerline runs from node center to node
    center, so a leaf edge ends where the skeleton ends, about one radius before the end of the
    vessel in the label.

    The radius is the distance to the background within the voxel's slice. Whatever the vessel's
    orientation, a tilted tube cuts every slice in an ellipse whose smaller half-axis is the tube's
    radius, and this distance is not inflated by the blur along z, while the 3D distance would be
    limited by the label's height. The radius measured on a thresholded label is the label's
    half-width.

    A junction (a node with three or more edges) occupies a region of the label where the vessels
    meet, and the radius there is the blob's, not a vessel's. The region is the one
    ``pyvane.label_geometry.inside_junction`` defines, which the refinement and the label map also
    use: the points closer to the junction's center than its radius, with distances along z divided
    by the label's elongation (``graph.graph["elongation"]``, which the refinement records, or
    measured here). The parts of an edge inside the regions at its ends are the voxels of the
    skeleton path the refinement counts from each end, ``junction_trim``
    (``pyvane.refinement.add_edge_geometry``; computed here, and not stored, for a graph without
    it), the same voxels the label map gives to the junctions. A point of the smoothed centerline
    counts as inside or outside with its nearest voxel of the skeleton path
    (``outside_junctions``), so that the radii along the path, the radius statistics and the length
    outside the junctions agree on which parts of the edge lie inside. The radius is measured only
    outside them: an edge that lies entirely inside the junction regions at its ends, as short
    edges between close junctions do, gets no radius (NaN), since any value there would be the
    junction's.

    A 2D graph is measured by lifting it to a 3D graph of one slice.

    Lengths and radii are in the unit of the spacing. Each node gets ``radius``, the radius of its
    junction region (``pyvane.label_geometry.junction_radius``). Each edge gets:

    - ``length``: the length of the smoothed centerline;
    - ``length_outside_junctions``: the length of the smoothed centerline between the junction
      regions at its ends (the segments whose two points lie outside them);
    - ``radii``: the radius at each voxel of ``skeleton_path``, NaN outside the label and inside
      the junction regions at its ends;
    - ``mean_radius``, ``min_radius``, ``max_radius``: statistics of the radius along the smoothed
      centerline outside the junction regions at its ends, NaN when no point lies there;
    - ``tortuosity``: ``length`` divided by the distance between the two ends (NaN for an edge from
      a node to itself).

    The voxel size is the label's ``corrected_spacing`` when the label is a Volume (the z spacing
    multiplied by the axial correction), and otherwise the one the graph records
    (``corrected_spacing``). The voxels themselves must be cubes before the axial correction
    (``pyvane.volume.require_cubic_voxels``): the smoothing and the junction regions work in
    voxels.

    Args:
        graph: The refined graph (``pyvane.refinement``), to which the measures are added.
        label: The binary label the graph was made from, a Volume or an array.
    """
    if isinstance(label, Volume):
        require_cubic_voxels(label.spacing)
        spacing, label = label.corrected_spacing, label.data
    else:
        require_cubic_voxels(graph.graph.get("spacing", (1.0,) * np.ndim(label)))
        spacing = corrected_spacing(graph)
    label = np.asarray(label, bool)
    if label.ndim != graph.graph.get("ndim", label.ndim):
        raise ValueError(f"a {label.ndim}D label for a {graph.graph['ndim']}D graph")
    if len(spacing) != label.ndim:
        raise ValueError(f"the spacing {tuple(spacing)} does not match a {label.ndim}D label")
    _measure_edges(graph, label, spacing=spacing)


def corrected_spacing(graph: nx.MultiGraph) -> tuple[float, ...]:
    """The voxel size used by the measures: the ``spacing`` the graph records, with its z component
    multiplied by the graph's ``axial_correction``.
    """
    spacing = graph.graph.get("spacing")
    if spacing is None:
        raise ValueError("the graph records no spacing; build it with pyvane.graph.build")
    spacing = tuple(float(s) for s in spacing)
    if len(spacing) == 3:
        spacing = (spacing[0] * graph.graph.get("axial_correction", 1.0),) + spacing[1:]
    return spacing


def edge_centerline(graph: nx.MultiGraph, u, v, key) -> np.ndarray:
    """The points of an edge from the center of node min(u, v), along its path, to the center of the
    other node.
    """
    first_node, last_node = sorted((u, v))
    first_center = np.asarray(graph.nodes[first_node]["center"], float)
    last_center = np.asarray(graph.nodes[last_node]["center"], float)
    path = np.asarray(graph[u][v][key]["skeleton_path"], float).reshape(-1, len(first_center))
    return np.vstack([first_center[None], path, last_center[None]])


def smooth_path(points: np.ndarray, sigma: float) -> np.ndarray:
    """The coordinates of a path smoothed along its length by a Gaussian of ``sigma`` points, with
    the two end points kept in place.
    """
    points = np.asarray(points, float)
    if sigma <= 0 or len(points) <= 2:
        return points
    # Odd reflection about the ends keeps them in place and the path straight there
    pad = min(int(np.ceil(4 * sigma)), len(points) - 1)
    head = 2 * points[0] - points[pad:0:-1]
    tail = 2 * points[-1] - points[-2:-pad - 2:-1]
    padded = np.vstack([head, points, tail])
    smoothed = ndi.gaussian_filter1d(padded, sigma, axis=0, mode="nearest")
    smoothed = smoothed[pad:pad + len(points)]
    smoothed[0], smoothed[-1] = points[0], points[-1]
    return smoothed


def auto_sigma(elongation: float) -> float:
    """The smoothing, in points, for a label of the given elongation: the larger of 1 and half the
    elongation.
    """
    return max(1.0, 0.5 * elongation)



def smoothed_centerline(graph: nx.MultiGraph, u, v, key, elongation: float = 1.0) -> np.ndarray:
    """The smoothed centerline of an edge, which ``Refiner.run`` stores as ``smoothed_path``: the
    points from the center of node min(u, v), along the skeleton path, to the center of the other
    node (``edge_centerline``), smoothed along the path by a Gaussian of ``auto_sigma(elongation)``
    points. A path of voxels is a staircase, whose length overestimates the vessel's; the smoothing
    removes this, and smooths more the paths that wander up and down in labels taller than wide.
    The two ends stay on the node centers.
    """
    return smooth_path(edge_centerline(graph, u, v, key), auto_sigma(elongation))

def point_radii(points: np.ndarray, label: np.ndarray, inplane_distance: np.ndarray) -> np.ndarray:
    """The in-plane radius at each point, read at the nearest voxel; NaN for points outside the
    label.
    """
    voxels = np.round(points).astype(int)
    voxels = tuple(np.clip(voxels, 0, np.array(label.shape) - 1).T)
    radii = np.minimum(inplane_distance[voxels], MAX_RADIUS).astype(float)
    return np.where(label[voxels], np.maximum(radii, MIN_RADIUS), np.nan)


def _radius_stats(radii: np.ndarray, outside_junctions: np.ndarray) -> tuple[float, ...]:
    """Mean, min and max radius of the points outside the junctions that lie in the label; NaN when
    there are none.
    """
    selected = radii[outside_junctions]
    if not np.isfinite(selected).any():
        return float("nan"), float("nan"), float("nan")
    return float(np.nanmean(selected)), float(np.nanmin(selected)), float(np.nanmax(selected))


def _between_trims(n_points: int, trims) -> np.ndarray:
    """The mask of the points of a path of ``n_points`` points that lie between its two trims (the
    numbers of points inside the junction regions at its start and at its end)."""
    trim_start, trim_end = trims
    mask = np.zeros(n_points, bool)
    mask[trim_start:max(n_points - trim_end, trim_start)] = True
    return mask


def _outside_from_path(points: np.ndarray, path: np.ndarray, path_trims) -> np.ndarray:
    """The mask of ``points`` that lie outside the junction regions: each point counts as inside or
    outside with its nearest voxel of the skeleton ``path``, whose voxels inside are the
    ``path_trims`` at its two ends. An edge with no path voxel lies entirely inside."""
    points = np.asarray(points, float)
    path = np.asarray(path, float).reshape(-1, points.shape[1])
    if not len(path):
        return np.zeros(len(points), bool)
    return _between_trims(len(path), path_trims)[cKDTree(path).query(points)[1]]


def outside_junctions(data: dict) -> np.ndarray:
    """The mask of the points of an edge's ``smoothed_path`` that lie outside the junction regions at
    its ends: each point counts as inside or outside with its nearest voxel of ``skeleton_path``,
    whose voxels inside are the edge's ``junction_trim`` (``pyvane.refinement.add_edge_geometry``)."""
    return _outside_from_path(data["smoothed_path"], data["skeleton_path"], data["junction_trim"])


def _measure_edge(graph: nx.MultiGraph, u, v, key, points: np.ndarray, point_radius: np.ndarray,
                  path_trims: tuple, label: np.ndarray,
                  inplane_distance: np.ndarray, spacing) -> dict:
    """The measures of one edge, as the attributes described in ``measure_edges``.

    Args:
        points: The edge's smoothed centerline (``smoothed_path``).
        point_radius: The in-plane radius at each of ``points``, in voxels.
        path_trims: The numbers of voxels of ``skeleton_path`` inside the junction regions at its
            two ends (``junction_trim``).
    """
    first_node, last_node = sorted((u, v))
    is_loop = first_node == last_node
    # in-plane radii are distances within a z slice
    radius_scale = float(np.mean(np.asarray(spacing, float)[1:]))

    path = np.asarray(graph[u][v][key]["skeleton_path"]).reshape(-1, 3)
    outside = _outside_from_path(points, path, path_trims)
    mean_radius, min_radius, max_radius = _radius_stats(point_radius, outside)

    steps = step_lengths(points, spacing)
    length = path_length(points, spacing)
    end_to_end = path_length(points[[0, -1]], spacing)
    if is_loop or end_to_end <= 1e-9:
        tortuosity = float("nan")
    else:
        tortuosity = length / end_to_end
    radii = point_radii(path, label, inplane_distance)
    radii[~_between_trims(len(path), path_trims)] = np.nan
    return {"radii": radii * radius_scale,
            "mean_radius": mean_radius * radius_scale,
            "min_radius": min_radius * radius_scale,
            "max_radius": max_radius * radius_scale,
            "length": length,
            "length_outside_junctions": float(steps[outside[:-1] & outside[1:]].sum()),
            "tortuosity": tortuosity}


def _measure_edges(graph: nx.MultiGraph, label: np.ndarray, spacing=None,
                   inplane_distance: np.ndarray | None = None,
                   elongation: float | None = None) -> None:
    """Writes the measures of every edge and the radius of every node, in place (the method of
    ``measure_edges``).

    Args:
        graph: The graph, with node ``center`` and edge ``skeleton_path`` attributes, and
            ``smoothed_path`` when it was refined.
        label: The 2D or 3D binary label the graph was made from.
        spacing: The voxel size, one value per axis (None for 1 along every axis).
        inplane_distance: The distance to the background within each slice
            (``label_geometry.inplane_distance_to_background``); computed when None.
        elongation: The label's elongation (``label_geometry.label_elongation``); when None, read
            from ``graph.graph["elongation"]`` or measured at the edge paths.
    """
    if spacing is None:
        spacing = (1.0,) * np.ndim(label)
    if len(spacing) != np.ndim(label):
        raise ValueError(f"spacing {tuple(spacing)} does not match a {np.ndim(label)}D image")
    if np.ndim(label) == 2:
        _measure_edges_2d(graph, label, spacing, inplane_distance)
        return
    if inplane_distance is None:
        inplane_distance = inplane_distance_to_background(label)
    if elongation is None:
        elongation = graph.graph.get("elongation")
    if elongation is None:
        elongation = skeleton_elongation(label, inplane_distance, graph)
    node_radius = {node: junction_radius(graph, node, inplane_distance) for node in graph.nodes}
    for u, v, key, data in graph.edges(keys=True, data=True):
        stored = data.get("smoothed_path")
        points = (np.asarray(stored, float) if stored is not None
                  else smoothed_centerline(graph, u, v, key, elongation))
        # the trims the refinement stored, or computed here for a graph without them
        path_trims = data.get("junction_trim")
        if path_trims is None:
            path_trims = junction_trims(graph, u, v, key, inplane_distance, elongation)
        measures = _measure_edge(graph, u, v, key, points, point_radii(points, label, inplane_distance),
                                 tuple(path_trims), label, inplane_distance, spacing)
        data.update(measures)
    radius_scale = float(np.mean(np.asarray(spacing, float)[1:]))
    for node, radius in node_radius.items():
        graph.nodes[node]["radius"] = radius * radius_scale


MEASURED_ATTRIBUTES = ("radii", "mean_radius", "min_radius", "max_radius", "length",
                       "length_outside_junctions", "tortuosity")


def lift_to_one_slice(graph: nx.MultiGraph) -> nx.MultiGraph:
    """A copy of a 2D graph as a 3D graph of one slice: z = 0 is prepended to node centers and edge
    paths.
    """
    lifted = nx.MultiGraph(**graph.graph)
    for node, data in graph.nodes(data=True):
        lifted.add_node(node, **{**data, "center": np.r_[0, np.asarray(data["center"])]})
    for u, v, key, data in graph.edges(keys=True, data=True):
        path = np.asarray(data["skeleton_path"]).reshape(-1, 2)
        lifted_data = {**data, "skeleton_path": np.column_stack([np.zeros(len(path), path.dtype), path])}
        if data.get("smoothed_path") is not None:
            smoothed = np.asarray(data["smoothed_path"], float).reshape(-1, 2)
            lifted_data["smoothed_path"] = np.column_stack([np.zeros(len(smoothed)), smoothed])
        lifted.add_edge(u, v, key, **lifted_data)
    return lifted


def _measure_edges_2d(graph: nx.MultiGraph, label: np.ndarray, spacing, inplane_distance) -> None:
    """Measures a 2D graph through a 3D graph of one slice, and copies the measures back."""
    lifted = lift_to_one_slice(graph)
    if inplane_distance is not None:
        inplane_distance = np.asarray(inplane_distance)[None]
    _measure_edges(lifted, np.asarray(label)[None], (1.0, *np.asarray(spacing, float)),
                   inplane_distance=inplane_distance, elongation=1.0)
    for u, v, key, data in lifted.edges(keys=True, data=True):
        target = graph[u][v][key]
        for name in MEASURED_ATTRIBUTES:
            target[name] = data[name]
    for node, radius in lifted.nodes(data="radius"):
        graph.nodes[node]["radius"] = radius
