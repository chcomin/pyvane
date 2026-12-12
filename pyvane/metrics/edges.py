"""The measurement of the length, radius and tortuosity of every edge of the graph."""

import networkx as nx
import numpy as np
from scipy import ndimage as ndi

from pyvane.label_geometry import MAX_RADIUS, inplane_distance_to_background, label_elongation
from pyvane.volume import Volume


def measure_edges(graph: nx.MultiGraph, label) -> None:
    """Measures the length, radius and tortuosity of every edge of a refined graph, in place, in 2D
    or 3D.

    The length is measured on a smoothed centerline rather than on the skeleton's voxels. A path of
    voxels is a staircase, whose length overestimates the vessel's by 7 to 11 percent and its
    tortuosity by 11 to 14 percent on exact masks; smoothing the coordinates along the path with a
    Gaussian of one point removes this. In labels that the blur along z makes taller than wide, the
    path also wanders up and down inside the label and is smoothed more (``auto_sigma``). The
    skeleton of a vessel that ends inside the image stops about one radius before the end of the
    label, so the ends of leaf edges are continued in a straight line to the label's surface.

    The radius is the distance to the background within the voxel's slice. Whatever the vessel's
    orientation, a tilted tube cuts every slice in an ellipse whose smaller half-axis is the tube's
    radius, and this distance is not inflated by the blur along z, while the 3D distance would be
    limited by the label's height. The radius measured on a thresholded label is the label's
    half-width, which is larger than the vessel's: by 16 to 51 percent with the 3D segmentation
    defaults (vasynth log E036) and 14 to 41 percent with the 2D ones (E044), depending on the
    microscope and the threshold. On ideal 3D labels, the length density is within 2 percent of the
    true one and the radius within 2 percent (E036); on drawn 2D shapes the length is within 2.5
    percent (E044).

    A junction (a node with three or more edges) occupies a region of the label where the vessels
    meet, and the radius there is the blob's, not a vessel's. The region is defined once, here, and
    every function that needs it reads the attributes below: it is the set of points closer to the
    junction's center than the junction's in-plane radius, with distances along z divided by the
    label's elongation, since the label, and the blob, is taller than wide by that factor.

    A 2D graph is measured by lifting it to a 3D graph of one slice, and the results are copied
    back.

    Lengths and radii are in the unit of the spacing. Each node gets ``radius``, its in-plane
    radius (the largest radius along its edges when its center lies outside the label). Each edge
    gets:

    - ``smoothed_path``: the smoothed centerline, an (n, ndim) array in voxel coordinates from the
      center of node min(u, v) to the center of node max(u, v), with leaf ends extended to the
      label's surface;
    - ``length``: the length of ``smoothed_path``;
    - ``length_outside_junctions``: the length of the parts of ``smoothed_path`` outside the
      junction regions at its ends;
    - ``junction_trim``: the numbers of voxels of ``skeleton_path`` that lie inside the junction
      regions at its start and at its end (their smoothed positions do), 0 at an end that is not a
      junction; ``pyvane.graph.map_label_to_centerline`` assigns the label around them to the
      junctions;
    - ``radii``: the radius at each voxel of ``skeleton_path`` (NaN outside the label);
    - ``mean_radius``, ``min_radius``, ``max_radius``: statistics of the radius along
      ``smoothed_path``, leaving out the points inside the junction regions;
    - ``tortuosity``: ``length`` divided by the distance between the two ends (NaN for an edge from
      a node to itself).

    The voxel size is the label's ``corrected_spacing`` when the label is a Volume (the z spacing
    multiplied by the axial correction), and otherwise the one the graph records
    (``corrected_spacing``).

    Args:
        graph: The refined graph (``pyvane.refinement``), changed in place.
        label: The binary label the graph was made from, a Volume or an array.
    """
    if isinstance(label, Volume):
        spacing, label = label.corrected_spacing, label.data
    else:
        spacing, label = corrected_spacing(graph), label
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


# Smallest radius assigned to a point inside the label
MIN_RADIUS = 0.5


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


def path_length(points: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    """The length of a polyline, in the units of ``spacing``."""
    steps = np.diff(points, axis=0) * np.asarray(spacing, float)
    return float(np.linalg.norm(steps, axis=1).sum())


def point_radii(points: np.ndarray, label: np.ndarray, inplane_distance: np.ndarray) -> np.ndarray:
    """The in-plane radius at each point, read at the nearest voxel; NaN for points outside the
    label.
    """
    voxels = np.round(points).astype(int)
    voxels = tuple(np.clip(voxels, 0, np.array(label.shape) - 1).T)
    radii = np.minimum(inplane_distance[voxels], MAX_RADIUS).astype(float)
    return np.where(label[voxels], np.maximum(radii, MIN_RADIUS), np.nan)


def _node_radii(graph: nx.MultiGraph, label: np.ndarray, inplane_distance: np.ndarray,
                point_radius: dict) -> dict:
    """The in-plane radius of every node, in voxels: the distance to the background within the
    slice at its center. When the center lies outside the label, the largest radius along the
    smoothed paths of its edges is used instead (1 if they have none).

    Args:
        point_radius: The in-plane radius at each point of each edge's smoothed path, keyed by
            (u, v, key).
    """
    radii = {}
    for node, data in graph.nodes(data=True):
        center = tuple(np.asarray(data["center"], int))
        if label[center]:
            radii[node] = min(float(inplane_distance[center]), MAX_RADIUS)
            continue
        along = [r for (u, v, _), r in point_radius.items()
                 if node in (u, v) and np.isfinite(r).any()]
        radii[node] = float(max(np.nanmax(r) for r in along)) if along else 1.0
    return radii


def is_junction(graph: nx.MultiGraph, node) -> bool:
    """Whether a node is a junction: a node with three or more edges."""
    return graph.degree(node) >= 3


def _inside_junction(graph: nx.MultiGraph, node, points: np.ndarray, radius_vox: float,
                     z_scale: float) -> np.ndarray:
    """Mask of the points inside the region of a junction node: the points closer to its center
    than its in-plane radius, with the z distance multiplied by ``z_scale``. All False for a node
    that is not a junction.
    """
    if not is_junction(graph, node):
        return np.zeros(len(points), bool)
    center = np.asarray(graph.nodes[node]["center"], float)
    scaled_offsets = (points - center) * [z_scale, 1.0, 1.0]
    return np.linalg.norm(scaled_offsets, axis=1) <= radius_vox


def _leading_count(mask: np.ndarray) -> int:
    """The number of True values at the start of ``mask``."""
    false = np.flatnonzero(~mask)
    return int(false[0]) if len(false) else len(mask)


def _radius_stats(radii: np.ndarray, outside_junctions: np.ndarray) -> tuple[float, ...]:
    """Mean, min and max radius of the points outside the junctions, or of all points if none
    of those is in the label; NaN if no point is in the label.
    """
    selected = radii[outside_junctions]
    if not np.isfinite(selected).any():
        selected = radii
    if not np.isfinite(selected).any():
        return float("nan"), float("nan"), float("nan")
    return float(np.nanmean(selected)), float(np.nanmin(selected)), float(np.nanmax(selected))


def _extend_to_label_surface(points: np.ndarray, label: np.ndarray, max_distance: float,
                             n_direction: int = 5, step: float = 0.5) -> np.ndarray | None:
    """Point where the path, continued straight beyond its last point, leaves the label or the
    image.

    The direction is that from the point ``n_direction`` positions before the end to the last
    point. Returns None if the path cannot be continued (no direction, or the next step is
    already outside the label).

    Args:
        points: (n, 3) path ending at the tip to extend.
        label: The binary image.
        max_distance: Maximum extension (voxels).
        n_direction: Number of points over which the direction is measured.
        step: Step of the march along the direction (voxels).
    """
    tip = points[-1]
    direction = tip - points[max(len(points) - 1 - n_direction, 0)]
    norm = np.linalg.norm(direction)
    if norm < 1e-6 or max_distance <= 0:
        return None
    direction = direction / norm
    shape = np.array(label.shape)
    distance = 0.0
    while distance + step <= max_distance:
        voxel = np.round(tip + (distance + step) * direction).astype(int)
        if np.any(voxel < 0) or np.any(voxel >= shape) or not label[tuple(voxel)]:
            break
        distance += step
    return tip + distance * direction if distance > 0 else None


def _extend_leaf_tips(graph: nx.MultiGraph, points: np.ndarray, first_node, last_node,
                      label: np.ndarray, max_distance: float) -> np.ndarray:
    """Continues the ends of the path that are leaves (degree 1) to the label surface."""
    if graph.degree(last_node) == 1:
        new_end = _extend_to_label_surface(points, label, max_distance)
        if new_end is not None:
            points = np.vstack([points, new_end[None]])
    if graph.degree(first_node) == 1:
        new_start = _extend_to_label_surface(points[::-1], label, max_distance)
        if new_start is not None:
            points = np.vstack([new_start[None], points])
    return points


def _measure_edge(graph: nx.MultiGraph, u, v, key, points: np.ndarray, point_radius: np.ndarray,
                  node_radius: dict, label: np.ndarray, inplane_distance: np.ndarray,
                  z_scale: float, extend_tips: bool, spacing) -> dict:
    """The geometry of one edge, as the attributes described in ``measure_edges``.

    Args:
        points: The edge's smoothed path, before its leaf ends are extended.
        point_radius: The in-plane radius at each of ``points``, in voxels.
        node_radius: The in-plane radius of every node, in voxels (``_node_radii``).
        z_scale: The factor of z distances in the junction regions (``_inside_junction``).
    """
    first_node, last_node = sorted((u, v))
    is_loop = first_node == last_node
    # in-plane radii are distances within a z slice
    radius_scale = float(np.mean(np.asarray(spacing, float)[1:]))

    def junction_masks(pts):
        return (_inside_junction(graph, first_node, pts, node_radius[first_node], z_scale),
                _inside_junction(graph, last_node, pts, node_radius[last_node], z_scale))

    inside_first, inside_last = junction_masks(points)
    mean_radius, min_radius, max_radius = _radius_stats(point_radius, ~(inside_first | inside_last))
    # points[1:-1] are the smoothed positions of the skeleton path's voxels
    junction_trim = (_leading_count(inside_first[1:-1]), _leading_count(inside_last[1:-1][::-1]))

    # The skeleton stops about one radius before the end of a vessel
    if extend_tips and not is_loop and np.isfinite(mean_radius):
        points = _extend_leaf_tips(graph, points, first_node, last_node, label,
                                   max_distance=2 * mean_radius)

    inside_first, inside_last = junction_masks(points)
    outside = ~(inside_first | inside_last)
    steps = np.linalg.norm(np.diff(points, axis=0) * np.asarray(spacing, float), axis=1)
    length = float(steps.sum())
    end_to_end = path_length(points[[0, -1]], spacing)
    if is_loop or end_to_end <= 1e-9:
        tortuosity = float("nan")
    else:
        tortuosity = length / end_to_end
    path = np.asarray(graph[u][v][key]["skeleton_path"]).reshape(-1, 3)
    return {"smoothed_path": points,
            "radii": point_radii(path, label, inplane_distance) * radius_scale,
            "mean_radius": mean_radius * radius_scale,
            "min_radius": min_radius * radius_scale,
            "max_radius": max_radius * radius_scale,
            "length": length,
            "length_outside_junctions": float(steps[outside[:-1] & outside[1:]].sum()),
            "junction_trim": junction_trim,
            "tortuosity": tortuosity}


def _measure_edges(graph: nx.MultiGraph, label: np.ndarray, spacing=None,
                   inplane_distance: np.ndarray | None = None, elongation: float | None = None,
                   sigma: float | str = "auto", extend_tips: bool = True) -> None:
    """Writes the measured geometry of every edge and the radius of every node, in place (the method
    of ``measure_edges``).

    Args:
        graph: The graph, with node ``center`` and edge ``skeleton_path`` attributes.
        label: The 2D or 3D binary label the graph was made from.
        spacing: The voxel size, one value per axis (None for 1 along every axis).
        inplane_distance: The distance to the background within each slice
            (``label_geometry.inplane_distance_to_background``); computed when None.
        elongation: The label's elongation (``label_geometry.label_elongation``); when None, read
            from ``graph.graph["elongation"]`` or measured at the edge paths. In 3D it is stored in
            ``graph.graph["elongation"]``.
        sigma: The smoothing in points, or "auto" (``auto_sigma``).
        extend_tips: Whether the ends of leaf edges are continued to the label's surface, by at most
            two mean radii.
    """
    if spacing is None:
        spacing = (1.0,) * np.ndim(label)
    if len(spacing) != np.ndim(label):
        raise ValueError(f"spacing {tuple(spacing)} does not match a {np.ndim(label)}D image")
    if np.ndim(label) == 2:
        _measure_edges_2d(graph, label, spacing, inplane_distance, sigma, extend_tips)
        return
    if inplane_distance is None:
        inplane_distance = inplane_distance_to_background(label)
    if elongation is None:
        elongation = graph.graph.get("elongation")
    if elongation is None:
        paths = [np.asarray(d["skeleton_path"]).reshape(-1, 3) for *_, d in graph.edges(data=True)]
        voxels = np.vstack(paths) if paths else np.zeros((0, 3), int)
        elongation = label_elongation(label, inplane_distance, voxels.astype(int))
    graph.graph["elongation"] = float(elongation)
    if sigma == "auto":
        sigma = auto_sigma(elongation)
    # The label is taller than wide by the elongation, and so are the junction regions
    z_scale = 1.0 / max(1.0, elongation)
    points = {(u, v, key): smooth_path(edge_centerline(graph, u, v, key), sigma)
              for u, v, key in graph.edges(keys=True)}
    point_radius = {edge: point_radii(p, label, inplane_distance) for edge, p in points.items()}
    node_radius = _node_radii(graph, label, inplane_distance, point_radius)
    for u, v, key in graph.edges(keys=True):
        geometry = _measure_edge(graph, u, v, key, points[(u, v, key)], point_radius[(u, v, key)],
                                 node_radius, label, inplane_distance, z_scale, extend_tips,
                                 spacing)
        graph[u][v][key].update(geometry)
    radius_scale = float(np.mean(np.asarray(spacing, float)[1:]))
    for node, radius in node_radius.items():
        graph.nodes[node]["radius"] = radius * radius_scale


MEASURED_ATTRIBUTES = ("radii", "mean_radius", "min_radius", "max_radius", "length",
                       "length_outside_junctions", "junction_trim", "tortuosity")


def lift_to_one_slice(graph: nx.MultiGraph) -> nx.MultiGraph:
    """A copy of a 2D graph as a 3D graph of one slice: z = 0 is prepended to node centers and edge
    paths.
    """
    lifted = nx.MultiGraph(**graph.graph)
    for node, data in graph.nodes(data=True):
        lifted.add_node(node, **{**data, "center": np.r_[0, np.asarray(data["center"])]})
    for u, v, key, data in graph.edges(keys=True, data=True):
        path = np.asarray(data["skeleton_path"]).reshape(-1, 2)
        lifted_path = np.column_stack([np.zeros(len(path), path.dtype), path])
        lifted.add_edge(u, v, key, **{**data, "skeleton_path": lifted_path})
    return lifted


def _measure_edges_2d(graph: nx.MultiGraph, label: np.ndarray, spacing, inplane_distance, sigma,
                      extend_tips: bool) -> None:
    """Measures a 2D graph through a 3D graph of one slice, and copies the results back."""
    lifted = lift_to_one_slice(graph)
    if inplane_distance is not None:
        inplane_distance = np.asarray(inplane_distance)[None]
    _measure_edges(lifted, np.asarray(label)[None], (1.0, *np.asarray(spacing, float)),
                   inplane_distance=inplane_distance, elongation=1.0, sigma=sigma,
                   extend_tips=extend_tips)
    for u, v, key, data in lifted.edges(keys=True, data=True):
        target = graph[u][v][key]
        target["smoothed_path"] = data["smoothed_path"][:, 1:]
        for name in MEASURED_ATTRIBUTES:
            target[name] = data[name]
    for node, radius in lifted.nodes(data="radius"):
        graph.nodes[node]["radius"] = radius
