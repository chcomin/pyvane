"""The line-fit tortuosity of the vessels, a local measure of how much they bend at a given
scale: the mean distance of a vessel's centerline to straight lines fitted within windows of that
size. It differs from the ``tortuosity`` of each edge (``measure_edges``), the edge's length divided
by the distance between its ends.
"""

import networkx as nx
import numpy as np

from pyvane.graph.paths import cumulative_lengths, path_length
from pyvane.metrics.edges import corrected_spacing


def line_fit_tortuosity(graph: nx.MultiGraph, scale: float, exclude_ends: bool = True) -> float:
    """The mean line-fit tortuosity of the vessels, in the unit of the spacing.

    At each point of an edge's smoothed path (``smoothed_path``), the points within ``scale`` / 2 of
    it are fitted with a straight line, and the mean distance of those points to the
    line measures how much the vessel bends around that point: 0 for a straight vessel, larger for a
    vessel that curves within a window of the size of ``scale``. The values are averaged along each
    edge and then over the edges longer than ``scale`` / sqrt(2), NaN when there are none (a small
    image or a large scale). Unlike the ``tortuosity`` attribute of each edge, which is the edge's
    length divided by the distance between its ends, this measure depends on the scale and not on
    how long the edge is.

    Args:
        graph: A graph measured by ``measure_edges``.
        scale: The size of the window, in the unit of the spacing. Smaller values capture fine local
            bends; larger values only broad changes of direction.
        exclude_ends: Whether the points near the ends of an edge, where the window would extend
            beyond the edge, are left out.
    """
    if any("smoothed_path" not in d for *_, d in graph.edges(data=True)):
        raise ValueError("the graph's edges are not measured; run pyvane.metrics.measure_edges first")
    return _tortuosity(graph, scale, scale / 2**0.5, graph_reduction_func=_mean,
                       path_reduction_func=_mean, spacing=corrected_spacing(graph),
                       exclude_ends=exclude_ends, path_attr="smoothed_path")


def _mean(x):
    """The arithmetic mean of a sequence."""

    return sum(x)/len(x)

def _fit_line(path):
    """Fits a straight line to the points in ``path`` using arc-length parameterisation.

    Returns equally-spaced (along the original path) points projected onto the
    best-fit straight line.

    Args:
        path: List of coordinate tuples representing the path.

    Returns:
        List of 1D arrays, one per spatial coordinate axis, each with the same length
        as ``path``, containing the fitted line coordinates.
    """

    path = np.array(path)

    along = cumulative_lengths(path)
    s = along / along[-1]

    fitted_coord = []
    for coord in path.T:
        slope, intercept = np.polyfit(s, coord, 1)
        fitted_coord.append(slope*s + intercept)

    return fitted_coord

def _point_to_path_distance(point, path):
    """Computes the Euclidean distance from a single point to every point in a path.

    Args:
        point: A single coordinate tuple.
        path: Array of shape (N, D) containing path coordinates.

    Returns:
        Array of length N with the distance from ``point`` to each path point.
    """

    return np.sqrt(np.sum((path-point)**2, axis=1))

def _vector_norm(vector):
    """Computes the Euclidean norm of a vector.

    Args:
        vector: The input vector.

    Returns:
        The Euclidean norm as a float.
    """

    return np.sqrt(np.sum(vector**2))

def _points_to_line_distance(points, v1, v2):
    """Computes the perpendicular distance from each point to a line defined by two points.

    Args:
        points: Single coordinate tuple or array of shape (N, D).
        v1: First point defining the line.
        v2: Second point defining the line.

    Returns:
        Array of perpendicular distances, one per input point.
    """

    points, v1, v2 = np.array(points), np.array(v1), np.array(v2)

    if points.ndim==1:
        points = points[None]

    # Line versor
    v12 = v2 - v1
    n12 = v12/_vector_norm(v12)

    # Vector from v1 to points
    v1p = v1 - points

    # Scalar product between v1p and n12 (i.e., size of v1p projected into n12)
    v1pProjn12 = np.sum(v1p*n12, axis=1)
    v1pProjn12 = v1pProjn12.reshape(points.shape[0], 1)

    # Vector from points to the closest point in the line
    vpx = v1p - v1pProjn12*n12

    # Norm of all vectors in vpx
    distances = np.sqrt(np.sum(vpx**2, axis=1))

    return distances

def _window_around(path, point_index, radius):
    """Extracts the segment of ``path`` within ``radius`` of a reference point.

    Args:
        path: List of coordinate tuples representing the path.
        point_index: Index of the reference point in ``path``.
        radius: Maximum distance from the reference point to include.

    Returns:
        Array containing the extracted path segment.
    """

    path = np.array(path)
    point = path[point_index]

    dist = _point_to_path_distance(point, path)
    ind_left, _ = _window_start(path, point_index, radius, dist)
    ind_right, _ = _window_end(path, point_index, radius, dist)

    edge_segment = path[ind_left:ind_right]

    return edge_segment

def _window_start(path, point_index, radius, dist=None):
    """Finds the starting index of the path segment centred on ``point_index``.

    Args:
        path: List of coordinate tuples.
        point_index: Index of the reference point in ``path``.
        radius: Maximum distance from the reference point to include.
        dist: Optional precomputed distances from the reference point to all path points.

    Returns:
        A tuple (ind_left, is_left_border). ``ind_left`` is the starting index of the
        segment. ``is_left_border`` is True when the segment starts at the first point.
    """

    if dist is None:
        point = path[point_index]
        dist = _point_to_path_distance(point, path)
    ind_left = point_index
    while ind_left>=0 and dist[ind_left]<=radius:
    #while ind_left>0 and dist[ind_left]<radius:    # To agree with old algorithm
        ind_left -= 1
    ind_left += 1

    if ind_left==0:
        is_left_border = True
    else:
        is_left_border = False

    return ind_left, is_left_border

def _window_end(path, point_index, radius, dist=None):
    """Finds the ending index of the path segment centred on ``point_index``.

    Args:
        path: List of coordinate tuples.
        point_index: Index of the reference point in ``path``.
        radius: Maximum distance from the reference point to include.
        dist: Optional precomputed distances from the reference point to all path points.

    Returns:
        A tuple (ind_right, is_right_border). ``ind_right`` is one past the last segment
        index (suitable for slicing). ``is_right_border`` is True when the segment ends
        at the last point.
    """

    num_points = len(path)
    if dist is None:
        point = path[point_index]
        dist = _point_to_path_distance(point, path)
    ind_right = point_index
    while ind_right<num_points and dist[ind_right]<=radius:
        ind_right += 1
    ind_right -= 1

    if ind_right==num_points-1:
        is_right_border = True
    else:
        is_right_border = False

    return ind_right+1, is_right_border

def _pointwise_tortuosity(path, scale, return_valid=True):
    """The line-fit tortuosity at each point of a path: the mean distance of the points within
    ``scale`` / 2 of the point to the straight line fitted to them.

    Args:
        path: The points of the path.
        scale: The size of the window, in the units of the path.
        return_valid: Whether the points near the ends of the path, whose window would extend
            beyond the path, are left out.

    Returns:
        The values at the points, and the indices of the first and last points whose window lies
        entirely within the path.

    Raises:
        ValueError: If the path has fewer than 2 points or ``scale`` is less than 2.
    """

    if len(path)<2 or scale<2:
        raise ValueError("Path must have at least two points for fitting.")

    num_points = len(path)
    left_border_index = num_points
    right_border_index = 0

    radius = scale/2
    idx_first_point, _ = _window_end(path, 0, radius)
    idx_first_point -= 1
    idx_last_point, _ = _window_start(path, num_points-1, radius)
    idx_last_point += 1
    left_border_index = idx_first_point
    right_border_index = idx_last_point
    if not return_valid:
        idx_first_point = 0
        idx_last_point = num_points

    path_tortuosity = []
    for point_index in range(idx_first_point, idx_last_point):

        path_segment = _window_around(path, point_index, scale/2)

        if len(path_segment)<2:
            raise ValueError("Path segment must have at least two points for fitting.")

        line_coords = _fit_line(path_segment)
        v1, v2 = [], []
        for coord in line_coords:
            v1.append(coord[0])
            v2.append(coord[-1])

        distances = _points_to_line_distance(path_segment, v1, v2)

        point_tortuosity = np.mean(distances)
        path_tortuosity.append(point_tortuosity)

    return path_tortuosity, left_border_index, right_border_index

def _path_tortuosity(path, scale, reduction_function=None, exclude_ends=True):
    """Calculates the tortuosity of a path by aggregating the values at its points.

    Args:
        path: List of coordinate tuples.
        scale: Scale at which tortuosity is evaluated.
        reduction_function: Function to reduce the tortuosity at each point to a scalar (e.g.,
            mean). Defaults to the simple average.
        exclude_ends: If True, excludes the points near the ends of the path from the calculation.

    Returns:
        Scalar tortuosity value, or None if no valid points are available.
    """

    if reduction_function is None:
        reduction_function = _mean

    pointwise_values, _, _ = _pointwise_tortuosity(path, scale, return_valid=exclude_ends)
    if len(pointwise_values)==0:
        path_tort = None
    else:
        path_tort = reduction_function(pointwise_values)

    return path_tort

def _resample_path(path, step=1.0):
    """Points along a polyline every ``step`` (in its own units), with both ends kept.

    The tortuosity at a scale assumes consecutive points about one voxel apart, as in skeleton
    paths; smoothed paths (``pyvane.metrics.measure_edges``) can have longer steps, and the axial
    correction makes steps along z longer than steps within the plane.
    """
    path = np.asarray(path, float)
    if len(path) < 2:
        return path
    arc = cumulative_lengths(path)
    positions = np.r_[np.arange(0.0, arc[-1], step), arc[-1]]
    return np.stack([np.interp(positions, arc, path[:, axis])
                     for axis in range(path.shape[1])], axis=1)

def _tortuosity(graph, scale, length_threshold, graph_reduction_func=None, path_reduction_func=None,
               spacing=(1., 1., 1.), exclude_ends=True, path_attr="skeleton_path"):
    """The line-fit tortuosity of the edges of a graph, reduced to one value (the method of
    ``line_fit_tortuosity``).

    Args:
        graph: The graph.
        scale: The size of the window, in physical units.
        length_threshold: Edges whose path is not longer than this, in physical units, are left
            out.
        graph_reduction_func: The function that combines the values of the edges (default: the
            mean).
        path_reduction_func: The function that combines the values along an edge (default: the
            mean).
        spacing: The voxel size, one value per axis.
        exclude_ends: Whether the points near the ends of the paths are left out.
        path_attr: The edge attribute holding the path: "skeleton_path" for the voxel path, or
            "smoothed_path" for the smoothed centerline, which is resampled one in-plane voxel apart
            first, in physical units (the axial correction can make the voxels taller than wide).
    """

    if graph_reduction_func is None:
        graph_reduction_func = _mean
    if path_reduction_func is None:
        path_reduction_func = _mean

    spacing = np.array(spacing)
    tortuosities = []
    paths = [np.asarray(path, float) * spacing
             for path in nx.get_edge_attributes(graph, path_attr).values()]
    if path_attr != "skeleton_path":
        paths = [_resample_path(path, step=spacing[-1]) for path in paths]
    for path in paths:
        if path_length(path) > length_threshold:
            tort_val = _path_tortuosity(
                path, scale, reduction_function=path_reduction_func, exclude_ends=exclude_ends)
            if tort_val is not None:
                tortuosities.append(tort_val)

    if not tortuosities:
        return float("nan")
    return graph_reduction_func(tortuosities)
