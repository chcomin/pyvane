"""Computations on voxel paths shared by the graph and refinement modules: straight lines,
shortest paths, arc lengths, and the parts of a path that lie inside junctions.
"""

import heapq
import itertools
import math
from collections.abc import Callable
from typing import Any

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
    """The voxels of the Bresenham line from ``start`` to ``end``, in 2D or 3D, both ends excluded;
    possibly none.
    """
    start, end = np.asarray(start, np.int32), np.asarray(end, np.int32)
    if len(start) == 2:
        line = bresenham_3d(np.r_[0, start].astype(np.int32), np.r_[0, end].astype(np.int32))
        return line[1:-1, 1:]
    return bresenham_3d(start, end)[1:-1]


def shortest_voxel_path(
        start, is_goal: Callable[[tuple], bool], is_allowed: Callable[[tuple], bool],
        ) -> np.ndarray | None:
    """The shortest path of adjacent voxels from ``start`` to the nearest voxel for which
    ``is_goal`` holds, through voxels for which ``is_allowed`` holds. Voxels are adjacent when they
    touch by a face, an edge or a corner (26 neighbours in 3D, 8 in 2D), and each step weighs its
    length.

    Args:
        start: The first voxel; it need not be allowed.
        is_goal: Tells whether a voxel, given as a tuple, ends the path.
        is_allowed: Tells whether the path may go through a voxel, given as a tuple.

    Returns:
        The voxels from the start to the goal, both included, as an (n, ndim) array; None if no goal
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


def without_retracing(points: np.ndarray) -> np.ndarray:
    """The sequence of voxels without the parts where it goes back over the voxels it has just
    visited, such as a path joined to a node center that walks into the node's cluster and back
    out the same way.

    A voxel equal to the one before it is dropped, and so is a return to a voxel visited one or two
    voxels before, with the voxels in between: a step back (A, B, A becomes A) or a corner cut back
    (A, B, C, A, with the three voxels adjacent to each other, becomes A). Repeated, this removes a
    longer way out and back: x c1 c2 n c2 c1 y becomes x c1 y. Such returns enclose no voxel. A
    return after three or more voxels, the fewest that can go around a voxel, is kept as it is, so
    that a real loop, such as a ring closing on the voxel it started from, is never removed.
    Consecutive voxels that were adjacent stay adjacent.
    """
    points = np.asarray(points)
    kept = []
    for point in map(tuple, points):
        if point in kept[-3:]:
            del kept[len(kept) - kept[::-1].index(point):]
            continue
        kept.append(point)
    return np.array(kept, np.int32).reshape(-1, points.shape[-1] if points.ndim == 2 else 3)


@njit
def _step_lengths_numba(points: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The lengths of the steps between consecutive points, each axis multiplied by ``scale``; the
    method of ``step_lengths``.
    """
    n_dims = points.shape[1]
    lengths = np.empty(max(points.shape[0] - 1, 0))
    for i in range(1, points.shape[0]):
        dist_sq = 0.0
        for j in range(n_dims):
            diff = (points[i, j] - points[i - 1, j]) * scale[j]
            dist_sq += diff * diff
        lengths[i - 1] = np.sqrt(dist_sq)
    return lengths


@njit
def _path_length_numba(points: np.ndarray, scale: np.ndarray) -> float:
    """The sum of ``_step_lengths_numba``, the steps added in order; the method of
    ``path_length``.
    """
    length = 0.0
    for step in _step_lengths_numba(points, scale):
        length += step
    return length


def _as_points(points: np.ndarray, scale) -> tuple[np.ndarray, np.ndarray]:
    """The points as a contiguous float array and the scale of each axis (1 when None)."""
    points = np.ascontiguousarray(points, dtype=np.float64)
    scale = np.ones(points.shape[1]) if scale is None else np.asarray(scale, np.float64)
    return points, np.ascontiguousarray(scale)


def step_lengths(points: np.ndarray, scale=None) -> np.ndarray:
    """The lengths of the steps of a polyline: the distances between consecutive points, with the
    coordinates along each axis multiplied by ``scale`` (for example the voxel size, for physical
    lengths).

    Args:
        points: The points, an (n, ndim) array.
        scale: One factor per axis; None for 1 along every axis.
    """
    return _step_lengths_numba(*_as_points(points, scale))


def cumulative_lengths(points: np.ndarray, scale=None) -> np.ndarray:
    """The position of each point of a polyline along it, from 0 at the first point: the running sum
    of its ``step_lengths``.

    Args:
        points: The points, an (n, ndim) array.
        scale: One factor per axis; None for 1 along every axis.
    """
    return np.concatenate(([0.0], np.cumsum(step_lengths(points, scale))))


def path_length(points: np.ndarray, scale=None) -> float:
    """The length of a polyline, the sum of its ``step_lengths`` added in order.

    Args:
        points: The points, an (n, ndim) array.
        scale: One factor per axis; None for 1 along every axis.
    """
    return float(_path_length_numba(*_as_points(points, scale)))


def arc_length(graph: nx.MultiGraph, path: np.ndarray, u, v, z_scale: float = 1.0) -> float:
    """The length of an edge: the line from the center of one node, through the voxels of its
    skeleton path, to the center of the other, in voxels (``path_length``).

    The path is stored from the node with the smaller id to the other, so the nodes are ordered
    here and the result does not depend on the order in which ``u`` and ``v`` are given.

    In 3D, a step along z counts ``z_scale`` voxels.

    Args:
        graph: The graph, whose nodes have a ``center``.
        path: The voxels of the edge's path, an (n, ndim) array ordered from ``min(u, v)`` to
            ``max(u, v)``.
        u: One node of the edge.
        v: The other node.
        z_scale: The length of a step along z, in voxels (3D only).
    """
    if u > v:
        u, v = v, u
    center_u = graph.nodes[u]["center"]
    n_dims = len(center_u)
    path = np.asarray(path).reshape(-1, n_dims)
    chain = np.empty((len(path) + 2, n_dims))
    chain[0], chain[1:-1], chain[-1] = center_u, path, graph.nodes[v]["center"]
    scale = np.ones(n_dims)
    if n_dims == 3:
        scale[0] = z_scale
    return float(_path_length_numba(chain, scale))


def index_back_along(points: np.ndarray, length: float) -> int:
    """The index of the point of a path that lies ``length`` back from its last point, measured
    along the path (the arc length, in the units of the points): the first point, going back from
    the end, at least that far along the path, or 0 when the path is shorter. 

    Args:
        points: The points of the path, an (n, ndim) array ending at the end of interest.
        length: The length back from the last point.
    """
    points = np.asarray(points, float)
    if length <= 0 or len(points) < 2:
        return len(points) - 1
    from_end = cumulative_lengths(points[::-1])[1:]
    reached = np.flatnonzero(from_end >= length)
    return len(points) - 2 - int(reached[0]) if len(reached) else 0


def oriented_points(graph: nx.MultiGraph, u, v, k, start) -> np.ndarray:
    """The voxels of the edge (u, v, k) from the center of node ``start`` to the center of the other
    node, both centers included, in 2D or 3D.
    """
    data = graph.edges[u, v, k]
    other = v if start == u else u
    a = np.asarray(graph.nodes[start]["center"], float)
    b = np.asarray(graph.nodes[other]["center"], float)
    path = np.asarray(data.get("skeleton_path", np.zeros((0, len(a)))), float).reshape(-1, len(a))
    if len(path) and np.linalg.norm(path[0] - a) > np.linalg.norm(path[-1] - a):
        path = path[::-1]
    return np.vstack([a, path, b])


def scalar(val: Any) -> Any:
    """The Python scalar held by a 0-dimensional numpy array; any other value is returned
    unchanged.
    """

    if hasattr(val, "item"):
        return val.item()
    else:
        return val
