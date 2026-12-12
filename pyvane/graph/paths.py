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


def loop_erased(points: np.ndarray) -> np.ndarray:
    """The sequence of voxels without the parts that come back to a voxel already visited: when a
    voxel appears a second time, the voxels since its first appearance are dropped. Consecutive
    voxels that were adjacent stay adjacent.
    """
    points = np.asarray(points)
    kept, position = [], {}
    for point in map(tuple, points):
        if point in position:
            for dropped in kept[position[point] + 1:]:
                del position[dropped]
            del kept[position[point] + 1:]
        else:
            position[point] = len(kept)
            kept.append(point)
    return np.array(kept, np.int32).reshape(-1, points.shape[-1] if points.ndim == 2 else 3)


@njit
def _arc_length_numba(path: np.ndarray, center_u: np.ndarray, center_v: np.ndarray,
                      z_scale: float) -> float:
    """The length of the line from ``center_u`` through the points of ``path`` to ``center_v``,
    with steps along z (the first axis in 3D) multiplied by ``z_scale``; the method of
    ``arc_length``.
    """
    n_dims = center_u.shape[0]
    n_points = path.shape[0]
    scale = np.ones(n_dims)
    if n_dims == 3:
        scale[0] = z_scale

    def step(a, b):
        dist_sq = 0.0
        for j in range(n_dims):
            diff = (a[j] - b[j]) * scale[j]
            dist_sq += diff * diff
        return np.sqrt(dist_sq)

    if n_points == 0:
        return step(center_u, center_v)
    length = step(center_u, path[0])
    for i in range(1, n_points):
        length += step(path[i], path[i - 1])
    length += step(path[n_points - 1], center_v)
    return length


def arc_length(graph: nx.MultiGraph, path: np.ndarray, u, v, z_scale: float = 1.0) -> float:
    """The length of an edge: the line from the center of one node, through the voxels of its
    skeleton path, to the center of the other, in voxels.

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
    center_u = np.array(graph.nodes[u]["center"], dtype=np.int32)
    center_v = np.array(graph.nodes[v]["center"], dtype=np.int32)
    path = np.asarray(path).reshape(-1, len(center_u))
    return _arc_length_numba(path, center_u, center_v, float(z_scale))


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
    from_end = np.cumsum(np.linalg.norm(np.diff(points[::-1], axis=0), axis=1))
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
