"""Tables of the 3x3x3 neighbourhood and the topological tests shared by the thinning methods.
Neighbourhoods are flat arrays of 27 values, indexed 9 (dz + 1) + 3 (dy + 1) + (dx + 1); the center
is 13.
"""

import numpy as np
from numba import njit

# ----- neighborhood tables (index = 9 * (dz + 1) + 3 * (dy + 1) + (dx + 1), center = 13) -----
_OFFSETS = np.array([(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
                    np.int64)


def _adjacency(kind: int) -> tuple[np.ndarray, np.ndarray]:
    """The adjacency between the 26 neighbours of a voxel (the center excluded), in compressed
    sparse row form; ``kind`` is 26 or 6.
    """
    ptr = [0]
    idx = []
    for i in range(27):
        if i != 13:
            for j in range(27):
                if j == 13 or j == i:
                    continue
                d = np.abs(_OFFSETS[i] - _OFFSETS[j])
                if (kind == 26 and d.max() <= 1) or (kind == 6 and d.sum() == 1):
                    idx.append(j)
        ptr.append(len(idx))
    return np.array(ptr, np.int64), np.array(idx, np.int64)


_ADJ26_PTR, _ADJ26 = _adjacency(26)
_ADJ6_PTR, _ADJ6 = _adjacency(6)
_IN_N18 = np.array([i != 13 and np.abs(_OFFSETS[i]).sum() <= 2 for i in range(27)])
_IS_N6 = np.array([np.abs(_OFFSETS[i]).sum() == 1 for i in range(27)])


@njit(cache=True, inline="always")
def _neighborhood(img, z, y, x, neighborhood):
    i = 0
    for dz in range(-1, 2):
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                neighborhood[i] = img[z + dz, y + dy, x + dx]
                i += 1


@njit(cache=True)
def _count_components(neighborhood, value, allowed, ptr, adj, seeds_only, is_seed):
    """The number of connected components formed by the neighbours whose value is ``value``,
    restricted to ``allowed``, with the given adjacency. With ``seeds_only``, only the components
    that contain a seed point are counted.
    """
    label = np.zeros(27, np.int64)
    stack = np.empty(27, np.int64)
    n_comp = 0
    for start in range(27):
        if start == 13 or not allowed[start] or neighborhood[start] != value or label[start]:
            continue
        n_comp += 1
        has_seed = is_seed[start]
        label[start] = n_comp
        top = 0
        stack[top] = start
        top += 1
        while top:
            top -= 1
            i = stack[top]
            for k in range(ptr[i], ptr[i + 1]):
                j = adj[k]
                if allowed[j] and neighborhood[j] == value and not label[j]:
                    label[j] = n_comp
                    has_seed = has_seed or is_seed[j]
                    stack[top] = j
                    top += 1
        if seeds_only and not has_seed:
            n_comp -= 1
    return n_comp


@njit(cache=True)
def _is_simple(neighborhood, all_true, in_n18, is_n6, p26, a26, p6, a6):
    """Whether the center of a neighbourhood is a simple point, one whose deletion does not change
    the topology (26-connectivity for the object, 6-connectivity for the background). It is when its
    26-neighbourhood contains exactly one 26-connected component of object points and its
    18-neighbourhood exactly one 6-connected component of background points 6-adjacent to it
    (topological numbers T26 = T6 = 1, Bertrand and Malandain 1994). Deleting simple points one at a
    time preserves the topology.
    """
    if _count_components(neighborhood, 1, all_true, p26, a26, False, all_true) != 1:
        return False
    return _count_components(neighborhood, 0, in_n18, p6, a6, True, is_n6) == 1


@njit(cache=True, inline="always")
def _is_endpoint(neighborhood):
    """Whether the center of a neighbourhood is an end point: it has exactly one object
    neighbour.
    """
    s = 0
    for i in range(27):
        if i != 13 and neighborhood[i]:
            s += 1
    return s == 1
