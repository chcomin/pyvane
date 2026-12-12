"""Measures of the shape of a binary vessel label that the refinement and the measures share: the
vessel radius map, the elongation of the label along z, and the distance between two paths in units
of the label's width.
"""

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

