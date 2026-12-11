"""Measures of the whole network, from a measured graph (``pyvane.metrics.measure_edges``).

The spacing and the image shape are read from the graph (``graph.graph["spacing"]``,
``["axial_correction"]`` and ``["img_shape"]``, set by ``pyvane.graph.build`` and
``Refiner.run``); Z distances are multiplied by the axial correction. Units:

- ``image_volume``: um3 for a 3D graph, um2 (an area) for a 2D one;
- ``total_length``: um;
- ``length_density``: mm of vessel per mm3 (3D) or per mm2 (2D);
- ``branch_points``: the nodes with three or more edges;
- ``branch_point_density``: per mm3 (3D) or per mm2 (2D);
- ``mean_radius``: um, the mean of the edges' ``mean_radius`` weighted by their length;
- ``mean_tortuosity``: the mean of the edges' ``tortuosity`` (length over end-to-end
  distance) weighted by their length; self-loops are left out.

Every measure takes an optional ``roi``: a binary mask of the image's shape, or, for a 3D graph,
a 2D mask applied to every slice. Only the parts of the edges inside it count (a segment of an
edge's ``points`` counts when its end point's nearest voxel is inside), and only the branch
points whose center is inside; the volume is the ROI's. ``measure_rois`` measures each region of
an ROI image separately.
"""

from __future__ import annotations

from collections.abc import Callable

import networkx as nx
import numpy as np
from scipy import ndimage as ndi

from pyvane.metrics.edges import measure_spacing

__all__ = [
    "branch_point_density",
    "branch_points",
    "image_volume",
    "length_density",
    "mean_radius",
    "mean_tortuosity",
    "measure_rois",
    "summary",
    "total_length",
]

UM_PER_MM = 1e3


def image_volume(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """The volume of the image (um3), or its area for a 2D graph (um2); with ``roi``, the
    ROI's."""
    spacing = np.asarray(measure_spacing(graph))
    shape = _image_shape(graph)
    if roi is None:
        return float(np.prod(np.asarray(shape) * spacing))
    roi = _roi_mask(graph, roi)
    voxels = np.count_nonzero(roi) * (shape[0] if roi.ndim < len(shape) else 1)
    return float(voxels * np.prod(spacing))


def total_length(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """The summed length of the edges' ``points``, in um."""
    return float(_edge_lengths(graph, roi).sum())


def length_density(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """mm of vessel per mm3 (3D) or per mm2 (2D)."""
    return (total_length(graph, roi) / UM_PER_MM) / _volume_mm(graph, roi)


def branch_points(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> int:
    """The number of nodes with three or more edges; with ``roi``, of those whose center is
    inside it."""
    centers = np.array([graph.nodes[n]["center"] for n, degree in graph.degree() if degree >= 3], int)
    if roi is None or len(centers) == 0:
        return len(centers)
    return int(np.count_nonzero(_inside(_roi_mask(graph, roi), centers)))


def branch_point_density(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """Branch points per mm3 (3D) or per mm2 (2D)."""
    return branch_points(graph, roi) / _volume_mm(graph, roi)


def mean_radius(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """The mean of the edges' ``mean_radius`` (um), weighted by their length (inside ``roi``);
    NaN if no edge has a radius."""
    return _weighted_edge_mean(graph, "mean_radius", roi)


def mean_tortuosity(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """The mean of the edges' ``tortuosity``, weighted by their length (inside ``roi``);
    self-loops (NaN) are left out."""
    return _weighted_edge_mean(graph, "tortuosity", roi)


def summary(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> dict:
    """Every measure of the module, by name."""
    measures = (image_volume, total_length, length_density, branch_points, branch_point_density,
                mean_radius, mean_tortuosity)
    return {measure.__name__: measure(graph, roi) for measure in measures}


def measure_rois(graph: nx.MultiGraph, rois: np.ndarray,
                 measure: Callable[[nx.MultiGraph, np.ndarray], object] = summary) -> dict:
    """``measure`` of each region of ``rois``, by region id.

    Args:
        graph: A measured graph.
        rois: Either a binary mask, whose connected components (full connectivity) are the
            regions, numbered from 1; or an integer image whose nonzero values are the region
            ids. Of the image's shape, or for a 3D graph a 2D image applied to every slice.
        measure: A function ``measure(graph, roi)``, e.g. ``summary`` or ``length_density``.
    """
    rois = np.asarray(rois)
    if rois.dtype == bool or rois.max() <= 1:
        regions, _ = ndi.label(rois > 0, np.ones((3,) * rois.ndim))
    else:
        regions = rois
    return {int(i): measure(graph, regions == i) for i in np.unique(regions) if i != 0}


def _image_shape(graph: nx.MultiGraph) -> tuple[int, ...]:
    shape = graph.graph.get("img_shape")
    if shape is None:
        raise ValueError("the graph records no image shape; build it with pyvane.graph.build")
    return tuple(shape)


def _volume_mm(graph: nx.MultiGraph, roi) -> float:
    """``image_volume`` in mm3 (3D) or mm2 (2D)."""
    return image_volume(graph, roi) / UM_PER_MM ** len(_image_shape(graph))


def _roi_mask(graph: nx.MultiGraph, roi: np.ndarray) -> np.ndarray:
    """``roi`` as a boolean mask, checked against the image shape (a 2D mask is allowed for a
    3D graph)."""
    roi = np.asarray(roi, bool)
    shape = _image_shape(graph)
    if roi.shape != shape and not (len(shape) == 3 and roi.shape == shape[1:]):
        raise ValueError(f"the ROI's shape {roi.shape} does not match the image's {shape}")
    return roi


def _inside(roi: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether the nearest voxel of each point lies in ``roi`` (a 2D ROI tests the last two
    coordinates)."""
    voxels = np.round(np.asarray(points)).astype(int)[:, -roi.ndim:]
    return roi[tuple(voxels.T)]


def _edge_points(graph: nx.MultiGraph) -> list[np.ndarray]:
    points = [d.get("points") for *_, d in graph.edges(data=True)]
    if any(p is None for p in points):
        raise ValueError("the graph's edges are not measured; run pyvane.metrics.measure_edges first")
    return points


def _edge_lengths(graph: nx.MultiGraph, roi) -> np.ndarray:
    """Each edge's length in um: its ``measured_length``, or with ``roi`` the length of the
    segments of its ``points`` whose end point is inside."""
    points = _edge_points(graph)
    if roi is None:
        return np.array([d["measured_length"] for *_, d in graph.edges(data=True)], float)
    roi = _roi_mask(graph, roi)
    spacing = np.asarray(measure_spacing(graph))
    lengths = []
    for p in points:
        steps = np.linalg.norm(np.diff(p, axis=0) * spacing, axis=1)
        lengths.append(steps[_inside(roi, p)[1:]].sum())
    return np.array(lengths, float)


def _weighted_edge_mean(graph: nx.MultiGraph, attribute: str, roi) -> float:
    """The mean of an edge attribute over the edges with a finite value, weighted by their
    length (inside ``roi``); NaN if there are none."""
    weights = _edge_lengths(graph, roi)
    values = np.array([d[attribute] for *_, d in graph.edges(data=True)], float)
    finite = np.isfinite(values) & (weights > 0)
    return float(np.average(values[finite], weights=weights[finite])) if finite.any() else float("nan")
