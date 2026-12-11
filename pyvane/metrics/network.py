"""Measures of the whole vessel network from a measured graph, optionally restricted to regions of
interest.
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
    """The volume of the image in cubic micrometres, or for a 2D graph its area in square
    micrometres; with ``roi``, the volume or area of the region. The image's shape and voxel size
    are read from the graph, with z distances multiplied by the axial correction.

    Args:
        graph: A graph measured by ``measure_edges``.
        roi: A region of interest, a binary mask of the image's shape or, for a 3D graph, a 2D mask
            applied to every slice (``measure_rois`` explains how it restricts the measure). None
            measures the whole image.
    """
    spacing = np.asarray(measure_spacing(graph))
    shape = _image_shape(graph)
    if roi is None:
        return float(np.prod(np.asarray(shape) * spacing))
    roi = _roi_mask(graph, roi)
    voxels = np.count_nonzero(roi) * (shape[0] if roi.ndim < len(shape) else 1)
    return float(voxels * np.prod(spacing))


def total_length(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """The total length of the vessels, in micrometres: the sum of the lengths of the edges'
    smoothed centerlines (``points``).

    Args:
        graph: A graph measured by ``measure_edges``.
        roi: A region of interest, a binary mask of the image's shape or, for a 3D graph, a 2D mask
            applied to every slice (``measure_rois`` explains how it restricts the measure). None
            measures the whole image.
    """
    return float(_edge_lengths(graph, roi).sum())


def length_density(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """The length density of the vessels: millimetres of vessel per cubic millimetre of the image
    (or of the region), or per square millimetre for a 2D graph.

    Args:
        graph: A graph measured by ``measure_edges``.
        roi: A region of interest, a binary mask of the image's shape or, for a 3D graph, a 2D mask
            applied to every slice (``measure_rois`` explains how it restricts the measure). None
            measures the whole image.
    """
    return (total_length(graph, roi) / UM_PER_MM) / _volume_mm(graph, roi)


def branch_points(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> int:
    """The number of branch points, the nodes with three or more edges; with ``roi``, of those whose
    center lies in the region.

    Args:
        graph: A graph measured by ``measure_edges``.
        roi: A region of interest, a binary mask of the image's shape or, for a 3D graph, a 2D mask
            applied to every slice (``measure_rois`` explains how it restricts the measure). None
            measures the whole image.
    """
    centers = np.array([graph.nodes[n]["center"] for n, degree in graph.degree() if degree >= 3], int)
    if roi is None or len(centers) == 0:
        return len(centers)
    return int(np.count_nonzero(_inside(_roi_mask(graph, roi), centers)))


def branch_point_density(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """The number of branch points per cubic millimetre of the image (or of the region), or per
    square millimetre for a 2D graph.

    Args:
        graph: A graph measured by ``measure_edges``.
        roi: A region of interest, a binary mask of the image's shape or, for a 3D graph, a 2D mask
            applied to every slice (``measure_rois`` explains how it restricts the measure). None
            measures the whole image.
    """
    return branch_points(graph, roi) / _volume_mm(graph, roi)


def mean_radius(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """The mean radius of the vessels, in micrometres: the mean of the edges' ``mean_radius``, each
    weighted by the edge's length (inside the region, with ``roi``). NaN when no edge has a radius.

    Args:
        graph: A graph measured by ``measure_edges``.
        roi: A region of interest, a binary mask of the image's shape or, for a 3D graph, a 2D mask
            applied to every slice (``measure_rois`` explains how it restricts the measure). None
            measures the whole image.
    """
    return _weighted_edge_mean(graph, "mean_radius", roi)


def mean_tortuosity(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> float:
    """The mean tortuosity of the vessels: the mean of the edges' ``tortuosity`` (length divided by
    the distance between the two ends), each weighted by the edge's length (inside the region, with
    ``roi``). Edges from a node to itself, whose tortuosity is undefined, are left out.

    Args:
        graph: A graph measured by ``measure_edges``.
        roi: A region of interest, a binary mask of the image's shape or, for a 3D graph, a 2D mask
            applied to every slice (``measure_rois`` explains how it restricts the measure). None
            measures the whole image.
    """
    return _weighted_edge_mean(graph, "tortuosity", roi)


def summary(graph: nx.MultiGraph, roi: np.ndarray | None = None) -> dict:
    """All the measures of this module, in a dictionary keyed by the names of their functions.

    Args:
        graph: A graph measured by ``measure_edges``.
        roi: A region of interest, a binary mask of the image's shape or, for a 3D graph, a 2D mask
            applied to every slice (``measure_rois`` explains how it restricts the measure). None
            measures the whole image.
    """
    measures = (image_volume, total_length, length_density, branch_points, branch_point_density,
                mean_radius, mean_tortuosity)
    return {measure.__name__: measure(graph, roi) for measure in measures}


def measure_rois(graph: nx.MultiGraph, rois: np.ndarray,
                 measure: Callable[[nx.MultiGraph, np.ndarray], object] = summary) -> dict:
    """A measure computed separately in each region of a region-of-interest image.

    When a measure is restricted to a region of interest, a segment of an edge's smoothed centerline
    counts when the voxel nearest to its end point lies in the region, a branch point counts when
    its center does, and densities are per volume (or area) of the region.

    Args:
        graph: A graph measured by ``measure_edges``.
        rois: The regions, as an image of the image's shape or, for a 3D graph, a 2D image applied
            to every slice. A binary image defines one region per connected component (with full
            connectivity), numbered from 1; an integer image defines one region per nonzero value.
        measure: The measure, a function called as ``measure(graph, roi)`` with the boolean mask of
            one region, for example ``summary`` or ``length_density``.

    Returns:
        The measure of each region, keyed by the region's id.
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
    """``image_volume`` in cubic millimetres, or in square millimetres for a 2D graph."""
    return image_volume(graph, roi) / UM_PER_MM ** len(_image_shape(graph))


def _roi_mask(graph: nx.MultiGraph, roi: np.ndarray) -> np.ndarray:
    """``roi`` as a boolean mask, after checking that its shape is the image's, or the shape of a
    slice for a 3D graph.
    """
    roi = np.asarray(roi, bool)
    shape = _image_shape(graph)
    if roi.shape != shape and not (len(shape) == 3 and roi.shape == shape[1:]):
        raise ValueError(f"the ROI's shape {roi.shape} does not match the image's {shape}")
    return roi


def _inside(roi: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether the voxel nearest to each point lies in ``roi``; a 2D ``roi`` is tested on the last
    two coordinates.
    """
    voxels = np.round(np.asarray(points)).astype(int)[:, -roi.ndim:]
    return roi[tuple(voxels.T)]


def _edge_points(graph: nx.MultiGraph) -> list[np.ndarray]:
    points = [d.get("points") for *_, d in graph.edges(data=True)]
    if any(p is None for p in points):
        raise ValueError("the graph's edges are not measured; run pyvane.metrics.measure_edges first")
    return points


def _edge_lengths(graph: nx.MultiGraph, roi) -> np.ndarray:
    """The length of each edge in micrometres: its ``measured_length``, or with ``roi`` the length
    of the segments of its smoothed centerline whose end point lies in the region.
    """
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
    """The mean of an edge attribute over the edges where it is finite, weighted by the edges'
    lengths (inside ``roi``); NaN when there are none.
    """
    weights = _edge_lengths(graph, roi)
    values = np.array([d[attribute] for *_, d in graph.edges(data=True)], float)
    finite = np.isfinite(values) & (weights > 0)
    return float(np.average(values[finite], weights=weights[finite])) if finite.any() else float("nan")
