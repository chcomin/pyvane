"""The whole pipeline in one call: ``extract`` (docs/interface_design.md, section 5.6).

``extract(vol)`` runs every stage with its default for the data's dimension:

1. 3D only: ``resample``, which interpolates the stack along Z to slices as far apart as the
   pixels in X, so the label is made on a grid of nearly cubic voxels in the units the file
   records (the stage step for Z; vasynth E046). Every stage works in these units; an axial
   correction (``Volume.with_axial_correction``) changes the measures only (E049);
2. ``segment.LocalThreshold``: in 3D with ``AxialSharpening`` (vasynth E027), whose axial blur
   is estimated from the stack as acquired, before resampling (``optics.estimate_axial_sigma``,
   E047). If the stack has too few bright thin vessels for the estimate, the sharpening is left
   out with a warning;
3. ``skeletonize`` with Lee's method;
4. ``graph.build`` and the default ``refine.Refiner`` of the dimension;
5. ``metrics.measure_edges`` with the "smoothed" estimator.

Every stage can be given instead of its default. The stages are checked against the data's
dimension before anything runs, so a 3D configuration given a 2D image raises at once.

The configuration actually used, with the estimated blur written in, is ``Network.config``. Its
``to_dict()`` is plain data, also stored in ``graph.graph["params"]``, and
``extract(vol, **config_from_dict(d))`` runs the same pipeline again.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import networkx as nx
import numpy as np

from pyvane import refine as ref
from pyvane import segment as seg
from pyvane.graph.creation import build
from pyvane.metrics import metrics
from pyvane.optics import estimate_axial_sigma
from pyvane.skeletonization import METHODS as SKELETON_METHODS
from pyvane.skeletonization import skeletonize
from pyvane.volume import Volume, as_volume, resample as resample_volume

__all__ = ["Config", "Network", "extract", "default_config", "config_from_dict"]

MEASURE_METHODS = ("smoothed", "voxel")


@dataclass(frozen=True)
class Config:
    """The stages of one run.

    Args:
        segmentation: The segmenter.
        resample: 3D: whether the stack is resampled along Z before the segmentation.
        skeleton: The skeletonization method (``skeletonization.METHODS``).
        refinement: The refiner.
        measure: The edge measurement method ("smoothed" or "voxel"), or None for none.
    """

    segmentation: seg.LocalThreshold
    resample: bool
    skeleton: str
    refinement: ref.Refiner
    measure: str | None

    def check(self, ndim: int) -> None:
        """Raises if a stage does not work on ``ndim``-dimensional data."""
        if ndim not in (2, 3):
            raise ValueError(f"the data must be 2D or 3D, got {ndim} dimensions")
        if ndim == 2 and self.segmentation.sharpening is not None:
            raise ValueError("AxialSharpening works on 3D stacks only")
        if ndim == 2 and self.resample:
            raise ValueError("resample works on 3D stacks; a 2D image needs none")
        if self.skeleton not in SKELETON_METHODS:
            raise ValueError(f"unknown skeleton method {self.skeleton!r}; choose one of {sorted(SKELETON_METHODS)}")
        if self.measure is not None and self.measure not in MEASURE_METHODS:
            raise ValueError(f"unknown measure {self.measure!r}; choose one of {MEASURE_METHODS} or None")
        self.refinement.check(ndim)

    def to_dict(self) -> dict:
        """The configuration as plain data."""
        return {"segmentation": self.segmentation.to_dict(), "resample": self.resample,
                "skeleton": self.skeleton, "refinement": self.refinement.to_dict(), "measure": self.measure}


def config_from_dict(d: dict, steps: dict | None = None) -> dict:
    """The keyword arguments of ``extract`` recorded by ``Config.to_dict``: ``extract(vol,
    **config_from_dict(d))`` runs the same pipeline. ``steps``: classes of refinement steps that
    are not pyvane's, by name (``refine.from_dict``)."""
    return {"segmentation": seg.LocalThreshold.from_dict(d["segmentation"]), "resample": d["resample"],
            "skeleton": d["skeleton"], "refinement": ref.from_dict(d["refinement"], steps),
            "measure": d["measure"]}


def default_config(vol: Volume) -> Config:
    """The defaults of the module docstring for ``vol``, with the axial blur estimated from it
    in 3D."""
    if vol.ndim == 2:
        return Config(seg.default(2), False, "lee", ref.default(2), "smoothed")
    return Config(_default_segmentation_3d(vol), True, "lee", ref.default(3), "smoothed")


def _default_segmentation_3d(vol: Volume) -> seg.LocalThreshold:
    """``segment.default(3)`` with the axial sharpening, its blur estimated from ``vol`` with the
    segmenter's own smoothing and background window; without sharpening if the estimate fails."""
    segmenter = seg.default(3)
    smoothing_xy = float(np.broadcast_to(np.asarray(segmenter.smoothing_um, float), (3,))[1])
    try:
        sigma = estimate_axial_sigma(vol, smoothing_um=smoothing_xy,
                                     background_radius_px=segmenter.background_radius_px)
    except ValueError as error:
        warnings.warn(f"no axial sharpening: {error}")
        return segmenter
    return seg.default(3, sharpening=seg.AxialSharpening(sigma))


@dataclass
class Network:
    """The result of ``extract``.

    Args:
        volume: The image the label was made from (resampled, in 3D by default).
        label: The binary label, a Volume.
        skeleton: The skeleton, a Volume.
        raw_graph: The graph of the skeleton before refinement (``graph.build``).
        graph: The refined (and measured) graph.
        decisions: The refinement's decisions (``refine.Decision``).
        config: The configuration used.
    """

    volume: Volume
    label: Volume
    skeleton: Volume
    raw_graph: nx.MultiGraph
    graph: nx.MultiGraph
    decisions: list
    config: Config

    def measures(self) -> dict:
        """Summary measures of the network, with the spacing taken as um and Z distances
        multiplied by the stack's axial correction (``Volume.measure_spacing``):

        - ``region``: the image's volume (um3) or area (um2);
        - ``total_length_um``: the summed length of the edges;
        - ``length_density``: mm of vessel per mm3 (3D) or per mm2 (2D);
        - ``branch_points``: the nodes with three or more edges;
        - ``branch_point_density``: per mm3 (3D) or per mm2 (2D);
        - ``mean_radius_um``: the mean of the edges' radii, weighted by their length;
        - ``mean_tortuosity``: the mean of the edges' length over end-to-end distance,
          weighted by their length (self-loops left out).

        The lengths and radii are those of ``config.measure``; with no measure, the voxel
        paths' lengths and no radius or tortuosity.
        """
        graph = self.graph
        spacing = np.array(self.label.measure_spacing)
        region = float(np.prod(np.array(self.label.shape) * spacing))
        mm_region = region * 1e-3 ** self.label.ndim
        edges = [d for *_, d in graph.edges(data=True)]
        if self.config.measure is None:
            total = metrics.total_length(graph, spacing, geometry="voxel")
            radius = tortuosity = float("nan")
        else:
            lengths = np.array([d["measured_length"] for d in edges], float)
            total = float(lengths.sum())
            radius = _weighted_mean([d["mean_radius"] for d in edges], lengths)
            tortuosity = _weighted_mean([d["tortuosity"] for d in edges], lengths)
        branch_points = metrics.num_branch_points(graph)
        return {"region": region, "total_length_um": total, "length_density": total * 1e-3 / mm_region,
                "branch_points": branch_points, "branch_point_density": branch_points / mm_region,
                "mean_radius_um": radius, "mean_tortuosity": tortuosity}


def _weighted_mean(values, weights) -> float:
    """The mean of the finite values, weighted; NaN if there are none."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    finite = np.isfinite(values) & (weights > 0)
    return float(np.average(values[finite], weights=weights[finite])) if finite.any() else float("nan")


def extract(vol, spacing=None, *, segmentation: seg.LocalThreshold | None = None,
            resample: bool | None = None, skeleton: str = "lee", refinement: ref.Refiner | None = None,
            measure: str | None = "smoothed") -> Network:
    """The vessel network of an image or stack (module docstring).

    Args:
        vol: A 2D image or 3D stack, a Volume (or an array with ``spacing``).
        spacing: The pixel or voxel size in um, for an array.
        segmentation: The segmenter (default: ``segment.default(ndim)``, with the axial
            sharpening from the estimated blur in 3D).
        resample: 3D: resample along Z first (default True). Must be False or None in 2D.
        skeleton: The skeletonization method.
        refinement: The refiner (default: ``refine.default(ndim)``).
        measure: "smoothed", "voxel", or None to leave the edges unmeasured.
    """
    vol = as_volume(vol, spacing)
    if segmentation is None:
        segmentation = _default_segmentation_3d(vol) if vol.ndim == 3 else seg.default(2)
    config = Config(segmentation=segmentation,
                    resample=(vol.ndim == 3) if resample is None else resample,
                    skeleton=skeleton,
                    refinement=refinement if refinement is not None else ref.default(vol.ndim),
                    measure=measure)
    config.check(vol.ndim)

    image = resample_volume(vol) if config.resample else vol
    label = config.segmentation.apply(image)
    skeleton_vol = Volume(skeletonize(label.data, method=config.skeleton), label.spacing, label.meta)
    raw_graph = build(skeleton_vol)
    result = config.refinement.run(raw_graph, label, contrast=config.segmentation.last_info.get("contrast"))
    graph = result.graph
    if config.measure is not None:
        metrics.measure_edges(graph, label, method=config.measure)
    graph.graph["params"] = config.to_dict()
    return Network(image, label, skeleton_vol, raw_graph, graph, result.decisions, config)
