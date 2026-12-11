"""The graph extraction in one call: ``extract`` runs, from a binary label,

1. ``skeletonize`` (Lee's method by default);
2. ``graph.build``: the raw graph of the skeleton;
3. a ``refinement.Refiner`` (default: ``refinement.default`` of the label's dimension);
4. ``metrics.measure_edges``: the smoothed geometry of every edge (optional).

The label comes from a separate segmentation (``pyvane.segmentation``), whose settings depend on
the acquisition; 3D stacks are best resampled along Z to cubic voxels before it
(``pyvane.resample``). Every stage works in the units of the label's spacing; an axial correction
(``Volume.with_axial_correction``) changes the measures only.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from pyvane.graph.build import build
from pyvane.metrics.edges import measure_edges
from pyvane.refinement import Decision, Refiner, default
from pyvane.skeletonization import METHODS as SKELETON_METHODS
from pyvane.skeletonization import skeletonize
from pyvane.volume import Volume, as_volume

__all__ = ["Extraction", "extract"]


@dataclass
class Extraction:
    """The result of ``extract``.

    Args:
        skeleton: The skeleton, a Volume with the label's spacing.
        raw_graph: The graph of the skeleton before refinement (``graph.build``).
        graph: The refined graph, with its edges measured unless ``measure=False``.
        decisions: The refinement's decisions (``refinement.Decision``).
        removed_paths: The skeleton paths the refinement removed, for
            ``graph.map_label_to_centerline``.
    """

    skeleton: Volume
    raw_graph: nx.MultiGraph
    graph: nx.MultiGraph
    decisions: list[Decision]
    removed_paths: list[np.ndarray]


def extract(label, spacing=None, *, skeleton_method: str = "lee", refiner: Refiner | None = None,
            measure: bool = True, contrast: np.ndarray | None = None) -> Extraction:
    """The vessel graph of a binary label (module docstring).

    ``graph.graph`` records the spacing, the image shape, the refinement (``"refinement"``,
    rebuilt by ``refinement.from_dict``) and the skeleton method (``"skeleton_method"``).

    Args:
        label: A 2D or 3D binary label, a Volume (or an array with ``spacing``).
        spacing: The pixel or voxel size in um, for an array.
        skeleton_method: The skeletonization method (``skeletonization.METHODS``).
        refiner: The refiner (default: ``refinement.default`` of the label's dimension).
        measure: Whether the edges are measured (``metrics.measure_edges``).
        contrast: The image contrast on the label's grid, for steps that read it
            (``CutDippedZBridges``).
    """
    label = as_volume(label, spacing)
    label = Volume(np.asarray(label.data, bool), label.spacing, label.meta)
    if skeleton_method not in SKELETON_METHODS:
        raise ValueError(f"unknown skeleton method {skeleton_method!r}; choose one of {sorted(SKELETON_METHODS)}")
    refiner = default(label.ndim) if refiner is None else refiner
    refiner.check(label.ndim)

    skeleton = Volume(skeletonize(label.data, method=skeleton_method), label.spacing, label.meta)
    raw_graph = build(skeleton)
    result = refiner.run(raw_graph, label, contrast=contrast)
    graph = result.graph
    if measure:
        measure_edges(graph, label)
    graph.graph["skeleton_method"] = skeleton_method
    return Extraction(skeleton, raw_graph, graph, result.decisions, result.removed_paths)
