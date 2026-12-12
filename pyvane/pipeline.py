"""The function ``extract``, which turns a binary label into the refined and measured vessel
graph.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from pyvane.graph.build import build
from pyvane.metrics import edges as edge_measures
from pyvane.refinement import Decision, Refiner, default
from pyvane.skeletonization import METHODS as SKELETON_METHODS
from pyvane.skeletonization import skeletonize
from pyvane.volume import Volume, as_volume

__all__ = ["Extraction", "extract"]


@dataclass
class Extraction:
    """The result of ``extract``.

    Args:
        skeleton: The skeleton of the label, a Volume with the label's spacing.
        raw_graph: The graph of the skeleton before refinement (``pyvane.graph.build``).
        graph: The refined graph, with its edges measured unless ``extract`` was called with
            ``measure_edges=False``.
        decisions: The changes the refinement made (``pyvane.refinement.Decision``).
        removed_paths: The skeleton paths the refinement removed, which
            ``pyvane.graph.map_label_to_centerline`` uses.
    """

    skeleton: Volume
    raw_graph: nx.MultiGraph
    graph: nx.MultiGraph
    decisions: list[Decision]
    removed_paths: list[np.ndarray]


def extract(label, spacing=None, *, skeleton_method: str = "lee", refiner: Refiner | None = None,
            measure_edges: bool = True, contrast: np.ndarray | None = None) -> Extraction:
    """The refined and measured vessel graph of a binary label.

    The label is thinned to its skeleton (``pyvane.skeletonize``, with Lee's method by default), the
    skeleton is turned into a graph (``pyvane.graph.build``), the graph is refined
    (``pyvane.refinement``, with the default refiner of the label's dimension unless another one is
    given), and the length, radius and tortuosity of every edge are measured
    (``pyvane.metrics.measure_edges``). Every stage uses the label's spacing; the axial correction
    of the label changes the measures only (``Volume.with_axial_correction``).

    Besides the spacing, its unit and the image shape, ``graph.graph`` records the refiner
    (``"refinement"``, which ``pyvane.refinement.from_dict`` turns back into a refiner) and the
    skeletonization method (``"skeleton_method"``).

    Args:
        label: A 2D or 3D binary label, given as a Volume or as an array with ``spacing``.
        spacing: The pixel or voxel size, for an array.
        skeleton_method: The skeletonization method, one of ``pyvane.skeletonization.METHODS``.
        refiner: The refiner; None uses ``pyvane.refinement.default`` for the label's dimension.
        measure_edges: Whether the edges are measured (``pyvane.metrics.measure_edges``).
        contrast: The local contrast of the image on the label's grid
            (``segmentation.local_contrast``, sharpened with ``segmentation.sharpen_axially`` when
            the label was), for the refinement steps that read it (``CutDippedZBridges``).
    """
    label = as_volume(label, spacing)
    label = Volume(np.asarray(label.data, bool), label.spacing, label.metadata)
    if skeleton_method not in SKELETON_METHODS:
        raise ValueError(f"unknown skeleton method {skeleton_method!r}; choose one of {sorted(SKELETON_METHODS)}")
    refiner = default(label.ndim) if refiner is None else refiner
    refiner.check(label.ndim)

    skeleton = Volume(skeletonize(label.data, method=skeleton_method), label.spacing,
                      label.metadata)
    raw_graph = build(skeleton)
    result = refiner.run(raw_graph, label, contrast=contrast)
    graph = result.graph
    if measure_edges:
        edge_measures.measure_edges(graph, label)
    graph.graph["skeleton_method"] = skeleton_method
    return Extraction(skeleton, raw_graph, graph, result.decisions, result.removed_paths)
