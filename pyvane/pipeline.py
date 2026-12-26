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
from pyvane.segmentation import regularize_label
from pyvane.skeletonization import METHODS as SKELETON_METHODS
from pyvane.skeletonization import skeletonize
from pyvane.volume import Volume, as_volume, require_cubic_voxels

__all__ = ["Extraction", "extract"]


@dataclass
class Extraction:
    """The result of ``extract``.

    Args:
        label: The label the skeleton was made from: the regularized label
            (``pyvane.segmentation.regularize_label``, whose ``metadata["regularization"]`` records
            what changed), or the label as given when it was not regularized.
        skeleton: The skeleton of the label, a Volume with the label's spacing.
        raw_graph: The graph of the skeleton before refinement (``pyvane.graph.build``).
        graph: The refined graph, with its edges measured unless ``extract`` was called with
            ``measure_edges=False``.
        decisions: The changes the refinement made (``pyvane.refinement.Decision``).
        removed_paths: The skeleton paths of the edges the refinement removed
            (``RefineResult.removed_paths``).
        removed_voxels: The mask of the label voxels the refinement found to be spurious parts of
            the label along with the edges it removed (``RefineResult.removed_voxels``). ``label``
            includes them.
        added_voxels: The mask of the background voxels the refinement added along the bridges it
            drew over gaps in the label, in 2D (``RefineResult.added_voxels``,
            ``refinement.bridge_runs``). ``label`` does not include them.
    """

    label: Volume
    skeleton: Volume
    raw_graph: nx.MultiGraph
    graph: nx.MultiGraph
    decisions: list[Decision]
    removed_paths: list[np.ndarray]
    removed_voxels: np.ndarray
    added_voxels: np.ndarray


def extract(label, spacing=None, *, regularize: bool | None = None, skeleton_method: str = "lee",
            refiner: Refiner | None = None, measure_edges: bool = True,
            contrast: np.ndarray | None = None) -> Extraction:
    """The refined and measured vessel graph of a binary label.

    A 2D label is first regularized (``pyvane.segmentation.regularize_label``): its outline is
    smoothed without changing which vessels it joins, and ladders between vessels that barely
    touch are cut, so that small changes of the label do not change the graph. The regularized
    label is returned (``Extraction.label``) and used by every later stage. 3D labels are not
    regularized yet.

    The label is then thinned to its skeleton (``pyvane.skeletonize``, with Lee's method by
    default), the skeleton is turned into a graph (``pyvane.graph.build``), the graph is refined
    (``pyvane.refinement``, with the default refiner of the label's dimension unless another one is
    given), and the length, radius and tortuosity of every edge are measured
    (``pyvane.metrics.measure_edges``). Every stage uses the label's spacing; the axial correction
    of the label changes the measures only (``Volume.with_axial_correction``).

    Besides the spacing, its unit and the image shape, ``graph.graph`` records the refiner
    (``"refinement"``, which ``pyvane.refinement.from_dict`` turns back into a refiner), whether
    the label was regularized (``"regularized"``) and the skeletonization method
    (``"skeleton_method"``).

    Args:
        label: A 2D or 3D binary label with cubic voxels (square in 2D), given as a Volume or as
            an array with ``spacing``. Other voxels raise an error before anything is computed;
            ``pyvane.resample_z`` makes the voxels of a stack cubic, before the segmentation.
        spacing: The voxel size, for an array.
        regularize: Whether the label is regularized first. None regularizes a 2D label and
            leaves a 3D label as given; True on a 3D label raises an error.
        skeleton_method: The skeletonization method, one of ``pyvane.skeletonization.METHODS``.
        refiner: The refiner; None uses ``pyvane.refinement.default`` for the label's dimension.
        measure_edges: Whether the edges are measured (``pyvane.metrics.measure_edges``).
        contrast: The local contrast of the image on the label's grid
            (``segmentation.local_contrast``, sharpened with ``segmentation.sharpen_axially`` when
            the label was), for the refinement steps that read it (``CutDippedZBridges``).
    """
    label = as_volume(label, spacing)
    require_cubic_voxels(label.spacing)
    label = Volume(np.asarray(label.data, bool), label.spacing, label.metadata)
    if skeleton_method not in SKELETON_METHODS:
        raise ValueError(f"unknown skeleton method {skeleton_method!r}; choose one of {sorted(SKELETON_METHODS)}")
    refiner = default(label.ndim) if refiner is None else refiner
    refiner.check(label.ndim)
    if regularize is None:
        regularize = label.ndim == 2
    if regularize:
        label = regularize_label(label)

    skeleton = Volume(skeletonize(label.data, method=skeleton_method), label.spacing,
                      label.metadata)
    raw_graph = build(skeleton)
    result = refiner.run(raw_graph, label, contrast=contrast)
    graph = result.graph
    if measure_edges:
        edge_measures.measure_edges(graph, label)
    graph.graph["regularized"] = bool(regularize)
    graph.graph["skeleton_method"] = skeleton_method
    return Extraction(label, skeleton, raw_graph, graph, result.decisions, result.removed_paths,
                      result.removed_voxels, result.added_voxels)
