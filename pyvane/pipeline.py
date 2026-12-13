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
from pyvane.skeletonization.lee import skeletonize as skeletonize_lee
from pyvane.volume import Volume, as_volume

__all__ = ["Extraction", "extract", "extract_rethinned"]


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
    """

    label: Volume
    skeleton: Volume
    raw_graph: nx.MultiGraph
    graph: nx.MultiGraph
    decisions: list[Decision]
    removed_paths: list[np.ndarray]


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
        label: A 2D or 3D binary label, given as a Volume or as an array with ``spacing``.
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
    return Extraction(label, skeleton, raw_graph, graph, result.decisions, result.removed_paths)


# The largest number of times ``extract_rethinned`` thins the label again
MAX_RETHINNING_ROUNDS = 20


def _tip_voxels(graph: nx.MultiGraph, label: np.ndarray) -> np.ndarray:
    """A boolean image of the free ends of the graph: for each node of degree one, its center, or,
    when a refinement step moved it off the label, the label voxel of its edge's path nearest to
    it."""
    tips = np.zeros(label.shape, bool)
    for node in graph.nodes:
        if graph.degree(node) != 1:
            continue
        center = tuple(np.asarray(graph.nodes[node]["center"], int))
        if label[center]:
            tips[center] = True
            continue
        ((u, v, data),) = graph.edges(node, data=True)
        path = np.asarray(data["skeleton_path"], int).reshape(-1, label.ndim)
        if node > (v if u == node else u):          # stored from the node of smaller index
            path = path[::-1]
        inside = [p for p in path[::-1] if label[tuple(p)]]
        if inside:
            tips[tuple(inside[0])] = True
    return tips


def extract_rethinned(label, spacing=None, *, refiner: Refiner | None = None,
                      max_rounds: int = MAX_RETHINNING_ROUNDS, measure_edges: bool = True,
                      contrast: np.ndarray | None = None) -> Extraction:
    """The vessel graph of a binary label, with the skeleton made again from the label after each
    refinement, as in the iterative scheme of Drees et al. (2021).

    The label is thinned with Lee's method (``pyvane.skeletonization.lee``), the skeleton turned
    into a graph and the graph refined, as in ``extract``. Then the label is thinned again from
    scratch, with the free ends of the refined graph held fixed and without keeping the other end
    points, so that the new skeleton holds only the branches the refinement kept, each centered
    again in the label; the new skeleton is turned into a graph and refined. This is repeated until
    the numbers of nodes and edges stop changing, or ``max_rounds`` times. The centerlines, the
    junctions and the edge measures then come from a skeleton without the branches that were
    removed, instead of from paths edited by the refinement.

    ``graph.graph["rethinning_sizes"]`` records the (nodes, edges) of the refined graph after the
    first thinning and after each round.

    Args:
        label: A 2D or 3D binary label, given as a Volume or as an array with ``spacing``.
        spacing: The voxel size, for an array.
        refiner: The refiner applied after every thinning; None uses
            ``pyvane.refinement.default`` for the label's dimension.
        max_rounds: The largest number of times the label is thinned again.
        measure_edges: Whether the edges of the final graph are measured
            (``pyvane.metrics.measure_edges``).
        contrast: The local contrast of the image, as for ``extract``.

    Returns:
        The ``Extraction`` of the last round: its skeleton, its graph before and after refinement,
        and the decisions and removed paths of its refinement.
    """
    label = as_volume(label, spacing)
    label = Volume(np.asarray(label.data, bool), label.spacing, label.metadata)
    refiner = default(label.ndim) if refiner is None else refiner
    refiner.check(label.ndim)

    skeleton = Volume(skeletonize_lee(label.data), label.spacing, label.metadata)
    raw_graph = build(skeleton)
    result = refiner.run(raw_graph, label, contrast=contrast)
    sizes = [(result.graph.number_of_nodes(), result.graph.number_of_edges())]
    for _ in range(max_rounds):
        fixed = _tip_voxels(result.graph, label.data)
        skeleton = Volume(skeletonize_lee(label.data, fixed=fixed, preserve_ends=False),
                          label.spacing, label.metadata)
        raw_graph = build(skeleton)
        result = refiner.run(raw_graph, label, contrast=contrast)
        sizes.append((result.graph.number_of_nodes(), result.graph.number_of_edges()))
        if sizes[-1] == sizes[-2]:
            break
    graph = result.graph
    if measure_edges:
        edge_measures.measure_edges(graph, label)
    graph.graph["skeleton_method"] = "lee"
    graph.graph["rethinning_sizes"] = sizes
    return Extraction(label, skeleton, raw_graph, graph, result.decisions, result.removed_paths)
