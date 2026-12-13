"""The refinement step ``PruneBulges``, which removes leaf branches by the bulge size of Drees et
al. (2021), as implemented in Voreen (``VesselGraphEdge::getRelativeBulgeSize``)."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.metrics.surface import measure_surface
from pyvane.refinement.base import _pair, _run_and_record, removed_path
from pyvane.refinement.border import is_border_leaf

# The smallest bulge size of a kept leaf. Drees et al. suggest 1.5 for irregular lymphatic vessels
# and 3 or more for blood vessels; Voreen's default is 1.0.
MIN_BULGE_SIZE = 3.0


def bulge_size(graph: nx.MultiGraph, tip, parent, data: dict, edge_measures: dict) -> float:
    """The bulge size of the leaf branch from ``parent`` to ``tip``: how far it reaches beyond the
    region where it meets the other branches, in units of its own radius.

    It is (length - inner_length + tip_radius) / radius, where
    - length is the arc length from the tip's center along the skeleton path to the parent's
      center;
    - inner_length is the arc length from the first inner point met when walking from the tip
      (``pyvane.metrics.surface``: its surface voxels touch another edge's voxels) to the parent's
      center, including the step from the tip's center when that first point is inner; it is 0
      when no point is inner;
    - tip_radius is the minimum radius of the path point next to the tip (0 if that point has no
      surface voxels);
    - radius is the mean, over the path points with surface voxels, of their mean radius.
    A leaf none of whose points has surface voxels gets -1, as in Voreen, and is always removable.

    Args:
        graph: The graph.
        tip, parent: The leaf's free end and its junction.
        data: The edge's data, with ``skeleton_path`` stored from the node of smaller index.
        edge_measures: The edge's entry of ``measure_surface``, in the same order as its path.
    """
    ndim = len(graph.nodes[tip]["center"])
    path = np.asarray(data["skeleton_path"], float).reshape(-1, ndim)
    measures = {name: np.asarray(values) for name, values in edge_measures.items()}
    if parent < tip:            # the path is stored from the parent: turn it to start at the tip
        path = path[::-1]
        measures = {name: values[::-1] for name, values in measures.items()}
    valid = measures["surface_count"] > 0
    if not len(path) or not valid.any():
        return -1.0
    tip_center = np.asarray(graph.nodes[tip]["center"], float)
    parent_center = np.asarray(graph.nodes[parent]["center"], float)
    begin = np.linalg.norm(path[0] - tip_center)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    end = np.linalg.norm(parent_center - path[-1])
    length = begin + steps.sum() + end
    inner = measures["inner"]
    if inner.any():
        first_inner = int(np.argmax(inner))
        inner_length = steps[first_inner:].sum() + end + (begin if first_inner == 0 else 0.0)
    else:
        inner_length = 0.0
    tip_radius = measures["min_radius_vox"][0] if valid[0] else 0.0
    radius = float(np.mean(measures["mean_radius_vox"][valid]))
    return float((length - inner_length + tip_radius) / radius)


@dataclass(frozen=True)
class PruneBulges:
    """Removes the leaf branches whose bulge size (``bulge_size``) is below ``min_bulge_size``.

    The bulge size of Drees et al. (2021) measures how far a leaf reaches beyond the region where
    it meets the other branches, relative to its own radius: a short and wide bump is removed, a
    long or thin one is kept. The region where branches meet comes from the assignment of the
    label's voxels to the edges (``pyvane.metrics.surface``), so nothing is assumed about the
    position of the junction node or the vessels' axes there. The measures are taken again on
    every call, from the current graph.

    In each call, at every node of degree three or more, the leaves with a bulge below the
    threshold are removed, except those that reach a side of the image and point to it
    (``border.is_border_leaf``, as in ``PruneSpurs``). A node keeps at least two edges: the leaves
    with the largest bulge are spared for that, as in Voreen. Nodes left with two edges are then
    merged.
    """

    min_bulge_size: float = MIN_BULGE_SIZE
    name: str = field(default="PruneBulges", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        measured = {}

        def run():
            report = []
            changed, removed = _prune_bulges(graph, context.label, context.radius_map,
                                             self.min_bulge_size, context.keep_rings, report,
                                             context.elongation)
            context.removed_paths.extend(removed)
            for parent, tip, value in report:
                measured[(tip,)] = measured[_pair(parent, tip)] = (value, self.min_bulge_size)
            return changed
        return _run_and_record(self.name, graph, run, "remove_leaf", "remove_edge", "remove_leaf",
                               measured, unmeasured=("merge_degree_two", "merge_edge"))


def _prune_bulges(graph: nx.MultiGraph, label: np.ndarray, radius_map: np.ndarray,
                  min_bulge_size: float, keep_rings: bool = True, report: list | None = None,
                  elongation: float = 1.0) -> tuple[bool, list[np.ndarray]]:
    """One round of ``PruneBulges`` on the graph, in place: whether anything was removed, and the
    paths of the removed leaves outside the junctions. ``report`` receives (parent, tip, bulge
    size) for every removed leaf."""
    measures = measure_surface(graph, label)
    to_delete = []
    for node in list(graph.nodes):
        # the degree counts a loop at the node twice, as it holds two of the node's edge ends
        degree = graph.degree(node)
        if degree <= 2:
            continue
        incident = list(graph.edges(node, keys=True, data=True))
        candidates = []          # (bulge size, tip, u, v, key)
        for u, v, key, data in incident:
            tip = v if u == node else u
            if tip == node or graph.degree(tip) != 1:
                continue
            if is_border_leaf(graph, tip, node, data, radius_map):
                continue
            size = bulge_size(graph, tip, node, data, measures[(min(u, v), max(u, v), key)])
            if size < min_bulge_size:
                candidates.append((size, tip, u, v, key))
        n_kept = degree - len(candidates)
        candidates.sort(key=lambda candidate: -candidate[0])
        to_delete += candidates[max(0, 2 - n_kept):]
    removed_paths = []
    for size, tip, u, v, key in to_delete:
        if not graph.has_edge(u, v, key):
            continue
        parent = u if tip == v else v
        if report is not None:
            report.append((parent, tip, size))
        removed = removed_path(graph, u, v, key, radius_map, elongation)
        if len(removed):
            removed_paths.append(removed)
        graph.remove_edge(u, v, key)
        if graph.degree(tip) == 0:
            graph.remove_node(tip)
    if to_delete:
        merge_degree_two_nodes(graph, keep_rings=keep_rings)
    return bool(to_delete), removed_paths
