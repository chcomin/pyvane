"""The parts every refinement step uses: the ``Context`` of a run, the ``Decision`` record, the
``Step`` protocol, and the recording of a step's changes as decisions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from typing import Protocol, runtime_checkable

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt

from pyvane.label_geometry import junction_trims, skeleton_elongation, vessel_radius_map


@dataclass(frozen=True)
class Decision:
    """A change made to the graph by a refinement step.

    When a step decides by comparing a measurement with its setting, the decision records the
    measured value and the threshold it was compared with, in the same units: a leaf's reach out
    of its parent vessel in parent radii for ``PruneSpurs``; a bridge's length over the sum of the
    two junction radii for ``CollapseJunctions``; the length in voxels of the longest link of the
    cluster, or of the link itself, for ``MergeJunctionClusters``; a gap in typical radii of the
    label in 2D, and in radii of the larger tip in 3D, for ``BridgeGaps``; the bend of
    two lines in degrees for ``SplitCrossings``; and the relative dip of the image contrast for
    ``CutDippedZBridges``. Changes that follow from another decision rather than from a
    measurement, such as merging the node that a removed branch leaves with two edges, have
    their own action and NaN as value and threshold. So do the changes of ``MergeDegreeTwo``,
    ``PlaceLeafTips`` and ``MarkBorder``, which measure nothing, and the removal of the nodes with
    no edge that ``Refiner.run`` makes before the steps (step "Refiner").

    Args:
        step: The name of the step, for example "PruneSpurs", or "Refiner".
        action: What was done, for example "remove_leaf" or "merge_junctions".
        nodes: The ids of the nodes involved, as they were before the change.
        location: Coordinates of the change, one row per point: a node center, or a removed path.
        value: The measured value, or NaN.
        threshold: The threshold the value was compared with, or NaN.
        removed_voxels: The coordinates of the label voxels the decision found to be a spurious
            part of the label, one row per voxel: those of a leaf removed by ``PruneBulges``
            (``Context.removed_voxels``), and none for the other decisions.
        added_voxels: The coordinates of the background voxels the decision adds to the label, one
            row per voxel: those of a 2D bridge of ``BridgeGaps`` (``Context.added_voxels``), and
            none for the other decisions.
    """

    step: str
    action: str
    nodes: tuple
    location: np.ndarray
    value: float = float("nan")
    threshold: float = float("nan")
    removed_voxels: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), int))
    added_voxels: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), int))


class Context:
    """What the steps of one refinement run share.

    It holds the binary label, its spacing and number of dimensions, the image contrast when one is
    given, whether isolated loops are kept (``keep_rings``) and how lengths along z are counted
    (``z_length_scaling``, see ``Refiner``). Two maps of the label that several steps need are
    computed the first time they are used and then kept: the distance of each label voxel to the
    background (``distance_to_background``) and the vessel radius map (``radius_map``). A step keeps
    what it alone needs, such as the projection guide of ``PruneSpurs``, in the dictionary
    ``extras``, and adds the paths of the edges it removes to ``removed_paths``. A step that finds a
    spurious part of the label along with an edge it removes, as ``PruneBulges`` does, marks those
    voxels in ``removed_voxels`` and records them in the decision that removed the edge
    (``Decision.removed_voxels``). A step that adds a path through the background, as
    ``BridgeGaps`` does in 2D, marks the background voxels the vessel would fill in ``added_voxels``
    and records them in its decision (``Decision.added_voxels``). The label itself is never changed,
    so that no step judges the graph on a label shaped by the earlier steps' decisions.
    """

    def __init__(self, label: np.ndarray, spacing: tuple, contrast: np.ndarray | None = None,
                 keep_rings: bool = True, z_length_scaling: str = "elongation"):
        self.label = np.asarray(label, bool)
        self.spacing = tuple(spacing)
        self.ndim = self.label.ndim
        self.contrast = contrast
        self.keep_rings = keep_rings
        self.z_length_scaling = z_length_scaling
        self.extras: dict = {}
        self.elongation = 1.0
        self.removed_paths: list[np.ndarray] = []
        self.removed_voxels = np.zeros(self.label.shape, bool)
        self.added_voxels = np.zeros(self.label.shape, bool)
        self._distance_to_background = None
        self._radius_map = None

    @property
    def distance_to_background(self) -> np.ndarray:
        """The distance of each voxel of the label to the nearest background voxel, in voxels."""
        if self._distance_to_background is None:
            self._distance_to_background = distance_transform_edt(self.label)
        return self._distance_to_background

    def measure_elongation(self, graph: nx.MultiGraph) -> None:
        """Sets ``elongation``, the number of times the label is taller than wide at the voxels of
        the graph's skeleton, in voxels (``label_geometry.label_elongation``). In 2D it is 1.
        """
        self.elongation = skeleton_elongation(self.label, self.radius_map, graph)

    @property
    def z_scale(self) -> float:
        """How many voxels a step along z counts in the lengths with which ``CollapseJunctions``
        decides whether a piece of the skeleton lies inside a vessel's body.

        The microscope's blur makes the label of a vessel taller than wide. With
        ``z_length_scaling`` set to "elongation", a length along z is therefore measured relative to
        the label's height, as a length within the plane is measured relative to its width: a step
        along z counts one over the label's elongation, but never more than one voxel. With "none",
        it counts one voxel. In 2D the value is 1.
        """
        if self.z_length_scaling == "none" or self.ndim != 3:
            return 1.0
        return 1.0 / max(1.0, self.elongation)

    @property
    def radius_map(self) -> np.ndarray:
        """The vessel radius map of the label (``label_geometry.vessel_radius_map``)."""
        if self._radius_map is None:
            self._radius_map = vessel_radius_map(self.label)
        return self._radius_map


@runtime_checkable
class Step(Protocol):
    """The interface of a refinement step.

    A step is an object with a ``name``, the dimensions it works in (``supported_ndims``), a method
    ``prepare``, which ``Refiner.run`` calls once before the first pass so that the step can build
    what it needs from the graph and the context, and a call, which changes the graph in place and
    returns the list of decisions made (empty when nothing changed).
    """

    name: str
    supported_ndims: tuple[int, ...]

    def prepare(self, graph: nx.MultiGraph, context: Context) -> None: ...

    def __call__(self, graph: nx.MultiGraph, context: Context) -> list[Decision]: ...


def _edge_key(u, v, k):
    return (min(u, v), max(u, v), k)


def _snapshot(graph: nx.MultiGraph) -> tuple[set, set]:
    return set(graph.nodes), {_edge_key(u, v, k) for u, v, k in graph.edges(keys=True)}


def _changes(step: str, graph: nx.MultiGraph, before: tuple[set, set], centers: dict, paths: dict,
             changed: bool, node_action: str, edge_action: str,
             change_action: str) -> list[Decision]:
    """The decisions of one call of a step, found by comparing the graph before and after it: one
    decision per node and per edge that disappeared. A call that changed the graph without
    removing anything, for example by moving a path, gives a single decision with
    ``change_action``.
    """
    nodes_before, edges_before = before
    nodes_after, edges_after = _snapshot(graph)
    decisions = [Decision(step, node_action, (n,), np.atleast_2d(centers[n]))
                 for n in sorted(nodes_before - nodes_after, key=str)]
    decisions += [Decision(step, edge_action, e[:2], np.asarray(paths[e]).reshape(-1, len(next(iter(centers.values())))))
                  for e in sorted(edges_before - edges_after, key=str) if e[0] in nodes_after or e[1] in nodes_after]
    if changed and not decisions:
        decisions.append(Decision(step, change_action, (), np.zeros((0, 0))))
    return decisions


def _run_and_record(step: str, graph: nx.MultiGraph, run: Callable[[], bool], node_action: str,
                    edge_action: str, change_action: str, measured: dict | None = None,
                    unmeasured: tuple[str, str] | None = None) -> list[Decision]:
    """Runs ``run``, a function that changes the graph and returns whether it did, and returns the
    decisions found from the change (``_changes``): ``node_action`` for each removed node,
    ``edge_action`` for each removed edge, and ``change_action`` for a change that removed
    nothing.

    ``run`` may fill ``measured``, which maps the nodes of a decision (one node, or the sorted pair
    of an edge's nodes) to the value the step measured and the threshold it used, and optionally
    the decision's removed voxels. Removed nodes and
    edges with no measurement are changes the step made as a consequence of its decisions, such as
    merging the node that a removed branch leaves with two edges; they get the actions given in
    ``unmeasured``, when given.
    """
    before = _snapshot(graph)
    centers = {n: np.asarray(d["center"]) for n, d in graph.nodes(data=True)}
    paths = {_edge_key(u, v, k): d.get("skeleton_path", ())
             for u, v, k, d in graph.edges(keys=True, data=True)}
    changed = bool(run())
    decisions = _changes(step, graph, before, centers, paths, changed, node_action, edge_action,
                         change_action)
    measured = measured or {}
    out = []
    for d in decisions:
        if d.nodes in measured:
            value, threshold, *removed_voxels = measured[d.nodes]
            d = dc_replace(d, value=value, threshold=threshold)
            if removed_voxels:
                d = dc_replace(d, removed_voxels=removed_voxels[0])
        elif unmeasured is not None and d.action in (node_action, edge_action):
            d = dc_replace(d, action=unmeasured[0] if d.action == node_action else unmeasured[1])
        out.append(d)
    return out


def _pair(u, v) -> tuple:
    return (min(u, v), max(u, v))


def removed_path(graph: nx.MultiGraph, u, v, key, radius_map: np.ndarray,
                 elongation: float = 1.0) -> np.ndarray:
    """The part of an edge's skeleton path that lies outside the junction regions at its two ends
    (``label_geometry.junction_trims``), recorded in ``Context.removed_paths`` when a step removes
    the edge. The parts inside the junction regions are left out because the junctions remain in
    the graph. The result is empty when the junction regions cover the whole path.

    Args:
        graph: The graph, before the edge is removed.
        u: One node of the edge.
        v: The other node.
        key: The edge's key.
        radius_map: The vessel radius map of the label (``Context.radius_map``).
        elongation: The label's elongation (``Context.elongation``).
    """
    path = np.asarray(graph[u][v][key]["skeleton_path"])
    trim_start, trim_end = junction_trims(graph, u, v, key, radius_map, elongation)
    if trim_start + trim_end >= len(path):
        return np.array([])
    return path[trim_start:len(path) - trim_end].copy()
