"""The parts every refinement step uses: the ``Context`` of a run, the ``Decision`` record, the
``Step`` protocol, and the recording of a step's changes as decisions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from typing import Protocol, runtime_checkable

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt

from pyvane.graph.paths import euclidean_trim_indices
from pyvane.label_geometry import label_elongation, vessel_radius_map


@dataclass(frozen=True)
class Decision:
    """A change made to the graph by a refinement step.

    When a step decides by comparing a measurement with its setting, the decision records the
    measured value and the threshold it was compared with, in the same units: a leaf's reach out
    of its parent vessel in parent radii for ``PruneSpurs``; a bridge's smallest radius over the
    smaller junction radius for ``RemoveContacts``; a bridge's length over the sum of the two
    junction radii for ``CollapseJunctions``; the largest distance between two paths in label
    widths for ``MergeHoleLoops``; a gap in radii of the larger tip for ``BridgeGaps``; the bend of
    two lines in degrees for ``SplitCrossings``; and the relative dip of the image contrast for
    ``CutDippedZBridges``. Changes that follow from another decision rather than from a
    measurement, such as merging the node that a removed branch leaves with two edges, have
    their own action and NaN as value and threshold. So do the changes of ``MergeDegreeTwo``,
    ``PlaceLeafTips`` and ``MarkBorder``, which measure nothing.

    Args:
        step: The name of the step, for example "PruneSpurs".
        action: What was done, for example "remove_leaf" or "merge_junctions".
        nodes: The ids of the nodes involved, as they were before the change.
        location: Coordinates of the change, one row per point: a node center, or a removed path.
        value: The measured value, or NaN.
        threshold: The threshold the value was compared with, or NaN.
    """

    step: str
    action: str
    nodes: tuple
    location: np.ndarray
    value: float = float("nan")
    threshold: float = float("nan")


class Context:
    """What the steps of one refinement run share.

    It holds the binary label, its spacing and number of dimensions, the image contrast when one is
    given, whether isolated loops are kept (``keep_rings``) and how lengths along z are counted
    (``z_length_scaling``, see ``Refiner``). Two maps of the label that several steps need are
    computed the first time they are used and then kept: the distance of each label voxel to the
    background (``distance_to_background``) and the vessel radius map (``radius_map``). A step keeps
    what it alone needs, such as the projection guide of ``PruneSpurs``, in the dictionary
    ``extras``, and adds the paths of the edges it removes to ``removed_paths``.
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
        self._edt_bg = None
        self._radius_map = None

    @property
    def distance_to_background(self) -> np.ndarray:
        """The distance of each voxel of the label to the nearest background voxel, in voxels."""
        if self._edt_bg is None:
            self._edt_bg = distance_transform_edt(self.label)
        return self._edt_bg

    def measure_elongation(self, graph: nx.MultiGraph) -> None:
        """Sets ``elongation``, the number of times the label is taller than wide at the voxels of
        the graph's skeleton, in voxels (``label_geometry.label_elongation``). In 2D it is 1.
        """
        if self.ndim != 3:
            self.elongation = 1.0
            return
        paths = [np.asarray(d["skeleton_path"], int).reshape(-1, 3)
                 for *_, d in graph.edges(data=True)]
        skeleton_voxels = np.vstack(paths) if paths else np.zeros((0, 3), int)
        self.elongation = label_elongation(self.label, self.radius_map, skeleton_voxels)

    @property
    def z_scale(self) -> float:
        """How many pixels a step along z counts in the lengths with which ``RemoveContacts`` and
        ``CollapseJunctions`` decide whether a piece of the skeleton lies inside a vessel's body.

        The microscope's blur makes the label of a vessel taller than wide. With
        ``z_length_scaling`` set to "elongation", a length along z is therefore measured relative to
        the label's height, as a length within the plane is measured relative to its width: the z
        step in pixels is divided by the label's height over width, in the same units, but never
        made larger than it is. With "none", a step along z counts its size in pixels. In 2D the
        value is 1.
        """
        if self.z_length_scaling == "none":
            return self.z_step_pixels
        height_over_width = max(1.0, self.elongation * self.z_step_pixels)
        return self.z_step_pixels / height_over_width

    @property
    def z_step_pixels(self) -> float:
        """The slice spacing divided by the pixel size, that is, how many pixels a step along z
        covers (1 in 2D). Steps use it for positions, such as the distance of a point to a vessel's
        axis.
        """
        return float(self.spacing[0] / self.spacing[-1]) if self.ndim == 3 else 1.0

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
    of an edge's nodes) to the value the step measured and the threshold it used. Removed nodes and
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
            d = dc_replace(d, value=measured[d.nodes][0], threshold=measured[d.nodes][1])
        elif unmeasured is not None and d.action in (node_action, edge_action):
            d = dc_replace(d, action=unmeasured[0] if d.action == node_action else unmeasured[1])
        out.append(d)
    return out


def _pair(u, v) -> tuple:
    return (min(u, v), max(u, v))


def removed_path(
        graph: nx.MultiGraph, 
        u: int, 
        v: int, 
        key: int, 
        distance_to_background: np.ndarray
        ) -> np.ndarray:
    """The part of an edge's path that lies outside the junctions at its two ends, recorded in
    ``Context.removed_paths`` when a step removes the edge.

    A junction is taken as the sphere around its center whose radius is the distance of the center
    to the background; the end of a branch that is a leaf tip is not trimmed. When the label is
    later mapped onto the graph (``pyvane.graph.map_label_to_centerline``), the voxels around a
    removed path are left unassigned while the junctions keep their whole volume. The result is
    empty when the junctions cover the whole path.
    """
    path = graph[u][v][key]["skeleton_path"]
    path_len = len(path)
    
    if path_len == 0:
        return np.array([])
    
    node_s, node_e = (u, v) if u < v else (v, u)
        
    # Treat endpoints (degree 1) as having radius 0 so we don't trim the tips
    def junction_radius(node):
        center = tuple(graph.nodes[node]["center"])
        return distance_to_background[center] if graph.degree(node) > 1 else 0.0

    r_s, r_e = junction_radius(node_s), junction_radius(node_e)
    
    center_s = np.array(graph.nodes[node_s]["center"], dtype=np.int32)
    center_e = np.array(graph.nodes[node_e]["center"], dtype=np.int32)

    trim_s, trim_e = euclidean_trim_indices(path, center_s, center_e, r_s, r_e)
    
    if trim_s + trim_e >= path_len:
        return np.array([]) 
        
    return path[trim_s : path_len - trim_e].copy()
