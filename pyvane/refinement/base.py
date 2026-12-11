"""What every refinement step shares: the ``Context`` of a run, the ``Decision`` record, the
``Step`` protocol, the recording of a step's changes as decisions, and the removed paths."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from typing import Protocol, runtime_checkable

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt

from pyvane.graph.paths import get_euclidean_trim_indices
from pyvane.label_geometry import label_elongation, vessel_radius_map


@dataclass(frozen=True)
class Decision:
    """One change made by a step.

    Args:
        step: The step's name, e.g. "PruneSpurs".
        action: What was done, e.g. "remove_node", "remove_edge".
        nodes: The node ids involved, before the change.
        where: Coordinates, one row per point (a node center, or a removed path).
        value: What the step measured (module docstring); NaN when no measure is behind the
            decision.
        threshold: What it compared the value with, in the same units (NaN likewise).
    """

    step: str
    action: str
    nodes: tuple
    where: np.ndarray
    value: float = float("nan")
    threshold: float = float("nan")


class Context:
    """What the steps of one run share: the label, its spacing and dimension, the optional
    image contrast, how a step along z counts in lengths (``z_lengths``, see ``Refiner``), and
    maps computed on first use (the distance transform of the label and the in-plane vessel
    radius map). Steps keep their own extras in ``extras``."""

    def __init__(self, label: np.ndarray, spacing: tuple, contrast: np.ndarray | None = None,
                 keep_rings: bool = True, z_lengths: str = "elongation"):
        self.label = np.asarray(label, bool)
        self.spacing = tuple(spacing)
        self.ndim = self.label.ndim
        self.contrast = contrast
        self.keep_rings = keep_rings
        self.z_lengths = z_lengths
        self.extras: dict = {}
        self.elongation = 1.0
        self.removed_paths: list[np.ndarray] = []
        self._edt_bg = None
        self._radius_map = None

    @property
    def edt_bg(self) -> np.ndarray:
        """``distance_transform_edt`` of the label (the distance of each label voxel to the
        background), in voxels."""
        if self._edt_bg is None:
            self._edt_bg = distance_transform_edt(self.label)
        return self._edt_bg

    def measure_elongation(self, graph: nx.MultiGraph) -> None:
        """Sets ``elongation``: in 3D, how many times taller than wide the label is at the
        graph's skeleton points, in voxels (``label_geometry.label_elongation``); 1 in 2D."""
        if self.ndim != 3:
            self.elongation = 1.0
            return
        paths = [np.asarray(d["path"], int).reshape(-1, 3) for *_, d in graph.edges(data=True)]
        skeleton_voxels = np.vstack(paths) if paths else np.zeros((0, 3), int)
        self.elongation = label_elongation(self.label, self.radius_map, skeleton_voxels)

    @property
    def z_scale(self) -> float:
        """How many pixels a step along z counts in the lengths that decide whether a piece of
        the skeleton stays inside a vessel's body (``RemoveContacts``, ``CollapseJunctions``).
        With ``z_lengths`` "elongation", a length along z is measured relative to the label's
        height as a length in the plane is relative to its width: the z step in pixels divided
        by the label's height over width in the same units (an axially blurred vessel is taller
        than wide), at least 1 (a label no taller than wide keeps the z step). With "pixels",
        the z step in pixels. 1 in 2D."""
        if self.z_lengths == "pixels":
            return self.z_step_pixels
        height_over_width = max(1.0, self.elongation * self.z_step_pixels)
        return self.z_step_pixels / height_over_width

    @property
    def z_step_pixels(self) -> float:
        """The slice spacing over the pixel size (1 in 2D): how many pixels a step along z
        counts in positions, such as the distance of a point to a vessel's axis."""
        return float(self.spacing[0] / self.spacing[-1]) if self.ndim == 3 else 1.0

    @property
    def radius_map(self) -> np.ndarray:
        """``label_geometry.vessel_radius_map`` of the label."""
        if self._radius_map is None:
            self._radius_map = vessel_radius_map(self.label)
        return self._radius_map


@runtime_checkable
class Step(Protocol):
    """A refinement step. ``prepare`` runs once on the graph before the first pass and builds
    what the step alone needs; ``__call__`` changes the graph in place and returns the
    decisions ([] when nothing changed)."""

    name: str
    ndims: tuple[int, ...]

    def prepare(self, graph: nx.MultiGraph, ctx: Context) -> None: ...

    def __call__(self, graph: nx.MultiGraph, ctx: Context) -> list[Decision]: ...


def _edge_key(u, v, k):
    return (min(u, v), max(u, v), k)


def _snapshot(graph: nx.MultiGraph) -> tuple[set, set]:
    return set(graph.nodes), {_edge_key(u, v, k) for u, v, k in graph.edges(keys=True)}


def _changes(step: str, graph: nx.MultiGraph, before: tuple[set, set], centers: dict, paths: dict,
             changed: bool, node_action: str, edge_action: str) -> list[Decision]:
    """The decisions of one call: one per node and per edge that disappeared. A change that
    removed nothing (e.g. a path moved) is one "modify" decision."""
    nodes_before, edges_before = before
    nodes_after, edges_after = _snapshot(graph)
    decisions = [Decision(step, node_action, (n,), np.atleast_2d(centers[n]))
                 for n in sorted(nodes_before - nodes_after, key=str)]
    decisions += [Decision(step, edge_action, e[:2], np.asarray(paths[e]).reshape(-1, len(next(iter(centers.values())))))
                  for e in sorted(edges_before - edges_after, key=str) if e[0] in nodes_after or e[1] in nodes_after]
    if changed and not decisions:
        decisions.append(Decision(step, "modify", (), np.zeros((0, 0))))
    return decisions


def _recorded(step: str, graph: nx.MultiGraph, run: Callable[[], bool], node_action: str,
              edge_action: str, measured: dict | None = None,
              unmeasured: tuple[str, str] | None = None) -> list[Decision]:
    """Runs ``run`` (which changes the graph and returns whether it did) and returns the
    decisions from the graph's change. ``measured`` maps the nodes of a decision (one node,
    or a sorted pair for an edge) to its (value, threshold); ``run`` may fill it. The node and
    edge decisions it has no entry for get the actions ``unmeasured`` if given: changes the
    step makes as a consequence of its decisions (e.g. merging the degree-2 node a removed
    leaf leaves behind)."""
    before = _snapshot(graph)
    centers = {n: np.asarray(d["center"]) for n, d in graph.nodes(data=True)}
    paths = {_edge_key(u, v, k): d.get("path", ()) for u, v, k, d in graph.edges(keys=True, data=True)}
    changed = bool(run())
    decisions = _changes(step, graph, before, centers, paths, changed, node_action, edge_action)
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
        edt_bg: np.ndarray
        ) -> np.ndarray:
    """The part of an edge's path outside the junctions at its two ends (spheres of the
    junction's distance to the background; a leaf tip is not trimmed): what a step records in
    ``Context.removed_paths`` when it removes the edge. When the label is mapped to the graph
    (``pyvane.graph.map_label_to_centerline``), the voxels around a removed path go to no edge
    and the junctions keep their whole volume. Empty if the junctions cover the whole path.
    """
    path = graph[u][v][key]["path"]
    path_len = len(path)
    
    if path_len == 0:
        return np.array([])
    
    node_s, node_e = (u, v) if u < v else (v, u)
        
    # Treat endpoints (degree 1) as having radius 0 so we don't trim the tips
    r_s = edt_bg[tuple(graph.nodes[node_s]["center"])] if graph.degree(node_s) > 1 else 0.0
    r_e = edt_bg[tuple(graph.nodes[node_e]["center"])] if graph.degree(node_e) > 1 else 0.0
    
    center_s = np.array(graph.nodes[node_s]["center"], dtype=np.int32)
    center_e = np.array(graph.nodes[node_e]["center"], dtype=np.int32)

    trim_s, trim_e = get_euclidean_trim_indices(path, center_s, center_e, r_s, r_e)
    
    if trim_s + trim_e >= path_len:
        return np.array([]) 
        
    return path[trim_s : path_len - trim_e].copy()
