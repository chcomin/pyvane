"""The refinement step ``BridgeGaps``."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from pyvane.graph.edit import add_path_edge, merge_degree_two_nodes, set_edge_lengths
from pyvane.graph.paths import oriented_points
from pyvane.refinement.base import Decision

MAX_TIP_ANGLE = 45.0        # degrees
DIRECTION_SPAN = 2.0          # tip radii


def straight_voxels(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The voxels on the segment from ``a`` to ``b``, evenly spaced and rounded, without ``a`` and
    ``b``.
    """
    n = int(np.ceil(np.abs(b - a).max()))
    t = np.linspace(0, 1, n + 1)[1:-1, None]
    return np.round(a + t * (b - a)).astype(int)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def leaf_tips(graph: nx.MultiGraph, edt_um: np.ndarray, spacing: np.ndarray) -> list[tuple]:
    """The leaf tips of the graph, each as (node, position in voxels, position in micrometres, unit
    direction in micrometres pointing out of the tip, radius in micrometres).
    """
    shape = np.array(edt_um.shape) - 1
    tips = []
    for n in graph.nodes:
        if graph.degree(n) != 1 or graph.nodes[n].get("border"):
            continue
        u, v, k = next(iter(graph.edges(n, keys=True)))
        if u == v:
            continue
        points = oriented_points(graph, u, v, k, n)
        index = tuple(np.clip(np.round(points).astype(int), 0, shape).T)
        radius = max(float(np.median(edt_um[index])), float(spacing.min()))
        um = points * spacing
        d = np.linalg.norm(um - um[0], axis=1)
        far = np.flatnonzero(d >= DIRECTION_SPAN * radius)
        vec = um[0] - (um[far[0]] if len(far) else um[-1])
        if np.linalg.norm(vec) < 1e-9:
            continue
        tips.append((n, points[0], um[0], vec / np.linalg.norm(vec), radius))
    return tips


def _bridge_gaps(graph: nx.MultiGraph, edt_um: np.ndarray, spacing, max_gap: float) -> list[dict]:
    """Adds the bridges to the graph, in place (the method of ``BridgeGaps``).

    Args:
        graph: The refined graph.
        edt_um: The distance of each label voxel to the background, in micrometres
            (``distance_transform_edt(label, sampling=spacing)``).
        spacing: The voxel size in micrometres.
        max_gap: The largest gap bridged, in tip radii.

    Returns:
        The bridges, each as a dictionary with the two tip nodes (``"nodes"``), the bridge's voxels
        with the tips (``"voxels"``), the gap in tip radii (``"gap"``) and whether the bridge
        crosses another edge (``"crossing"``).
    """
    spacing = np.asarray(spacing, float)
    tips = leaf_tips(graph, edt_um, spacing)
    if len(tips) < 2:
        return []
    position = np.array([t[2] for t in tips])
    largest = max(t[4] for t in tips)
    candidates = []
    for i, j in cKDTree(position).query_pairs(max_gap * largest):
        (_, _, pa, da, ra), (_, _, pb, db, rb) = tips[i], tips[j]
        gap = float(np.linalg.norm(pb - pa))
        if gap > max_gap * max(ra, rb) or gap < 1e-9:
            continue
        g = (pb - pa) / gap
        worst = max(_angle(da, g), _angle(db, -g))
        if worst <= MAX_TIP_ANGLE:
            candidates.append((gap * (1.0 + np.radians(worst)), i, j, gap / max(ra, rb)))
    shape = np.array(edt_um.shape) - 1
    drawn = np.zeros(edt_um.shape, bool)
    for u, v, k in graph.edges(keys=True):
        drawn[tuple(np.clip(np.round(oriented_points(graph, u, v, k, u)).astype(int), 0, shape).T)] = True
    used, bridges = set(), []
    for _, i, j, gap in sorted(candidates):
        if i in used or j in used:
            continue
        (na, va, _, _, _), (nb, vb, _, _, _) = tips[i], tips[j]
        a, b = np.round(va).astype(int), np.round(vb).astype(int)
        body = straight_voxels(a, b)
        crosses = bool(drawn[tuple(body.T)].any()) if len(body) else False
        add_path_edge(graph, na, nb, body, crossing=crosses, bridge=True)
        used |= {i, j}
        bridges.append({"nodes": (na, nb), "voxels": np.vstack([a, body, b]), "gap": gap, "crossing": crosses})
    return bridges


@dataclass(frozen=True)
class BridgeGaps:
    """Joins two vessel ends that face each other across a short gap, where the segmentation broke a
    vessel.

    A vessel broken by the segmentation, for example where its staining is faint, ends in two leaf
    tips that point at each other. Two tips are joined by a straight edge, a bridge, when the gap
    between them is at most ``max_gap`` radii of the larger tip and each tip points at the other
    within 45 degrees, the direction of a tip being taken over the last two tip radii of its edge.
    The radius of a tip is the median distance to the background along its edge. Positions,
    directions and radii are measured in the unit of the spacing. Tips marked as cut by a side of
    the image (``border=True``) are not joined. Candidate bridges are taken in the order of their
    gap times one plus their larger angle in radians, and each tip is joined at most once. A bridge
    whose voxels cross another edge passes it without creating a node and is marked
    ``crossing=True``; every bridge is marked ``bridge=True``. Nodes left with two edges are then
    merged, and the merged edges keep these marks (``pyvane.graph.edit.edge_flags``): the edges
    with ``bridge=True`` are the ones whose path can leave the label.

    On synthetic data, one rule at 6 tip radii worked for both 2D and 3D, and on real stacks and
    projections nearly every bridge checked joined a vessel visible across the break (vasynth logs
    E045 and E052). A higher ``max_gap`` closes more breaks and makes more false joins.
    """

    max_gap: float = 6.0
    name: str = field(default="BridgeGaps", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        edt_um = distance_transform_edt(context.label, sampling=context.spacing)
        bridges = _bridge_gaps(graph, edt_um, context.spacing, self.max_gap)
        if bridges:
            merge_degree_two_nodes(graph, keep_rings=context.keep_rings)
            # TODO: not used in 2D and can be removed: the bridges and the merged edges already
            # have their lengths (add_path_edge, merge_degree_two_nodes)
            set_edge_lengths(graph)
        return [Decision(self.name, "join_tips", b["nodes"], b["voxels"], value=b["gap"], threshold=self.max_gap)
                for b in bridges]
