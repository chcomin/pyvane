"""The refinement step ``SplitCrossings``, for 2D images."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
import numpy as np
from skimage.draw import line

from pyvane.graph.edit import add_path_edge
from pyvane.graph.paths import arc_length, without_retracing, oriented_points, shortest_voxel_path
from pyvane.refinement.base import Decision

CANDIDATE_REACH = 1.0     # sums of the two radii
DIRECTION_SKIP = 1.5      # candidate radii
DIRECTION_SPAN = 2.0      # candidate radii
MAX_WIDTH_DIFFERENCE = 0.4     # share of the larger radius


@dataclass
class Arm:
    """An edge leaving a candidate crossing.

    Attributes:
        key: The (u, v, key) of the edge.
        inner: The edge's node in the candidate.
        outer: The edge's other node.
        points: The edge's points from the candidate's side to the outer node, centers included.
        direction: The unit vector of the arm's direction, pointing away from the candidate.
        radius: The arm's median radius, near the candidate.
    """
    key: tuple                  # (u, v, k) of the edge
    inner: object               # its node in the candidate
    outer: object               # its other node
    points: np.ndarray          # from the candidate's side to the outer node, centers included
    direction: np.ndarray       # unit vector pointing away from the candidate
    radius: float


def candidates(graph: nx.MultiGraph, edt: np.ndarray) -> list[set]:
    """The candidate crossings of the graph: the groups of nodes with three or more edges that are
    joined by edges no longer than ``CANDIDATE_REACH`` times the sum of their radii.
    """
    radius = {n: float(edt[tuple(np.round(graph.nodes[n]["center"]).astype(int))]) for n in graph.nodes}
    joined = nx.Graph()
    joined.add_nodes_from(n for n in graph.nodes if graph.degree(n) >= 3)
    for u, v, k in graph.edges(keys=True):
        if u != v and graph.degree(u) >= 3 and graph.degree(v) >= 3:
            length = arc_length(graph, graph[u][v][k]["skeleton_path"], u, v)
            if length <= CANDIDATE_REACH * (radius[u] + radius[v]):
                joined.add_edge(u, v)
    return [set(c) for c in nx.connected_components(joined)]


def arms_of(graph: nx.MultiGraph, group: set, edt: np.ndarray):
    """The center, radius and arms of a candidate crossing; the arms are None when it cannot be a
    crossing.
    """
    centers = np.array([graph.nodes[n]["center"] for n in group], float)
    center = centers.mean(axis=0)
    big = max(max(float(edt[tuple(np.round(c).astype(int))]) for c in centers), 1.0)
    arms = []
    for n in group:
        for u, v, k in graph.edges(n, keys=True):
            if u == v:
                return center, big, None
            other = v if u == n else u
            if other in group:
                continue
            points = oriented_points(graph, u, v, k, n)
            d = np.linalg.norm(points - center, axis=1)
            beyond = points[d >= DIRECTION_SKIP * big]
            if len(beyond) == 0:
                beyond = points[-1:]
            start = beyond[0]
            stop_at = np.flatnonzero(d >= (DIRECTION_SKIP + DIRECTION_SPAN) * big)
            stop = points[stop_at[0]] if len(stop_at) else points[-1]
            vec = stop - start if np.linalg.norm(stop - start) > 0.5 else points[-1] - center
            if np.linalg.norm(vec) == 0:
                return center, big, None
            reach = (DIRECTION_SKIP + DIRECTION_SPAN) * big
            ring = beyond[np.linalg.norm(beyond - center, axis=1) <= reach]
            ring = ring if len(ring) else beyond[:1]
            index = tuple(np.clip(np.round(ring).astype(int), 0, np.array(edt.shape) - 1).T)
            arms.append(Arm((u, v, k), n, other, points, vec / np.linalg.norm(vec), float(np.median(edt[index]))))
    return center, big, arms


def bend(a: Arm, b: Arm) -> float:
    """The bend of two arms: 180 degrees minus the angle between their directions, 0 for a straight
    line.
    """
    return float(np.degrees(np.arccos(np.clip(-a.direction @ b.direction, -1.0, 1.0))))


def _pair_ok(a: Arm, b: Arm, limit: float) -> bool:
    """Whether two arms form one vessel: a bend of at most ``limit`` degrees and similar widths."""
    width_difference = abs(a.radius - b.radius)
    return bend(a, b) <= limit and width_difference <= MAX_WIDTH_DIFFERENCE * max(a.radius, b.radius, 1e-6)


def find_pairs(arms: list[Arm], max_bend: float) -> list[tuple[Arm, Arm]]:
    """The pairs of arms that continue each other across a candidate: both pairs of the best pairing
    of four arms, or the straightest pair of five or more arms; empty when the arms do not pair.
    """
    if len(arms) == 4:
        best = None
        for i in (1, 2, 3):
            p = (arms[0], arms[i])
            q = tuple(a for a in arms[1:] if a is not arms[i])
            worst = max(bend(*p), bend(*q))
            if best is None or worst < best[0]:
                best = (worst, p, q)
        _, p, q = best
        return [p, q] if _pair_ok(*p, max_bend) and _pair_ok(*q, max_bend) else []
    if len(arms) >= 5:
        a, b = min(combinations(arms, 2), key=lambda ab: bend(*ab))
        return [(a, b)] if _pair_ok(a, b, max_bend / 2.0) else []
    return []


def _segment(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The voxels of the straight segment from ``p`` to ``q``, both included."""
    rr, cc = line(*np.round(p).astype(int), *np.round(q).astype(int))
    return np.column_stack([rr, cc]).astype(float)


def _join(start: np.ndarray, end: np.ndarray, label: np.ndarray) -> np.ndarray:
    """The voxels from ``start`` to ``end``, both included: the straight segment between them when
    it stays in the label, and otherwise the shortest path through the label, so that the graph
    keeps to the label.
    """
    segment = _segment(start, end)
    if label[tuple(segment.astype(int).T)].all():
        return segment
    goal = tuple(np.round(end).astype(int))
    path = shortest_voxel_path(np.round(start).astype(int), lambda voxel: voxel == goal,
                               lambda voxel: (all(0 <= c < n for c, n in zip(voxel, label.shape))
                                              and bool(label[voxel])))
    if path is None:
        raise ValueError(f"the label does not join {tuple(start)} to {goal}")
    return path.astype(float)


def _center_voxel(center: np.ndarray, label: np.ndarray, radius: float) -> np.ndarray:
    """The voxel of a candidate's center, or the label voxel nearest to it when the center falls
    outside the label (the center is a mean of node centers).
    """
    voxel = np.round(center).astype(int)
    if label[tuple(voxel)]:
        return voxel
    reach = int(np.ceil(radius)) + 1
    low = np.maximum(voxel - reach, 0)
    window = label[tuple(slice(a, b) for a, b in zip(low, voxel + reach + 1))]
    candidates = np.argwhere(window) + low
    return candidates[np.argmin(np.linalg.norm(candidates - center, axis=1))]


def _outside(arm: Arm, center: np.ndarray, radius: float) -> np.ndarray:
    """The points of an arm from its first point farther than ``radius`` from ``center``."""
    far = np.flatnonzero(np.linalg.norm(arm.points - center, axis=1) > radius)
    return arm.points[far[0]:] if len(far) else arm.points[-1:]


def _split_crossings(graph: nx.MultiGraph, label: np.ndarray, edt: np.ndarray,
                     max_bend: float) -> list[dict]:
    """Splits the crossings of a 2D graph, in place (the method of ``SplitCrossings``).

    Args:
        graph: The refined 2D graph.
        label: The binary label.
        edt: The distance transform of the label, in voxels.
        max_bend: The largest bend of a pair of arms, in degrees.

    Returns:
        The crossings split, each as a dictionary with the candidate's nodes (``"nodes"``), its
        (y, x) center (``"center"``) and the bend of each pair (``"bends"``).
    """
    found = []
    for group in candidates(graph, edt):
        if not all(n in graph for n in group):
            continue
        center, big, arms = arms_of(graph, group, edt)
        if not arms or len(arms) < 4:
            continue
        pairs = find_pairs(arms, max_bend)
        if not pairs:
            continue
        paired = {id(a) for p in pairs for a in p}
        rest = [a for a in arms if id(a) not in paired]
        center_voxel = _center_voxel(center, label, big)
        new_center = None
        if rest:
            new_center = max(graph.nodes) + 1
            graph.add_node(new_center, center=center_voxel, skeleton_voxels=center_voxel[None])
        # each arm is cut where it leaves the candidate's disk and joined through the center
        # (``_join``), so the new paths do not run back over the arms' common voxels
        for a, b in pairs:
            pa, pb = _outside(a, center, big), _outside(b, center, big)
            through = without_retracing(np.round(np.vstack([
                pa[::-1], _join(pa[0], center_voxel, label)[1:],
                _join(center_voxel, pb[0], label)[1:-1], pb])).astype(int))
            add_path_edge(graph, a.outer, b.outer, through[1:-1], crossing=True)
        joins = []
        for a in rest:
            pa = _outside(a, center, big)
            join = _join(center_voxel, pa[0], label)[:-1]
            joins.append(join)
            points = without_retracing(np.round(np.vstack([join, pa])).astype(int))
            add_path_edge(graph, new_center, a.outer, points[1:-1])
        if rest:
            # the new node stands for the candidate's nodes and the joins to its arms
            clusters = [np.asarray(graph.nodes[n].get("skeleton_voxels", graph.nodes[n]["center"]),
                                   int).reshape(-1, 2) for n in group]
            graph.nodes[new_center]["skeleton_voxels"] = np.unique(
                np.vstack(clusters + [np.round(j).astype(int).reshape(-1, 2) for j in joins]),
                axis=0)
        graph.remove_nodes_from(group)
        found.append({"nodes": tuple(group), "center": center, "bends": [bend(a, b) for a, b in pairs]})
    return found


@dataclass(frozen=True)
class SplitCrossings:
    """Splits the junctions that are in fact two vessels crossing in a 2D image.

    In a 2D image of a thick section, or in a projection of a stack, two vessels at different depths
    that cross look like a junction: one node with four edges, or close nodes with three. This step
    finds such places and replaces the junction by two edges that pass through each other without a
    shared node, marked ``crossing=True``. In a 3D stack vessels at different depths do not touch,
    so the step works in 2D only.

    The method works with the local vessel radius r, the label's distance transform. A *candidate*
    is a group of nodes with three or more edges joined by edges no longer than ``CANDIDATE_REACH``
    times the sum of their radii; its center is the mean of their centers and its radius R the
    largest of their radii (at least one voxel). Its *arms* are the edges that leave it; a candidate
    with an edge from a node to itself is not a crossing. The direction of an arm is measured from
    its first point farther than ``DIRECTION_SKIP`` R from the center to its first point farther
    than (``DIRECTION_SKIP`` + ``DIRECTION_SPAN``) R, so that the blob where the two vessels overlap
    is skipped. The *bend* of two arms is 180 degrees minus the angle between their directions, 0
    for a straight line. A candidate with four arms is a crossing when its arms pair into two lines
    whose bends are both at most ``max_bend`` degrees and whose two arms have similar widths (the
    median radii differ by at most ``MAX_WIDTH_DIFFERENCE`` times the larger one). A candidate with
    five or more arms gives up its straightest pair when that pair's bend is at most half of
    ``max_bend``, as for a vessel passing next to a junction; the other arms meet at a new node.
    The arms are cut where they leave the disk of radius R around the center and joined through the
    center, by straight segments where these stay in the label and by the shortest path through the
    label elsewhere, so that the new edges keep to the label.

    The step is not in the default refiner because on noisy labels it also splits real junctions
    (vasynth log E042), and on real projections a crossing often cannot be told from a junction
    (E052). A higher ``max_bend`` splits more crossings and more real junctions.
    """

    max_bend: float = 45.0
    name: str = field(default="SplitCrossings", init=False, repr=False)
    supported_ndims: tuple = field(default=(2,), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        found = _split_crossings(graph, context.label, context.distance_to_background,
                                 self.max_bend)
        return [Decision(self.name, "split_crossing", f["nodes"], np.atleast_2d(f["center"]),
                         value=max(f["bends"]), threshold=self.max_bend) for f in found]
