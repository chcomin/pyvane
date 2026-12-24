"""The refinement step ``BridgeGaps``."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from pyvane.graph.edit import add_path_edge, merge_degree_two_nodes, set_edge_lengths
from pyvane.graph.paths import oriented_points
from pyvane.refinement.base import Decision
from pyvane.refinement.bulges import STUBS, LeafMaps, _inside_depth, cut_bulge, typical_radius

# The 3D rule
MAX_TIP_ANGLE = 45.0        # degrees
DIRECTION_SPAN = 2.0          # tip radii

# The 2D rule
DIRECTION_SPAN_R = 2.0        # typical radii, the stretch of a leaf's path that gives its direction
SEGMENT_STEP = 0.25           # voxels, the spacing of the points at which a bridge's segment is read


def straight_voxels(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The voxels on the segment from ``a`` to ``b``, evenly spaced and rounded, without ``a`` and
    ``b``.
    """
    n = int(np.ceil(np.abs(b - a).max()))
    t = np.linspace(0, 1, n + 1)[1:-1, None]
    return np.round(a + t * (b - a)).astype(int)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def _distance_to_segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    direction = end - start
    fraction = np.clip(((points - start) @ direction) / max(direction @ direction, 1e-12), 0, 1)
    return np.linalg.norm(points - (start + fraction[:, None] * direction), axis=1)


def leaf_tips(graph: nx.MultiGraph, edt_um: np.ndarray, spacing: np.ndarray) -> list[tuple]:
    """The leaf tips of the graph for the 3D rule, each as (node, position in voxels, position in
    micrometres, unit direction in micrometres pointing out of the tip, radius in micrometres).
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


def _bridge_gaps_3d(graph: nx.MultiGraph, edt_um: np.ndarray, spacing, max_gap: float) -> list[dict]:
    """Adds the bridges of the 3D rule to the graph, in place.

    Args:
        graph: The refined graph.
        edt_um: The distance of each label voxel to the background, in micrometres
            (``distance_transform_edt(label, sampling=spacing)``).
        spacing: The voxel size in micrometres.
        max_gap: The largest gap bridged, in tip radii.

    Returns:
        The bridges, each as a dictionary with the two tip nodes (``"nodes"``), the bridge's voxels
        with the tips (``"voxels"``) and the gap in tip radii (``"gap"``).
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
        bridges.append({"nodes": (na, nb), "voxels": np.vstack([a, body, b]), "gap": gap})
    return bridges


def _isolated_length(region: np.ndarray, points: np.ndarray) -> float:
    """The length of the region of an edge with no junction (a crop of the label map holding it),
    along the edge's points (in the crop's coordinates, from one end to the other).

    The path is split at half its length and each voxel of the region is given to the nearer half,
    as the label map gives each voxel to the nearest centerline. The wall is the voxels of the first
    half that touch the second, and the length is the two halves' inside depths from the wall
    (``bulges._inside_depth``) added: with the half voxel of each, the two ends count to the label's
    surface and the wall once, so a band n voxels long has length n.
    """
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    split = int(np.clip(np.searchsorted(along, along[-1] / 2), 1, len(points) - 1))
    distances = []
    for half in (points[:split], points[split:]):
        mask = np.zeros(region.shape, bool)
        voxels = np.round(half).astype(int)
        inside = np.all((voxels >= 0) & (voxels < region.shape), axis=1)
        mask[tuple(voxels[inside].T)] = True
        distances.append(distance_transform_edt(~mask) if mask.any() else np.full(region.shape, np.inf))
    first = region & (distances[0] <= distances[1])
    second = region & ~first
    wall = first & ndi.binary_dilation(second, structure=np.ones((3, 3), bool))
    return _inside_depth(first & ~wall, wall) + _inside_depth(second, wall)


def _elongation(graph: nx.MultiGraph, tip, edge: tuple, edge_id: int, maps: LeafMaps) -> float:
    """The elongation of a tip's leaf for the 2D rule: its length over its mean width, length^2 /
    area (see ``BridgeGaps``); 0 for a stub or a leaf with no region."""
    u, v, key = edge
    parent = v if u == tip else u
    if graph.degree(parent) >= 3:
        parts = cut_bulge(graph, tip, parent, key, maps)
        if parts["structure"] in STUBS or not parts["area"]:
            return 0.0
        return (parts["depth"] - 0.5) ** 2 / parts["area"]
    if not 0 < edge_id <= len(maps.boxes) or maps.boxes[edge_id - 1] is None:
        return 0.0
    box = maps.boxes[edge_id - 1]
    low = np.array([s.start for s in box]) - 1
    region = np.pad(maps.edge_image[box] == edge_id, 1)
    # read from the same end for both tips, so that the region has one length
    length = _isolated_length(region, oriented_points(graph, u, v, key, min(u, v)) - low)
    return length ** 2 / region.sum()


def _tube(shape: tuple, start: np.ndarray, end: np.ndarray,
          radius: float) -> tuple[tuple, np.ndarray, np.ndarray, np.ndarray]:
    """The voxels whose centers lie within ``radius`` of the segment from ``start`` to ``end``: the
    window of the image that holds them, its first voxel, their mask in the window, and the mask of
    those between the two ends (whose centers project onto the segment, the rest being the two
    round caps behind the ends)."""
    pad = int(np.ceil(radius)) + 1
    low = np.maximum(np.floor(np.minimum(start, end)).astype(int) - pad, 0)
    high = np.minimum(np.ceil(np.maximum(start, end)).astype(int) + pad + 1, shape)
    window = tuple(slice(a, b) for a, b in zip(low, high))
    grid = (np.indices(tuple(high - low)).reshape(len(shape), -1).T + low).astype(float)
    inside = _distance_to_segment(grid, start, end) <= radius
    direction = end - start
    along = ((grid - start) @ direction) / max(direction @ direction, 1e-12)
    between = inside & (along >= 0) & (along <= 1)
    return window, low, inside.reshape(tuple(high - low)), between.reshape(tuple(high - low))


def _leaf_pieces(region: np.ndarray, between: np.ndarray, tip: np.ndarray,
                 low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A leaf's region in the tube (``region``, a mask of the tube's window) split into pieces (full
    neighborhood): the piece that holds the leaf's tip, empty when the tip is not in the region, and
    the other pieces that reach between the two tips (``between``), as two masks."""
    pieces, _ = ndi.label(region, np.ones((3, 3), bool))
    at_tip = pieces[tuple(np.round(tip).astype(int) - low)]
    tip_piece = (pieces == at_tip) & (at_tip > 0)
    crossing = np.setdiff1d(np.unique(pieces[between & region & ~tip_piece]), [0])
    return tip_piece, np.isin(pieces, crossing)


def _gap_in_sight(label: np.ndarray, edge_image: np.ndarray, start: np.ndarray, end: np.ndarray,
                  ids: tuple, parent_ids: tuple, radius: float) -> float | None:
    """The gap between two tips at ``start`` and ``end``, the length in voxels of the segment between
    them outside the label, when the two tips are in sight of each other, and None otherwise.

    The tube is the voxels within ``radius`` of the segment. Each leaf's region in the label map
    (``ids``) inside the tube is split into pieces (full neighborhood), and the piece that holds the
    leaf's tip counts as the leaf. Another piece that reaches between the two tips (voxels whose
    centers project onto the segment) is the leaf's own vessel coming back across the gap, such as
    the earlier stretch of a leaf that bends back, and is in the way like any other vessel. Other
    pieces lie in the round caps of the tube behind the tips, where a leaf's own sides come back to
    the tube's edge with their link to the tip just outside it, and are left out, as is the rest
    of the two leaves' regions in the caps. The tips are in sight when every point of the segment, read at points ``SEGMENT_STEP`` apart at their nearest
    voxels, is background or in one of the two tip pieces, and when no other label voxel lies in
    the tube, leaving out the regions of the edges at the parent node of one of the leaves
    (``parent_ids``, one list per leaf).
    """
    window, low, tube, between = _tube(label.shape, start, end, radius)
    in_tube = label[window] & tube
    window_ids = edge_image[window]
    tip_pieces = np.zeros(tube.shape, bool)
    for tip, edge_id in zip((start, end), ids):
        tip_piece, crossing = _leaf_pieces(in_tube & (window_ids == edge_id), between, tip, low)
        if crossing.any() or not tip_piece.any():
            return None
        tip_pieces |= tip_piece
    length = float(np.linalg.norm(end - start))
    n = max(int(np.ceil(length / SEGMENT_STEP)), 1)
    points = start + ((np.arange(n) + 0.5) / n)[:, None] * (end - start)
    voxels = tuple((np.round(points).astype(int) - low).T)
    in_label = label[window][voxels]
    if (in_label & ~tip_pieces[voxels]).any():
        return None
    in_the_way = in_tube & ~tip_pieces & ~(~between & np.isin(window_ids, ids))
    if not any(not (in_the_way & ~np.isin(window_ids, parents)).any() for parents in parent_ids):
        return None
    return float((~in_label).sum()) * length / n


def _tube_voxels(label: np.ndarray, start: np.ndarray, end: np.ndarray, radius: float) -> np.ndarray:
    """The background voxels whose centers lie within ``radius`` of the segment from ``start`` to
    ``end``."""
    pad = int(np.ceil(radius)) + 1
    low = np.maximum(np.floor(np.minimum(start, end)).astype(int) - pad, 0)
    high = np.minimum(np.ceil(np.maximum(start, end)).astype(int) + pad + 1, label.shape)
    window = tuple(slice(a, b) for a, b in zip(low, high))
    points = np.argwhere(~label[window]) + low
    return points[_distance_to_segment(points.astype(float), start, end) <= radius]


def _bridge_gaps_2d(graph: nx.MultiGraph, label: np.ndarray, distance_to_background: np.ndarray,
                    max_gap: float, max_angle: float, min_elongation: float,
                    both_elongated: bool) -> list[dict]:
    """Adds the bridges of the 2D rule to the graph, in place (see ``BridgeGaps``).

    Returns:
        The bridges, each as a dictionary with the two tip nodes (``"nodes"``), the bridge's voxels
        with the tips (``"voxels"``), the gap in typical radii (``"gap"``) and the background
        voxels of its tube (``"added_voxels"``).
    """
    radius = typical_radius(label)
    if radius == 0:
        return []
    maps = LeafMaps(graph, label)
    edge_image = maps.edge_image

    def edge_id(u, v, key):
        return maps.id_of_edge.get((min(u, v), max(u, v), key), -1)
    tips = []
    for node in graph.nodes:
        if graph.degree(node) != 1 or graph.has_edge(node, node) or graph.nodes[node].get("border"):
            continue
        ((u, v, key),) = graph.edges(node, keys=True)
        edge = (min(u, v), max(u, v), key)
        points = oriented_points(graph, u, v, key, node)
        distances = np.linalg.norm(points - points[0], axis=1)
        far = np.flatnonzero(distances >= DIRECTION_SPAN_R * radius)
        vector = points[0] - points[far[0] if len(far) else -1]
        if not np.linalg.norm(vector):
            continue
        own = edge_id(*edge)
        parent = v if u == node else u
        parent_ids = [edge_id(a, b, k) for a, b, k in graph.edges(parent, keys=True)
                      if (min(a, b), max(a, b), k) != edge] if graph.degree(parent) >= 3 else []
        box = maps.boxes[own - 1] if 0 < own <= len(maps.boxes) else None
        reach = 0.0
        if box is not None:
            voxels = np.argwhere(edge_image[box] == own) + [s.start for s in box]
            reach = float(np.linalg.norm(voxels - points[0], axis=1).max()) + 1.0
        tips.append({"node": node, "edge": edge, "id": own, "parent_ids": parent_ids,
                     "position": points[0], "direction": vector / np.linalg.norm(vector),
                     "reach": reach})
    if len(tips) < 2:
        return []
    elongations = {}

    def elongated(index):
        if index not in elongations:
            tip = tips[index]
            elongations[index] = _elongation(graph, tip["node"], tip["edge"], tip["id"], maps) >= min_elongation
        return elongations[index]
    largest_gap = max_gap * radius
    positions = np.array([tip["position"] for tip in tips])
    largest_reach = max(tip["reach"] for tip in tips)
    candidates = []
    for i, j in cKDTree(positions).query_pairs(largest_gap + 2 * largest_reach):
        a, b = tips[i], tips[j]
        if a["edge"] == b["edge"]:
            continue
        # the segment can run inside each leaf's region at most as far as the region reaches
        tip_distance = float(np.linalg.norm(b["position"] - a["position"]))
        if not 0 < tip_distance <= largest_gap + a["reach"] + b["reach"]:
            continue
        toward_b = (b["position"] - a["position"]) / tip_distance
        worst = max(_angle(a["direction"], toward_b), _angle(b["direction"], -toward_b))
        if worst > max_angle:
            continue
        gap = _gap_in_sight(label, edge_image, a["position"], b["position"], (a["id"], b["id"]),
                            (a["parent_ids"], b["parent_ids"]), radius)
        if gap is None or gap > largest_gap or worst > max_angle * (1 - gap / largest_gap):
            continue
        if not ((elongated(i) and elongated(j)) if both_elongated else (elongated(i) or elongated(j))):
            continue
        candidates.append((gap, i, j))
    used, bridges = set(), []
    for gap, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        used |= {i, j}
        a, b = tips[i], tips[j]
        start, end = np.round(a["position"]).astype(int), np.round(b["position"]).astype(int)
        body = straight_voxels(start, end)
        add_path_edge(graph, a["node"], b["node"], body, bridge=True)
        tube_radius = min(radius, distance_to_background[tuple(start)], distance_to_background[tuple(end)])
        bridges.append({"nodes": (a["node"], b["node"]), "voxels": np.vstack([start, body, end]),
                        "gap": gap / radius,
                        "added_voxels": _tube_voxels(label, a["position"], b["position"], tube_radius)})
    return bridges


def bridge_runs(graph: nx.MultiGraph, added_voxels: np.ndarray) -> dict[tuple, list[tuple[int, int]]]:
    """Where the bridges of ``BridgeGaps`` lie along the paths of a refined 2D graph.

    A bridge is merged with the two leaves it joins into one edge, which may hold several bridges.
    The refinement adds the background voxels of the bridge's tube (``added_voxels``,
    ``RefineResult.added_voxels``), which form one piece (full neighborhood), and no other path
    leaves the label, so each bridge of an edge is a piece of the added voxels that its
    ``skeleton_path`` enters. The bridge's run goes from the first to the last path voxel in its
    piece: from where the path leaves the label to where it comes back for good, the part of the
    bridge inside the two leaves' labels left out. A path voxel within the run may be a label
    voxel, where the path grazes a corner of a leaf's label before entering it. Two bridges whose
    tubes touch would be found as one.

    Args:
        graph: The refined graph.
        added_voxels: The mask of the voxels the refinement added to the label.

    Returns:
        For each edge (u, v, key) with u <= v that holds a bridge, its bridges as (start, stop)
        indices into ``skeleton_path`` (stop excluded), in the order of the path.
    """
    added_voxels = np.asarray(added_voxels, bool)
    pieces, _ = ndi.label(added_voxels, np.ones((3,) * added_voxels.ndim, bool))
    runs = {}
    for u, v, key, data in graph.edges(keys=True, data=True):
        path = np.asarray(data["skeleton_path"], int).reshape(-1, added_voxels.ndim)
        if not len(path):
            continue
        inside = np.all((path >= 0) & (path < added_voxels.shape), axis=1)
        piece_of = np.zeros(len(path), int)
        piece_of[inside] = pieces[tuple(path[inside].T)]
        spans = []
        for piece in np.unique(piece_of[piece_of > 0]):
            indices = np.flatnonzero(piece_of == piece)
            spans.append((int(indices[0]), int(indices[-1]) + 1))
        if spans:
            runs[(min(u, v), max(u, v), key)] = sorted(spans)
    return runs


@dataclass(frozen=True)
class BridgeGaps:
    """Joins two vessel ends that face each other across a short gap, where the segmentation broke a
    vessel.

    A vessel broken by the segmentation, for example where its staining is faint, ends in two leaf
    tips that point at each other. Two tips are joined by a straight edge, a bridge. Tips marked as
    cut by a side of the image (``border=True``) are not joined, nor the two ends of one edge, and
    each tip is joined at most once.

    In 2D, the measures are in units of R, the typical vessel radius of the label
    (``bulges.typical_radius``), and the leaves are read on the label map
    (``pyvane.graph.label_map``), each leaf being the part of the label nearest its path. Two tips
    are joined when:

    - The gap, the length of the straight segment between the tips outside the two leaves'
      regions, is at most ``max_gap`` R.
    - They are in sight of each other. In the tube of the voxels within R of the segment, each
      leaf's region counts as the leaf in the piece that holds its tip; another piece of it that
      reaches between the two tips is the leaf's own vessel coming back across the gap, such as
      the earlier stretch of a leaf that bends back, and is in the way like any other vessel. In
      the round caps of the tube behind the tips, where a leaf's own sides come back to the
      tube's edge, the two leaves' regions are left out. The segment passes through no label voxel outside
      the two tip pieces, and no other label voxel lies in the tube, leaving out the other edges
      at the parent node of one of the leaves (its parent vessel and sibling branches), so the
      parent vessels of both leaves may not both be in the way.
    - Each tip points at the other: the angle between the direction of each tip, taken over the
      last 2 R of its path (or the whole path when shorter), and the segment toward the other tip
      is at most ``max_angle`` x (1 - gap / ``max_gap``) degrees, so the farther apart the tips,
      the straighter the vessel must continue, with ``max_angle`` at a gap of 0 and 0 at
      ``max_gap``.
    - Both leaves, or one when ``both_elongated`` is False, are elongated: their length over their
      mean width (length^2 / area) is at least ``min_elongation``. For a leaf at a junction it is
      measured on its bulge (``bulges.cut_bulge``, as ``PruneBulges`` judges it), its length being
      its depth from the wall at its mouth less half a voxel: this is half the bulge size of
      ``PruneBulges``. For an edge with no junction it is measured on its whole region, its path
      being split at half its length, each voxel of the region going to the nearer half, and its
      length being the two halves' depths from where they meet added. A band n voxels long and w
      wide has elongation n/w either way. A short piece does not show whether it continues across
      the gap, and a slightly elongated one may point anywhere.

    The pairs that pass are taken in the order of their gap. The bridge's background voxels, those
    within min(R, r1, r2) of the segment, where r1 and r2 are the tips' distances to the
    background, are added to ``Context.added_voxels`` and to the decision
    (``Decision.added_voxels``): the label itself is not changed, and the bridge's path lies in the
    label with them (``bridge_runs`` finds the bridges along the merged edges).

    The defaults were set by eye on candidate bridges drawn from 2,919 real 2D projections: gaps
    above 2 R and angles near the limit included wrong joins, and leaves with an elongation below 2
    gave unreliable directions.

    In 3D, the rule is the earlier one: two tips are joined when the gap between them is at most
    ``max_gap`` radii of the larger tip, the radius of a tip being the median distance to the
    background along its edge, and each tip points at the other within 45 degrees, the direction
    of a tip being taken over the last two tip radii of its edge. Positions, directions and radii
    are measured in the unit of the spacing. Candidates are taken in the order of their gap times
    one plus their larger angle in radians. A bridge whose voxels cross another edge passes it
    without creating a node and is marked ``crossing=True``. On synthetic data, one rule at 6 tip
    radii worked (vasynth logs E045 and E052); ``default(3)`` uses it.

    Every bridge is marked ``bridge=True``. Nodes left with two edges are then merged, and the
    merged edges keep these marks (``pyvane.graph.edit.edge_flags``): the edges with
    ``bridge=True`` are the ones whose path can leave the label.
    """

    # TODO: the 3D rule is kept until 3D is reviewed; its max_gap is in tip radii (6.0 in
    # default(3)), and max_angle, min_elongation and both_elongated are not used
    max_gap: float = 2.0
    max_angle: float = 45.0
    min_elongation: float = 2.0
    both_elongated: bool = True
    name: str = field(default="BridgeGaps", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        if context.ndim == 2:
            bridges = _bridge_gaps_2d(graph, context.label, context.distance_to_background, self.max_gap,
                                      self.max_angle, self.min_elongation, self.both_elongated)
            for bridge in bridges:
                context.added_voxels[tuple(bridge["added_voxels"].T)] = True
        else:
            edt_um = distance_transform_edt(context.label, sampling=context.spacing)
            bridges = _bridge_gaps_3d(graph, edt_um, context.spacing, self.max_gap)
        if bridges:
            merge_degree_two_nodes(graph, keep_rings=context.keep_rings)
            # TODO: not used in 2D and can be removed: the bridges and the merged edges already
            # have their lengths (add_path_edge, merge_degree_two_nodes)
            set_edge_lengths(graph)
        return [Decision(self.name, "join_tips", b["nodes"], b["voxels"], value=b["gap"], threshold=self.max_gap,
                         added_voxels=b.get("added_voxels", np.zeros((0, context.ndim), int)))
                for b in bridges]
