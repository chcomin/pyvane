"""The refinement step ``PruneBulges``, which removes the leaf branches that bulge only a little
out of the label where they meet the other branches (2D only).

The idea, a bulge size measured in units of the leaf's own radius, is that of Drees et al. (2021)
and Voreen; the way the leaf is cut from its junction, measured and compared with the vessels of
the image is pyvane's (``cut_bulge``)."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.graph.label_map import centerline_map_to_edges, map_label_to_centerline
from pyvane.metrics.edges import smooth_path
from pyvane.refinement.base import _pair, _run_and_record, removed_path
from pyvane.refinement.border import is_border_leaf

# The smallest bulge size (``cut_bulge``) of a kept leaf, and the bulge height (length + stretch),
# in typical vessel radii of the label (``typical_radius``), from which a leaf is kept whatever its
# bulge size. A bulge size of 2.5 is needed to remove the teeth that a staircase surface grows when
# a label is upsampled 2x; the height keeps most of the short real branches that this size alone
# would remove. On 74 leaves of real 2D labels judged by eye, the pair removed 12 of 56 real
# branches, most of them just below the height, and kept 2 of 18 spurs.
MIN_BULGE_SIZE = 2.5
MIN_SALIENT_HEIGHT = 1.5
# Added to a distance between voxel centers that ends at a surface voxel, since the label's surface
# lies between that voxel and the background
HALF_VOXEL = 0.5


def _surface_voxels(label: np.ndarray) -> np.ndarray:
    """The label voxels with a background face neighbor; outside the image counts as label."""
    cross = ndi.generate_binary_structure(label.ndim, 1)
    return label & ~ndi.binary_erosion(label, cross, border_value=1)


class LeafMaps:
    """The images ``cut_bulge`` needs, made once per refinement call: the label, its surface
    voxels, the image of edge ids of the label map (``pyvane.graph.label_map``), the id of each
    edge (u, v, key) with u < v, and the bounding box of each id."""

    def __init__(self, graph: nx.MultiGraph, label: np.ndarray):
        self.label = np.asarray(label, bool)
        labeled, centerline_of_id, _ = map_label_to_centerline(graph, self.label)
        self.edge_image, edge_of_id = centerline_map_to_edges(labeled, centerline_of_id)
        self.id_of_edge = {edge: edge_id for edge_id, edge in edge_of_id.items()}
        self.surface = _surface_voxels(self.label)
        self.boxes = ndi.find_objects(self.edge_image)


def typical_radius(label: np.ndarray) -> float:
    """The typical vessel radius of a 2D label, in voxels: twice the mean, over the label's voxels,
    of their distance to the label's surface (the distance to the nearest background voxel minus
    half a voxel). For a strip of half-width r the distances spread evenly from 0 to r, so this is
    r; for a network it is an area-weighted radius. It depends on the label only, so it scales
    with the voxel size."""
    label = np.asarray(label, bool)
    if not label.any():
        return 0.0
    distance = ndi.distance_transform_edt(label)
    return 2 * float(np.mean(distance[label] - HALF_VOXEL))


def _first_crossing(polyline: np.ndarray, corner_a: np.ndarray, corner_b: np.ndarray):
    """The first point where ``polyline`` (2D, from the parent node to the tip) crosses the line
    through the two corners, as (segment index, fraction along that segment), or None."""
    direction = corner_b - corner_a
    normal = np.array([-direction[1], direction[0]])
    side = (polyline - corner_a) @ normal
    for index in range(len(polyline) - 1):
        if side[index] == 0:
            return index, 0.0
        if side[index] * side[index + 1] < 0:
            return index, side[index] / (side[index] - side[index + 1])
    if side[-1] == 0:
        return len(polyline) - 2, 1.0
    return None


def _distance_to_segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    direction = end - start
    fraction = np.clip(((points - start) @ direction) / max(direction @ direction, 1e-12), 0, 1)
    return np.linalg.norm(points - (start + fraction[:, None] * direction), axis=1)


# The smoothing of the leaf's centerline for its length, in points (as ``measure_edges`` in 2D)
LENGTH_SIGMA = 1.0


def _nearest_inside(region: np.ndarray, sources: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every voxel of ``region`` (2D), the distance to the nearest of the ``sources`` voxels
    along paths inside the region (steps of 1 and sqrt(2) between full neighbors), and the index of
    that source. Voxels the sources cannot reach get an infinite distance and index -1."""
    index = -np.ones(region.shape, np.int64)
    voxels = np.argwhere(region)
    index[tuple(voxels.T)] = np.arange(len(voxels))
    rows, cols, weights = [], [], []
    for step in ((0, 1), (1, 0), (1, 1), (1, -1)):
        start = voxels
        end = voxels + step
        inside = np.all((end >= 0) & (end < region.shape), axis=1)
        start, end = start[inside], end[inside]
        linked = region[tuple(end.T)]
        rows.append(index[tuple(start[linked].T)])
        cols.append(index[tuple(end[linked].T)])
        weights.append(np.full(linked.sum(), np.hypot(*step)))
    rows, cols, weights = np.concatenate(rows), np.concatenate(cols), np.concatenate(weights)
    adjacency = coo_matrix((weights, (rows, cols)), shape=(len(voxels), len(voxels))).tocsr()
    in_image = np.all((sources >= 0) & (sources < np.array(region.shape)), axis=1)
    source_ids = -np.ones(len(sources), np.int64)
    source_ids[in_image] = index[tuple(sources[in_image].T)]
    distance_image = np.full(region.shape, np.inf)
    source_image = -np.ones(region.shape, np.int64)
    known = source_ids >= 0
    if not known.any():
        return distance_image, source_image
    distance, _, nearest = dijkstra(adjacency, directed=False, indices=source_ids[known],
                                    min_only=True, return_predecessors=True)
    # dijkstra names the nearest source by its node; turn that into the source's position in
    # ``sources``
    position_of_node = {node: position for position, node in zip(np.flatnonzero(known), source_ids[known])}
    distance_image[tuple(voxels.T)] = distance
    source_image[tuple(voxels.T)] = [position_of_node.get(node, -1) for node in nearest]
    return distance_image, source_image


def _distance_from_line(region: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """For every voxel of ``region`` (2D), the distance inside the region to the voxels that the
    segment between the two ``corners`` passes through (those in the region)."""
    length = np.linalg.norm(corners[1] - corners[0])
    steps = np.linspace(0, 1, max(int(np.ceil(4 * length)), 1) + 1)[:, None]
    line = np.unique(np.round(corners[0] + steps * (corners[1] - corners[0])).astype(int), axis=0)
    inside = np.all((line >= 0) & (line < np.array(region.shape)), axis=1)
    line = line[inside]
    line = line[region[tuple(line.T)]]
    if not len(line):
        return np.full(region.shape, np.inf)
    return _nearest_inside(region, line)[0]


def _point_mask(voxels: np.ndarray, shape) -> np.ndarray:
    """The mask of the given voxels that lie inside an image of ``shape``."""
    mask = np.zeros(shape, bool)
    inside = np.all((voxels >= 0) & (voxels < np.array(shape)), axis=1)
    mask[tuple(voxels[inside].T)] = True
    return mask


def cut_bulge(graph: nx.MultiGraph, tip, parent, key, maps: LeafMaps) -> dict:
    """The bulge size of the leaf from ``parent`` to ``tip``, with the leaf cut at the mouth of the
    bulge (2D only), and its parts.

    - Corners: the leaf's voxels (label map) that lie on the label's surface or on the image's side
      and touch (full neighborhood) a voxel of another edge, any edge of the graph (taking only the
      edges at ``parent`` loses the corners of about a fifth of the leaves, where the label map
      gives the leaf's surroundings to a neighboring vessel). Touching voxels are grouped into
      corners by full connectivity, and each corner is placed at its voxels' mean. A corner lies on one side of the
      leaf, given by the leaf's direction at its nearest centerline point; on each side the corner
      nearest the parent node is used.
    - Cut point: with a corner on each side, the first point where the leaf's centerline, from the
      parent node to the tip, crosses the line through the two corners. With a single corner, the
      centerline point nearest it; with none, the parent node.
    - The centerline is the leaf's path from the parent node to the tip, smoothed along its length
      as for the edge lengths (``metrics.edges.smooth_path``, ``LENGTH_SIGMA`` points) so that its
      voxel staircase does not lengthen it; the cut point is found on it.
    - length: the arc length along the smoothed centerline from the cut point to the tip.
    - Distances from the leaf's points to its surface voxels are taken inside the leaf's voxels
      (shortest paths through full neighbors), and each surface voxel is given to the leaf point
      (path voxel or tip) nearest it in that sense, so that a voxel the label curves away from is
      not given to a point across the background.
    - stretch: how far the label goes on beyond the tip. Of the surface voxels given to the tip,
      those on the tip's side of the cut line and no farther from the tip than from the line
      are the candidates (they lie beyond the tip, not beside the bulge's mouth), and the one
      farthest from the line is the top of the bulge, the distance to the line being taken inside the leaf's voxels,
      from the voxels the segment between the corners passes through; among voxels equally far,
      the one nearest the tip. The stretch is its distance to the tip, as above, plus half a
      voxel (half a voxel when there is no candidate: nothing of the label lies beyond the tip). Only the tip's voxels are candidates, so that a branch curving
      back towards the line does not have its bend counted again. With fewer than two corners
      there is no cut line, and the stretch is the largest distance from the tip to its surface
      voxels plus half a voxel; it is 0 if the tip has no surface voxels.
    - When the centerline does not cross the line through the two corners, the bulge is measured
      from that line instead: length is 0 and stretch is the largest distance from the line to the
      leaf's surface voxels on the bulge's side of it (inside the leaf's voxels, as above), plus
      half a voxel. The bulge's side is the
      one away from the voxels of other edges that touch the leaf's voxels.
    - radius: the half width of the bulge's mouth, half the distance between the two corners plus
      half a voxel (the corners are voxel centers on the surface, which lies half a voxel further
      out). With fewer than two corners there is no mouth, and the radius is the mean, over the
      leaf's path points beyond the cut that have surface voxels, of their mean distance to those
      voxels plus half a voxel, the voxels and distances being those above; the tip is left out,
      since its voxels are the leaf's cap, which the stretch measures. If no such path point has
      surface voxels, all the leaf's path points are used (and the tip only when no path point
      has any).
    - bulge = (length + stretch) / radius; -1 if the leaf has no surface voxels.

    Returns a dictionary with ``bulge`` and its parts: ``corners`` (the corners used),
    ``cut_point``, ``cut_segment`` (the index of the segment of the centerline, counted from the
    parent node, that holds the cut point, or that ends nearest the line when the centerline does
    not cross it), ``crossed`` (whether it crosses), ``length``, ``stretch`` and ``radius``.
    """
    ndim = len(graph.nodes[tip]["center"])
    if ndim != 2:
        raise ValueError("the cut bulge size is defined in 2D only")
    data = graph.edges[parent, tip, key]
    path = np.asarray(data["skeleton_path"], float).reshape(-1, 2)
    if tip < parent:            # paths are stored from the node of smaller index
        path = path[::-1]
    tip_center = np.asarray(graph.nodes[tip]["center"], float)
    parent_center = np.asarray(graph.nodes[parent]["center"], float)
    polyline = smooth_path(np.vstack([parent_center[None], path, tip_center[None]]), LENGTH_SIGMA)
    result = {"corners": np.zeros((0, 2)), "cut_point": parent_center, "cut_segment": 0, "length": 0.0,
              "stretch": 0.0, "radius": np.nan, "bulge": -1.0, "crossed": False}

    edge = (min(parent, tip), max(parent, tip), key)
    leaf_id = maps.id_of_edge.get(edge)
    if leaf_id is None or maps.boxes[leaf_id - 1] is None:
        return result
    box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in maps.boxes[leaf_id - 1])
    offset = np.array([s.start for s in box])
    ids = maps.edge_image[box]
    leaf = ids == leaf_id
    other = (ids != 0) & ~leaf
    touches = ndi.binary_dilation(other, np.ones((3, 3), bool)) & leaf
    image_side = np.zeros(maps.label.shape, bool)
    image_side[[0, -1], :] = image_side[:, [0, -1]] = True
    at_surface = (maps.surface | image_side)[box]
    corner_voxels = touches & at_surface
    groups, n_groups = ndi.label(corner_voxels, np.ones((3, 3), int))
    corners = np.array(ndi.center_of_mass(corner_voxels, groups, range(1, n_groups + 1))).reshape(-1, 2) + offset

    # one corner per side of the leaf, the one nearest the parent node
    chosen = {}
    if len(corners):
        nearest = cKDTree(polyline).query(corners)[1]
        for corner, index in zip(corners, nearest):
            tangent = polyline[min(index + 1, len(polyline) - 1)] - polyline[max(index - 1, 0)]
            offset_vector = corner - polyline[index]
            side = np.sign(tangent[0] * offset_vector[1] - tangent[1] * offset_vector[0])
            side = side if side != 0 else 1.0
            if side not in chosen or (np.linalg.norm(corner - parent_center)
                                      < np.linalg.norm(chosen[side] - parent_center)):
                chosen[side] = corner
    corners = np.array(list(chosen.values())).reshape(-1, 2)
    result["corners"] = corners

    surface_voxels = np.argwhere(leaf & maps.surface[box]) + offset
    points = np.vstack([path, tip_center[None]])
    crossing = _first_crossing(polyline, corners[0], corners[1]) if len(corners) == 2 else None
    result["crossed"] = crossing is not None
    if len(corners) == 2 and crossing is None:
        # the centerline does not cross the cut line: the bulge is measured from the line itself
        direction = (corners[1] - corners[0]) / np.linalg.norm(corners[1] - corners[0])
        normal = np.array([-direction[1], direction[0]])
        # the junction's side of the line is where the other edges' voxels next to the leaf lie
        neighbors = np.argwhere(ndi.binary_dilation(leaf, np.ones((3, 3), bool)) & other) + offset
        junction_side = np.sign(np.mean((neighbors - corners[0]) @ normal)) if len(neighbors) else 0.0
        if junction_side == 0:
            junction_side = -np.sign((tip_center - corners[0]) @ normal) or 1.0
        nearest_vertex = int(np.argmin(_distance_to_segment(polyline, corners[0], corners[1])))
        segment = min(nearest_vertex, len(polyline) - 2)
        fraction = 1.0 if nearest_vertex == len(polyline) - 1 else 0.0
        vertex = polyline[nearest_vertex]
        along = np.clip((vertex - corners[0]) @ direction, 0, np.linalg.norm(corners[1] - corners[0]))
        result.update(cut_point=corners[0] + along * direction, cut_segment=segment, length=0.0)
        # the leaf's surface voxels on the bulge's side, and their distance from the line inside
        # the leaf's voxels
        on_bulge_side = ((surface_voxels - corners[0]) @ normal) * -junction_side > 0
        from_line = _distance_from_line(leaf, corners - offset)[tuple((surface_voxels[on_bulge_side] - offset).T)]
        from_line = from_line[np.isfinite(from_line)]
        stretch = float(from_line.max()) + HALF_VOXEL if len(from_line) else 0.0
        bulge_side_points = ((points - corners[0]) @ normal) * -junction_side > 0
    else:
        # the cut: segment index and fraction along it on the polyline
        if len(corners) == 2:
            segment, fraction = crossing
        elif len(corners) == 1:
            nearest_vertex = int(np.argmin(np.linalg.norm(polyline - corners[0], axis=1)))
            segment = min(nearest_vertex, len(polyline) - 2)
            fraction = 1.0 if nearest_vertex == len(polyline) - 1 else 0.0
        else:
            segment, fraction = 0, 0.0
        cut_point = polyline[segment] + fraction * (polyline[segment + 1] - polyline[segment])
        steps = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
        length = float(np.linalg.norm(polyline[segment + 1] - cut_point) + steps[segment + 1:].sum())
        result.update(cut_point=cut_point, cut_segment=segment, length=length)
        stretch = None
        # path points beyond the cut: path index i is polyline index i + 1, beyond when i + 1 >
        # segment
        bulge_side_points = np.arange(1, len(points) + 1) > segment

    # the leaf's surface voxels given to the nearest leaf point (path points and tip)
    if not len(surface_voxels):
        return result
    sources = np.round(points).astype(int) - offset
    distance_image, source_image = _nearest_inside(leaf | _point_mask(sources, leaf.shape), sources)
    local = surface_voxels - offset
    distance = distance_image[tuple(local.T)]
    point = source_image[tuple(local.T)]
    reached = point >= 0
    if not reached.any():
        return result
    distance, point = distance[reached] + HALF_VOXEL, point[reached]
    if stretch is None:
        at_tip = point == len(points) - 1
        if not at_tip.any():
            stretch = 0.0
        elif len(corners) == 2:
            # the top of the bulge: of the tip's surface voxels on the tip's side of the cut line
            # and no farther from the tip than from the line (so beyond the tip, not beside the
            # bulge's mouth), those farthest from the line (inside the leaf's voxels), and of
            # these the one nearest the tip
            direction = (corners[1] - corners[0]) / np.linalg.norm(corners[1] - corners[0])
            normal = np.array([-direction[1], direction[0]])
            tip_side = np.sign((tip_center - corners[0]) @ normal) or 1.0
            candidates = surface_voxels[reached][at_tip]
            on_tip_side = ((candidates - corners[0]) @ normal) * tip_side >= 0
            height = _distance_from_line(leaf, corners - offset)[tuple((candidates - offset).T)]
            to_tip = distance[at_tip] - HALF_VOXEL
            usable = on_tip_side & np.isfinite(height) & (to_tip <= height + 1e-9)
            if usable.any():
                top = usable & np.isclose(height, height[usable].max(), rtol=0, atol=1e-9)
                stretch = float(distance[at_tip][top].min())
            else:
                stretch = HALF_VOXEL
        else:
            stretch = float(distance[at_tip].max())
    count = np.bincount(point, minlength=len(points))
    mean = np.bincount(point, weights=distance, minlength=len(points)) / np.maximum(count, 1)
    # the tip is left out of the radius, since its voxels are the leaf's cap, measured by the
    # stretch
    valid = count > 0
    on_path = np.arange(len(points)) < len(points) - 1
    if len(corners) == 2:
        radius = float(np.linalg.norm(corners[1] - corners[0])) / 2 + HALF_VOXEL
    elif (valid & bulge_side_points & on_path).any():
        radius = float(mean[valid & bulge_side_points & on_path].mean())
    elif (valid & on_path).any():
        radius = float(mean[valid & on_path].mean())
    else:
        radius = float(mean[valid].mean())
    result.update(stretch=stretch, radius=radius, bulge=(result["length"] + stretch) / radius)
    return result


@dataclass(frozen=True)
class PruneBulges:
    """Removes the leaf branches that bulge only a little out of the label where they meet the
    other branches (2D only).

    A leaf is measured from its mouth, the line between the two corners where its part of the label
    meets the other branches' parts on the label's surface: its height is how far it reaches beyond
    that line, along its centerline and then on to the label's end, and its bulge size is that
    height in units of the half width of the mouth (``cut_bulge``). A leaf is removed when its bulge
    size is below ``min_bulge_size`` and its height is below ``min_salient_height`` times the
    typical vessel radius of the label (``typical_radius``): a short and wide bump on a vessel's
    side goes, while a long or narrow branch stays, and so does a wide one that is tall compared
    with the vessels of the image, a salient feature of the label. ``min_salient_height`` None
    removes every leaf below ``min_bulge_size``. The measures are taken again on every call, from
    the current graph.

    In each call, at every node of degree three or more, the leaves to remove are removed, except
    those that reach a side of the image and point to it (``border.is_border_leaf``, as in
    ``PruneSpurs``). A node keeps at least two edges: the leaves with the largest bulge size are
    spared for that, as in Voreen. Nodes left with two edges are then merged.
    """

    min_bulge_size: float = MIN_BULGE_SIZE
    min_salient_height: float | None = MIN_SALIENT_HEIGHT
    name: str = field(default="PruneBulges", init=False, repr=False)
    supported_ndims: tuple = field(default=(2,), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        measured = {}

        def run():
            report = []
            changed, removed = _prune_bulges(graph, context.label, context.radius_map,
                                             self.min_bulge_size, self.min_salient_height,
                                             context.keep_rings, report, context.elongation)
            context.removed_paths.extend(removed)
            for parent, tip, value in report:
                measured[(tip,)] = measured[_pair(parent, tip)] = (value, self.min_bulge_size)
            return changed
        return _run_and_record(self.name, graph, run, "remove_leaf", "remove_edge", "remove_leaf",
                               measured, unmeasured=("merge_degree_two", "merge_edge"))


def _prune_bulges(graph: nx.MultiGraph, label: np.ndarray, radius_map: np.ndarray,
                  min_bulge_size: float, min_salient_height: float | None,
                  keep_rings: bool = True, report: list | None = None,
                  elongation: float = 1.0) -> tuple[bool, list[np.ndarray]]:
    """One round of ``PruneBulges`` on the graph, in place: whether anything was removed, and the
    paths of the removed leaves outside the junctions. ``report`` receives (parent, tip, bulge
    size) for every removed leaf."""
    maps = LeafMaps(graph, label)
    salient_height = (min_salient_height * typical_radius(label)
                      if min_salient_height is not None else np.inf)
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
            parts = cut_bulge(graph, tip, node, key, maps)
            if parts["length"] + parts["stretch"] >= salient_height:
                continue
            if parts["bulge"] < min_bulge_size:
                candidates.append((parts["bulge"], tip, u, v, key))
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
