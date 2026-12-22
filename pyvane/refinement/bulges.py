"""The refinement step ``PruneBulges``, which removes the leaf branches that bulge only a little
out of the label where they meet the other branches, and records the bulges as spurious label
voxels (2D only).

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
# branches, most of them just below the height, and kept 2 of 18 spurs. A leaf with one corner,
# whose mouth is too narrow to measure, is judged by its length against the same height.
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


FULL_NEIGHBORHOOD = np.ones((3, 3), bool)

# How far from a wall's line or segment a voxel's center may lie to be part of the wall: half a
# diagonal, so that no path through full neighbors crosses the wall. A voxel exactly half a
# diagonal away is part of it; the small excess keeps float rounding, which depends on where the
# coordinates start, from deciding those ties.
WALL_HALF_WIDTH = np.sqrt(2) / 2 + 1e-9


def leaf_outline(leaf: np.ndarray, other: np.ndarray, at_surface: np.ndarray,
                 tip_center: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    """The structure of a leaf's outline, its corners and its main run (2D).

    The leaf's surface voxels (``at_surface``, the label's surface and the image's sides) that touch
    a voxel of another edge's region (``other``, full neighborhood) are the candidate corner
    voxels; they form corner groups by full connectivity. The other surface voxels are the leaf's
    free surface, the part of its outline that faces the background, split into runs by full
    connectivity. The main run is the largest run; of runs of the same size, the one with a voxel
    nearest the tip's center. The corner groups that the main run touches (full neighborhood) are
    the ends of the leaf's outline, and in each of them the corner is the voxel nearest the main
    run, where the outline leaves the other regions; the group's other voxels can run far along
    the label's surface between the leaf and another region. Groups the main run does not touch,
    and the other runs, belong to nothing that sticks out of the label.

    The structure is "two corners", "one corner" (the two ends of the outline meet in one group, at
    a mouth too narrow to measure), "no corner" (the main run touches no group) or "no free
    surface" (the leaf's region lies inside the label). A main run that touches three groups or
    more has not been seen on real labels and raises an error.

    Args:
        leaf: The mask of the leaf's region in the label map.
        other: The mask of the other edges' regions.
        at_surface: The mask of the label's surface voxels and the voxels on the image's sides.
        tip_center: The tip's center, in the coordinates of the masks.

    Returns:
        The structure, the corners (an (n, 2) array of voxel coordinates, n = 2, 1 or 0) and the
        mask of the main run.
    """
    corner_voxels = ndi.binary_dilation(other, FULL_NEIGHBORHOOD) & leaf & at_surface
    free_surface = leaf & at_surface & ~corner_voxels
    runs, n_runs = ndi.label(free_surface, FULL_NEIGHBORHOOD)
    if not n_runs:
        return "no free surface", np.zeros((0, 2)), free_surface
    sizes = np.bincount(runs.ravel())[1:]
    largest = np.flatnonzero(sizes == sizes.max()) + 1
    to_tip = [np.linalg.norm(np.argwhere(runs == run) - tip_center, axis=1).min() for run in largest]
    main_run = runs == largest[int(np.argmin(to_tip))]
    groups, _ = ndi.label(corner_voxels, FULL_NEIGHBORHOOD)
    attached = sorted(set(np.unique(groups[ndi.binary_dilation(main_run, FULL_NEIGHBORHOOD)
                                           & corner_voxels]).tolist()) - {0})
    if len(attached) > 2:
        raise ValueError(f"the main run of a leaf's outline touches {len(attached)} corner groups")
    toward_run = cKDTree(np.argwhere(main_run))
    corners = []
    for group in attached:
        voxels = np.argwhere(groups == group)
        corners.append(voxels[int(np.argmin(toward_run.query(voxels)[0]))])
    structure = ("no corner", "one corner", "two corners")[len(attached)]
    return structure, np.array(corners, float).reshape(-1, 2), main_run


# The structures of a leaf's outline with nothing sticking out of the label (``leaf_outline``)
STUBS = ("no free surface", "no corner")


def _beyond_wall(leaf: np.ndarray, other: np.ndarray, wall: np.ndarray, main_run: np.ndarray,
                 path_voxels: np.ndarray) -> np.ndarray:
    """The leaf's voxels that a wall across it separates from the other branches (2D), the main run
    of the outline included, in the pieces the leaf's path goes into.

    The wall's voxels stay in the label, as the outline's new stretch. The leaf's other voxels form
    pieces (full neighborhood). The pieces that touch another edge's region (``other``, full
    neighborhood) away from the wall are on the parent's side, where the leaf meets the other
    branches; the other regions' voxels next to the wall are left out, since those at a corner
    also touch the voxels beside the corner beyond the wall. The result is made of the pieces that
    hold voxels of the main run and are not on the parent's side; the main run can go on past a
    corner, on the parent's side. A branch that winds back over the wall's line is taken whole,
    and nothing is taken when the part beyond the wall touches another branch, as the rim of a
    hole in the label does.

    When the leaf's path (``path_voxels``, its skeleton voxels and its tip) goes into some of these
    pieces, only those are taken: the others are features of the outline beside the leaf, such as
    strips of the label along the wall or another protrusion, that the leaf does not explain. When
    it goes into none, as when the skeleton ends short of the wall, all are taken: the leaf is
    there because the label bulges out beyond the wall, and no piece is more the leaf's than another.
    """
    pieces, _ = ndi.label(leaf & ~wall, FULL_NEIGHBORHOOD)
    away_from_wall = other & ~ndi.binary_dilation(wall, FULL_NEIGHBORHOOD)
    parent_side = set(np.unique(pieces[ndi.binary_dilation(away_from_wall, FULL_NEIGHBORHOOD)]).tolist())
    with_main_run = set(np.unique(pieces[main_run]).tolist())
    beyond = with_main_run - parent_side - {0}
    entered = beyond & set(np.unique(pieces[path_voxels]).tolist())
    return np.isin(pieces, list(entered or beyond))


def bulge_region(leaf: np.ndarray, other: np.ndarray, corners: np.ndarray, main_run: np.ndarray,
                 path_voxels: np.ndarray) -> np.ndarray:
    """The region of a leaf with two corners that lies beyond its mouth (2D): the leaf's voxels that
    the mouth, the segment between the corners, separates from the other branches
    (``_beyond_wall``).

    The wall is made of the voxels whose centers lie within half a diagonal of the segment,
    so a mouth along a staircase outline cuts nothing, and no path through full neighbors crosses
    it. Coordinates are those of the masks.
    """
    positions = np.indices(leaf.shape).transpose(1, 2, 0).reshape(-1, 2)
    wall = _distance_to_segment(positions, corners[0], corners[1]).reshape(leaf.shape) <= WALL_HALF_WIDTH
    return _beyond_wall(leaf, other, wall, main_run, path_voxels)


def corner_region(leaf: np.ndarray, other: np.ndarray, corner: np.ndarray, toward_tip: np.ndarray,
                  main_run: np.ndarray, path_voxels: np.ndarray) -> np.ndarray:
    """The region of a leaf with one corner that lies beyond the corner (2D): the leaf's voxels that
    a wall through the corner, across the leaf's centerline, separates from the other branches
    (``_beyond_wall``).

    The wall lies along the line through the corner perpendicular to ``toward_tip``, the
    centerline's direction at the cut point. Of the leaf's voxels whose centers lie within half a
    diagonal of the line, it is the piece (full neighborhood) that holds the corner: a band that
    narrow is connected along the line, so it crosses the leaf from the corner whatever the line's
    direction, even through a neck one voxel wide, and it ends where the leaf does. The leaf's
    voxels along the line elsewhere, such as across a hole in the label, are not part of it.
    Empty when ``toward_tip`` is zero. Coordinates are those of the masks.
    """
    length = np.linalg.norm(toward_tip)
    if length == 0:
        return np.zeros(leaf.shape, bool)
    across = (np.indices(leaf.shape).transpose(1, 2, 0) - corner) @ (toward_tip / length)
    band, _ = ndi.label(leaf & (np.abs(across) <= WALL_HALF_WIDTH), FULL_NEIGHBORHOOD)
    wall = band == band[tuple(np.round(corner).astype(int))]
    return _beyond_wall(leaf, other, wall, main_run, path_voxels)


def _point_mask(voxels: np.ndarray, shape) -> np.ndarray:
    """The mask of the given voxels that lie inside an image of ``shape``."""
    mask = np.zeros(shape, bool)
    inside = np.all((voxels >= 0) & (voxels < np.array(shape)), axis=1)
    mask[tuple(voxels[inside].T)] = True
    return mask


def cut_bulge(graph: nx.MultiGraph, tip, parent, key, maps: LeafMaps) -> dict:
    """The bulge size of the leaf from ``parent`` to ``tip``, with the leaf cut at the mouth of the
    bulge (2D only), and its parts.

    - Corners and structure: those of the leaf's outline (``leaf_outline``), its region being the
      leaf's voxels in the label map and the other regions those of every other edge of the graph
      (taking only the edges at ``parent`` loses the corners of about a fifth of the leaves, where
      the label map gives the leaf's surroundings to a neighboring vessel). A leaf with no free
      surface or no corner is a stub: nothing of it sticks out of the label, and nothing more is
      measured.
    - Cut point: with two corners, the first point where the leaf's centerline, from the parent
      node to the tip, crosses the line through the two corners. With one corner, the centerline
      point nearest it.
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
    - cut: the label voxels that are spurious when the leaf is removed. With two corners, the region
      beyond the mouth (``bulge_region``); with one corner, the region beyond a wall through the
      corner across the centerline at the cut point (``corner_region``); of the region's pieces,
      those the leaf's path goes into, or all if it goes into none; none for a stub, which does
      not stick out.

    Returns a dictionary with ``bulge`` and its parts: ``structure`` (``leaf_outline``),
    ``corners`` (the corners used), ``cut_point``, ``cut_segment`` (the index of the segment of the
    centerline, counted from the parent node, that holds the cut point, or that ends nearest the
    line when the centerline does not cross it), ``crossed`` (whether it crosses), ``length``,
    ``stretch``, ``radius`` and ``cut`` (an (n, 2) array of voxel coordinates).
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
    result = {"structure": "no free surface", "corners": np.zeros((0, 2)), "cut_point": parent_center,
              "cut_segment": 0, "length": 0.0, "stretch": 0.0, "radius": np.nan, "bulge": -1.0,
              "crossed": False, "cut": np.zeros((0, 2), int)}

    edge = (min(parent, tip), max(parent, tip), key)
    leaf_id = maps.id_of_edge.get(edge)
    if leaf_id is None or maps.boxes[leaf_id - 1] is None:
        return result
    box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in maps.boxes[leaf_id - 1])
    offset = np.array([s.start for s in box])
    ids = maps.edge_image[box]
    leaf = ids == leaf_id
    other = (ids != 0) & ~leaf
    image_side = np.zeros(maps.label.shape, bool)
    image_side[[0, -1], :] = image_side[:, [0, -1]] = True
    at_surface = (maps.surface | image_side)[box]
    structure, corners, main_run = leaf_outline(leaf, other, at_surface, tip_center - offset)
    corners = corners + offset
    result.update(structure=structure, corners=corners)
    if structure in STUBS:
        return result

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
        else:
            nearest_vertex = int(np.argmin(np.linalg.norm(polyline - corners[0], axis=1)))
            segment = min(nearest_vertex, len(polyline) - 2)
            fraction = 1.0 if nearest_vertex == len(polyline) - 1 else 0.0
        cut_point = polyline[segment] + fraction * (polyline[segment + 1] - polyline[segment])
        steps = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
        length = float(np.linalg.norm(polyline[segment + 1] - cut_point) + steps[segment + 1:].sum())
        result.update(cut_point=cut_point, cut_segment=segment, length=length)
        stretch = None
        # path points beyond the cut: path index i is polyline index i + 1, beyond when i + 1 >
        # segment
        bulge_side_points = np.arange(1, len(points) + 1) > segment

    path_voxels = _point_mask(np.round(points).astype(int) - offset, leaf.shape)
    if len(corners) == 2:
        cut = bulge_region(leaf, other, corners - offset, main_run, path_voxels)
    else:
        # the centerline's direction at the cut point, a vertex: between its neighbors
        toward_tip = polyline[min(nearest_vertex + 1, len(polyline) - 1)] - polyline[max(nearest_vertex - 1, 0)]
        cut = corner_region(leaf, other, corners[0] - offset, toward_tip, main_run, path_voxels)
    result["cut"] = np.argwhere(cut) + offset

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
    other branches, and records the bulge as spurious label voxels (2D only).

    A leaf is judged by the outline of its part of the label (``leaf_outline``):

    - With two corners, it is measured from its mouth, the line between the corners: its height
      is how far it reaches beyond that line, along its centerline and then on to the label's end,
      and its bulge size is that height in units of the half width of the mouth (``cut_bulge``).
      It is removed when its bulge size is below ``min_bulge_size`` and its height is below
      ``min_salient_height`` times the typical vessel radius of the label (``typical_radius``): a
      short and wide bump on a vessel's side goes, while a long or narrow branch stays, and so does
      a wide one that is tall compared with the vessels of the image, a salient feature of the
      label. The region beyond the mouth is the leaf's spurious part (``bulge_region``).
    - With one corner, the mouth is too narrow to measure, and the leaf is judged by its length
      from the cut point, the centerline point nearest the corner: it is removed when that length
      is below the same salient height. Its spurious part is its region beyond a wall through
      the corner across the centerline (``corner_region``).
    - With no free surface or no corner, nothing of the leaf sticks out of the label: it is a stub,
      and it is removed whatever its length, with no spurious part.

    The spurious parts are added to ``Context.removed_voxels``, and each leaf's part to the
    ``remove_leaf`` decision of its tip (``Decision.removed_voxels``); the label is not changed, so
    the later rounds judge the leaves on the label as given.

    ``min_salient_height`` None judges the leaves with two corners by their bulge size alone and
    removes every leaf with one corner. The measures are taken again on every call, from the
    current graph.

    In each call, at every node of degree three or more, the leaves to remove are removed, except
    those that reach a side of the image and point to it (``border.is_border_leaf``, as in
    ``PruneSpurs``). A node keeps at least two edges: the leaves whose measure comes nearest the
    value that would keep them (the measure divided by its threshold) are spared for that, as in
    Voreen. Nodes left with two edges are then merged. Each removed leaf's decision records its
    measure and threshold: the bulge size and ``min_bulge_size`` with two corners, the length and
    the salient height with one corner, 0 and the salient height for a stub.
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
            changed, removed, cut = _prune_bulges(graph, context.label, context.radius_map,
                                                  self.min_bulge_size, self.min_salient_height,
                                                  context.keep_rings, report, context.elongation)
            context.removed_paths.extend(removed)
            context.removed_voxels |= cut
            # the voxels go with the removal of the tip, recorded even when the parent is merged
            for parent, tip, value, threshold, voxels in report:
                measured[(tip,)] = (value, threshold, voxels)
                measured[_pair(parent, tip)] = (value, threshold)
            return changed
        return _run_and_record(self.name, graph, run, "remove_leaf", "remove_edge", "remove_leaf",
                               measured, unmeasured=("merge_degree_two", "merge_edge"))


def _judge_leaf(parts: dict, min_bulge_size: float, salient_height: float) -> tuple[bool, float, float]:
    """Whether ``PruneBulges`` removes a leaf measured by ``cut_bulge``, with the measure it was
    judged by and that measure's threshold."""
    if parts["structure"] in STUBS:
        return True, 0.0, salient_height
    if parts["structure"] == "one corner":
        return parts["length"] < salient_height, parts["length"], salient_height
    if parts["length"] + parts["stretch"] >= salient_height:
        return False, parts["bulge"], min_bulge_size
    return parts["bulge"] < min_bulge_size, parts["bulge"], min_bulge_size


def _prune_bulges(graph: nx.MultiGraph, label: np.ndarray, radius_map: np.ndarray,
                  min_bulge_size: float, min_salient_height: float | None,
                  keep_rings: bool = True, report: list | None = None,
                  elongation: float = 1.0) -> tuple[bool, list[np.ndarray], np.ndarray]:
    """One round of ``PruneBulges`` on the graph, in place: whether anything was removed, the
    paths of the removed leaves outside the junctions, and the mask of their spurious label voxels.
    ``report`` receives (parent, tip, measure, threshold, spurious voxels) for every removed leaf."""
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
        candidates = []          # (measure over threshold, measure, threshold, cut, tip, u, v, key)
        for u, v, key, data in incident:
            tip = v if u == node else u
            if tip == node or graph.degree(tip) != 1:
                continue
            if is_border_leaf(graph, tip, node, data, radius_map):
                continue
            parts = cut_bulge(graph, tip, node, key, maps)
            removed, value, threshold = _judge_leaf(parts, min_bulge_size, salient_height)
            if removed:
                nearness = value / threshold if np.isfinite(threshold) else 0.0
                candidates.append((nearness, value, threshold, parts["cut"], tip, u, v, key))
        n_kept = degree - len(candidates)
        candidates.sort(key=lambda candidate: -candidate[0])
        to_delete += candidates[max(0, 2 - n_kept):]
    removed_paths = []
    cut = np.zeros(label.shape, bool)
    for _, value, threshold, voxels, tip, u, v, key in to_delete:
        if not graph.has_edge(u, v, key):
            continue
        parent = u if tip == v else v
        if report is not None:
            report.append((parent, tip, value, threshold, np.asarray(voxels, int).reshape(-1, 2)))
        removed = removed_path(graph, u, v, key, radius_map, elongation)
        if len(removed):
            removed_paths.append(removed)
        cut[tuple(np.asarray(voxels, int).reshape(-1, 2).T)] = True
        graph.remove_edge(u, v, key)
        if graph.degree(tip) == 0:
            graph.remove_node(tip)
    if to_delete:
        merge_degree_two_nodes(graph, keep_rings=keep_rings)
    return bool(to_delete), removed_paths, cut
