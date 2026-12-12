"""The refinement step ``CutDippedZBridges``, for 3D stacks."""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy import ndimage as ndi

from pyvane.graph.paths import oriented_points
from pyvane.refinement.base import _pair, _run_and_record, removed_path


def dip_depth(profile: np.ndarray) -> tuple[float, float]:
    """The deepest valley of a profile between two higher values, as (dip, relative dip).

    The dip is the largest, over the interior points, of the smaller of the highest value before the
    point and the highest value after it, minus the value at the point; it is 0 for a profile with a
    single maximum. The relative dip is the dip divided by the smaller of the two maxima around the
    valley.
    """
    p = np.asarray(profile, float)
    if len(p) < 3:
        return 0.0, 0.0
    before = np.maximum.accumulate(p)[:-2]
    after = np.maximum.accumulate(p[::-1])[::-1][2:]
    frame = np.minimum(before, after)
    i = int(np.argmax(frame - p[1:-1]))
    dip = float(max(0.0, frame[i] - p[1:-1][i]))
    return dip, (float(dip / frame[i]) if dip > 0 and frame[i] > 0 else 0.0)


def steep_interior_edges(graph: nx.MultiGraph, spacing) -> list[tuple]:
    """The edges between two junctions whose centers are farther apart along z than within the
    plane, in micrometres, as (u, v, key).
    """
    spacing = np.asarray(spacing, float)
    edges = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        between_junctions = u != v and graph.degree(u) >= 3 and graph.degree(v) >= 3
        if not between_junctions or not len(data.get("skeleton_path", [])):
            continue
        step = (np.asarray(graph.nodes[v]["center"], float) - graph.nodes[u]["center"]) * spacing
        if abs(step[0]) > np.linalg.norm(step[1:]):
            edges.append((u, v, key))
    return edges


def _dipped_z_bridges(graph: nx.MultiGraph, contrast: np.ndarray, spacing,
                     min_dip: float) -> list[tuple]:
    """The candidate edges whose relative dip is at least ``min_dip``, as (u, v, key, relative
    dip); the method of ``CutDippedZBridges``.
    """
    cut = []
    for u, v, key in steep_interior_edges(graph, spacing):
        points = oriented_points(graph, u, v, key, u)
        profile = ndi.map_coordinates(contrast, points.T, order=1, mode="nearest")
        relative_dip = dip_depth(profile)[1]
        if relative_dip >= min_dip:
            cut.append((u, v, key, relative_dip))
    return cut


@dataclass(frozen=True)
class CutDippedZBridges:
    """Cuts the edges that join two vessels stacked along z through the blur between them.

    In a 3D stack blurred along z, two vessels at different depths whose blurred images overlap are
    joined in the label by the haze between them, and the skeleton joins them by a short edge that
    runs mostly along z. The image contrast dips along such an edge, between the two vessels, while
    it does not along a real vessel that dives in z. A *candidate* is an edge between two junctions
    whose centers are farther apart along z than within the plane, in micrometres. Its *relative
    dip* is the depth of the deepest valley of the contrast along the edge, from one center along
    the path to the other, divided by the smaller of the two maxima around the valley
    (``dip_depth``). A candidate is cut when its relative dip is at least ``min_dip``. Being a ratio
    of contrasts, the dip does not depend on the brightness of the image. The step runs once, on the
    first pass, and needs the contrast the label was thresholded on, on the label's grid
    (``segmentation.local_contrast``, sharpened with ``segmentation.sharpen_axially`` when the label
    was), given to ``Refiner.run``.

    It is not in the default refiner. On synthetic dense stacks it removed many false junctions and
    loops (vasynth logs E030 and E051), but on a real dense stack some cuts split real vessels whose
    brightness varies along them, so its cuts should be checked on the data. A lower ``min_dip``
    cuts more bridges and splits more vessels.
    """

    min_dip: float = 0.5
    name: str = field(default="CutDippedZBridges", init=False, repr=False)
    supported_ndims: tuple = field(default=(3,), init=False, repr=False)

    def prepare(self, graph, context):
        if context.contrast is None:
            raise ValueError("CutDippedZBridges needs the image contrast (Refiner.run(..., contrast=...))")
        if np.shape(context.contrast) != np.shape(context.label):
            raise ValueError("the contrast must have the label's shape")

    def __call__(self, graph, context):
        done = ("zbridges_done", id(self))
        if context.extras.get(done):
            return []
        context.extras[done] = True
        measured = {}

        def run():
            cut = _dipped_z_bridges(graph, context.contrast, context.spacing, self.min_dip)
            for u, v, key, relative_dip in cut:
                removed = removed_path(graph, u, v, key, context.radius_map, context.elongation)
                if len(removed):
                    context.removed_paths.append(removed)
                graph.remove_edge(u, v, key)
                measured[_pair(u, v)] = (relative_dip, self.min_dip)
            return bool(cut)
        return _run_and_record(self.name, graph, run, "remove_isolated_node", "cut_z_bridge",
                               "cut_z_bridge", measured)
