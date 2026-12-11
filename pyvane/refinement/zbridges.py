"""Vertical bridges between vessels stacked in Z (3D).

In axially blurred stacks, two vessels at different depths whose blurred profiles overlap are
joined in the label by the halo between them, and the skeleton joins them by a short edge that
runs mostly along Z. The image contrast along such an edge dips between the two vessels; along a
real vessel diving in Z it does not. ``_dipped_z_bridges`` finds them (vasynth R1, dip variant,
logs E029, E030;
moved into pyvane in E051):

- a **candidate** is an edge between two junctions (degree >= 3) whose node centers are farther
  apart along Z than in XY (in um);
- its **relative dip** is the deepest valley of the contrast along the edge (node center, path,
  node center) between two higher values, over the smaller of the two maxima framing it
  (``dip_depth``);
- a candidate is cut when its relative dip is at least ``dip``.

The contrast is the one the segmentation thresholds (``segmentation.local_contrast``, sharpened
with ``segmentation.sharpen_axially`` when the label was), on the label's grid. A ratio of contrasts does not depend on the modality's intensities.
"""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy import ndimage as ndi

from pyvane.graph.paths import oriented_points
from pyvane.refinement.base import _pair, _recorded, removed_path


def dip_depth(profile: np.ndarray) -> tuple[float, float]:
    """(dip, relative dip) of a profile: the deepest valley between two maxima, i.e. the
    largest, over interior points, of min(highest value before it, highest value after it)
    minus the value there (0 with a single maximum), and that dip over the smaller of the two
    maxima framing it."""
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
    """Edges between two junctions (degree >= 3) whose node centers are farther apart along Z
    than in XY, in um: (u, v, key) per edge."""
    spacing = np.asarray(spacing, float)
    edges = []
    for u, v, key, data in graph.edges(keys=True, data=True):
        if u == v or graph.degree(u) < 3 or graph.degree(v) < 3 or not len(data.get("path", [])):
            continue
        step = (np.asarray(graph.nodes[v]["center"], float) - graph.nodes[u]["center"]) * spacing
        if abs(step[0]) > np.linalg.norm(step[1:]):
            edges.append((u, v, key))
    return edges


def _dipped_z_bridges(graph: nx.MultiGraph, contrast: np.ndarray, spacing,
                     dip: float) -> list[tuple]:
    """The candidates (module docstring) whose relative dip is at least ``dip``: (u, v, key,
    relative dip) per edge."""
    cut = []
    for u, v, key in steep_interior_edges(graph, spacing):
        points = oriented_points(graph, u, v, key, u)
        profile = ndi.map_coordinates(contrast, points.T, order=1, mode="nearest")
        relative_dip = dip_depth(profile)[1]
        if relative_dip >= dip:
            cut.append((u, v, key, relative_dip))
    return cut


@dataclass(frozen=True)
class CutDippedZBridges:
    """3D only, needs the image contrast. Cuts the edges between two junctions that run mostly
    along Z and along which the contrast dips by at least ``dip`` of the smaller of the two
    maxima framing the dip (``_dipped_z_bridges``, vasynth R1, E030): the halo
    between two vessels stacked in Z. Runs once, on the first pass. An option for dense
    stacks: ``ref.default(3).insert(ref.CutDippedZBridges(), before="RemoveContacts")``.
    Lower ``dip``: more bridges cut, more pieces split."""

    dip: float = 0.5
    name: str = field(default="CutDippedZBridges", init=False, repr=False)
    ndims: tuple = field(default=(3,), init=False, repr=False)

    def prepare(self, graph, ctx):
        if ctx.contrast is None:
            raise ValueError("CutDippedZBridges needs the image contrast (Refiner.run(..., contrast=...))")
        if np.shape(ctx.contrast) != np.shape(ctx.label):
            raise ValueError("the contrast must have the label's shape")

    def __call__(self, graph, ctx):
        done = ("zbridges_done", id(self))
        if ctx.extras.get(done):
            return []
        ctx.extras[done] = True
        measured = {}

        def run():
            cut = _dipped_z_bridges(graph, ctx.contrast, ctx.spacing, self.dip)
            for u, v, key, relative_dip in cut:
                removed = removed_path(graph, u, v, key, ctx.edt_bg)
                if len(removed):
                    ctx.removed_paths.append(removed)
                graph.remove_edge(u, v, key)
                measured[_pair(u, v)] = (relative_dip, self.dip)
            return bool(cut)
        return _recorded(self.name, graph, run, "remove_node", "cut_z_bridge", measured)
