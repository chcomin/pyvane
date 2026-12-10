"""Graph refinement as an ordered list of steps (docs/interface_design.md, section 5.4).

A **step** is one heuristic with at most one knob. A ``Refiner`` runs its ``steps`` in order,
repeating the whole list until a pass changes nothing (as ``refine_graph`` does), then runs its
``then`` steps once, in order. To turn a step off, leave it out of the list; the order of the
list is the order of the steps.

Each step declares the dimensions it works in (``ndims``). ``Refiner.run`` raises before the
first pass if a step does not fit the data, instead of skipping it silently.

Every change a step makes is returned as a ``Decision``: the step, the action, the nodes
involved, where (a node center or a removed path), and the value the step measured with the
threshold it compared it with, in the same units:

- ``PruneSpurs``: the leaf's reach out of its parent, in parent radii, against ``reach``;
- ``RemoveContacts``: the bridge's smallest radius over the smaller junction radius, against
  0.7 (its exposed length must also be under one junction radius);
- ``CollapseJunctions``: the bridge's length over the sum of the two junction radii, against
  ``reach`` (lengths along z as set by ``Refiner.z_lengths``, also in ``RemoveContacts``);
- ``MergeTunnels``: the largest distance between the two paths, in local label widths,
  against ``width``;
- ``BridgeGaps``: the gap in radii of the larger tip, against ``max_gap``;
  ``SplitCrossings``: the larger bend of the two lines, in degrees, against ``bend``;
- ``CutDippedZBridges``: the relative dip of the contrast along the edge, against ``dip``.

The changes a step makes as a consequence of its decisions get their own action and NaN:
``PruneSpurs`` merges the node a removed leaf leaves with two edges ("merge_degree_two",
"merge_edge"), and ``CollapseJunctions`` moves the edges of the merged junction onto the
kept one ("move_edge"). The decisions of ``MergeDegreeTwo``, ``PlaceLeafTips`` and
``MarkBorder`` have no measure (NaN).

Usage::

    from pyvane import refine as ref
    graph = pyvane.graph.build(skeleton)
    result = ref.default(ndim=3).run(graph, label, spacing=(dz, dy, dx))
    result.graph, result.decisions

    ref.default(ndim=3).replace(ref.PruneSpurs(reach=3))
    ref.default(ndim=3).without(ref.MergeTunnels)
    ref.default(ndim=3).insert(ref.CutDippedZBridges(), before="RemoveContacts")   # dense stacks;
    # needs run(..., contrast=...), which pyvane.extract passes
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace as dc_replace
from typing import Callable, Protocol, runtime_checkable

import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt

from pyvane.graph.border import mark_border
from pyvane.graph.creation import assign_node_radii_and_outer_props
from pyvane.graph.label_geometry import label_elongation, vessel_radius_map
from pyvane.graph.refinement import (
    JUNCTION_REACH,
    SPUR_REACH,
    TUNNEL_WIDTH,
    _extract_trash_path,
    collapse_internal_bridges,
    merge_tunnels,
    remove_degree_two_nodes,
    remove_false_anastomoses,
)
from pyvane.volume import as_volume

__all__ = [
    "Decision", "Context", "Step", "Refiner", "RefineResult", "default", "from_knobs", "from_dict",
    "STEPS",
    "MergeDegreeTwo", "RemoveContacts", "PruneSpurs", "CollapseJunctions", "MergeTunnels",
    "PlaceLeafTips", "MarkBorder", "SplitCrossings", "BridgeGaps",
]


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
        self.trash_paths: list[np.ndarray] = []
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


# ----- decisions from the change of a graph ------------------------------------------------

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


# ----- the steps -----------------------------------------------------------------------------

@dataclass(frozen=True)
class MergeDegreeTwo:
    """Merges the two edges of every degree-2 node into one (``remove_degree_two_nodes``).
    Housekeeping, no knob."""

    name: str = field(default="MergeDegreeTwo", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        return _recorded(self.name, graph, lambda: remove_degree_two_nodes(graph, keep_rings=ctx.keep_rings),
                         "merge_degree_two", "merge_edge")


@dataclass(frozen=True)
class RemoveContacts:
    """Removes thin, short bridges between two vessels (contacts), with two fixed ratios
    (``remove_false_anastomoses``). No knob."""

    name: str = field(default="RemoveContacts", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        measured = {}

        def run():
            report = []
            changed, trash = remove_false_anastomoses(graph, ctx.edt_bg, ctx.radius_map, z_scale=ctx.z_scale,
                                                     report=report)
            ctx.trash_paths.extend(trash)
            measured.update({_pair(u, v): (value, threshold) for u, v, value, threshold in report})
            return changed
        return _recorded(self.name, graph, run, "remove_node", "remove_contact", measured)


@dataclass(frozen=True)
class CutDippedZBridges:
    """3D only, needs the image contrast. Cuts the edges between two junctions that run mostly
    along Z and along which the contrast dips by at least ``dip`` of the smaller of the two
    maxima framing the dip (``graph.zbridges.dipped_z_bridges``, vasynth R1, E030): the halo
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
        from pyvane.graph.zbridges import dipped_z_bridges
        done = ("zbridges_done", id(self))
        if ctx.extras.get(done):
            return []
        ctx.extras[done] = True
        measured = {}

        def run():
            cut = dipped_z_bridges(graph, ctx.contrast, ctx.spacing, self.dip)
            for u, v, key, relative_dip in cut:
                trash = _extract_trash_path(graph, u, v, key, ctx.edt_bg)
                if len(trash):
                    ctx.trash_paths.append(trash)
                graph.remove_edge(u, v, key)
                measured[_pair(u, v)] = (relative_dip, self.dip)
            return bool(cut)
        return _recorded(self.name, graph, run, "remove_node", "cut_z_bridge", measured)


@dataclass(frozen=True)
class PruneSpurs:
    """Removes leaf branches that reach less than ``reach`` parent radii out of their parent
    vessel in the image plane (``guided.prune_leaves``). In 3D, a leaf matched by a tip of the
    label's projection along z (pruned with the same reach) or ending on the top or bottom face
    is kept, and so is a leaf ending near the top or bottom face that reaches ``reach`` parent
    radii out of its parent along z (z over the label's elongation): a vessel leaving through
    that face. Higher ``reach``: fewer spurs, more short real branches lost."""

    reach: float = SPUR_REACH
    name: str = field(default="PruneSpurs", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        if ctx.ndim == 3:
            _guide(ctx, self.reach)

    def __call__(self, graph, ctx):
        from pyvane.graph.guided import prune_leaves
        guide = ctx.extras.get(("guide", self.reach)) if ctx.ndim == 3 else None

        measured = {}

        def run():
            report = []
            changed, trash = prune_leaves(graph, ctx.edt_bg, ctx.radius_map, guide, spur_reach=self.reach,
                                          keep_rings=ctx.keep_rings, report=report,
                                          z_scale=ctx.z_scale if ctx.ndim == 3 else 1.0)
            ctx.trash_paths.extend(trash)
            for parent, tip, value, threshold in report:
                measured[(tip,)] = measured[_pair(parent, tip)] = (value, threshold)
            return changed
        return _recorded(self.name, graph, run, "remove_leaf", "remove_edge", measured,
                         unmeasured=("merge_degree_two", "merge_edge"))


@dataclass(frozen=True)
class CollapseJunctions:
    """Merges two junctions joined by an edge shorter than ``reach`` times the sum of their
    radii (``collapse_internal_bridges``). Higher ``reach``: fewer junctions split in two, more
    close real junctions merged."""

    reach: float = JUNCTION_REACH
    name: str = field(default="CollapseJunctions", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        measured = {}

        def run():
            report = []
            changed = collapse_internal_bridges(graph, ctx.radius_map, self.reach, z_scale=ctx.z_scale,
                                                report=report)
            for kept, merged, value, threshold in report:
                measured[(merged,)] = measured[_pair(kept, merged)] = (value, threshold)
            return changed
        return _recorded(self.name, graph, run, "merge_junctions", "remove_edge", measured,
                         unmeasured=("merge_junctions", "move_edge"))


@dataclass(frozen=True)
class MergeTunnels:
    """Merges edges between the same nodes (or the two halves of a self-loop) that stay within
    ``width`` local label widths of each other: paths around a hole in the label
    (``merge_tunnels``). In 3D, distances along z are divided by the label's elongation
    (``Context.elongation``, measured on the graph before the first pass). Two paths with open
    background between them wider than 1.5 vessel radii are kept whatever the width
    (``refinement.HOLE_RADII``): two thin vessels, not a hole in one. Higher ``width``: fewer
    label holes, more tight real loops merged."""

    width: float = TUNNEL_WIDTH
    name: str = field(default="MergeTunnels", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        elongation = ctx.elongation
        measured = {}

        def run():
            report = []
            changed, trash = merge_tunnels(graph, ctx.edt_bg, ctx.radius_map, elongation, self.width,
                                           report=report)
            ctx.trash_paths.extend(trash)
            measured.update({_pair(u, v): (value, threshold) for u, v, value, threshold in report})
            return changed
        return _recorded(self.name, graph, run, "remove_node", "merge_tunnel", measured)


@dataclass(frozen=True)
class PlaceLeafTips:
    """3D only. Cuts the end of each leaf that climbs off the vessel axis along z on the end cap
    of a tall label, back to the axis depth, and moves the tip in XY to where the climb ended;
    then extends leaves matched by a tip of the label's projection in XY to that tip
    (``guided.place_leaf_tips``). The projection is pruned with ``guide_reach``; None
    uses the reach of the refiner's ``PruneSpurs`` step (pyvane's behaviour since 2.0)."""

    guide_reach: float | None = None
    name: str = field(default="PlaceLeafTips", init=False, repr=False)
    ndims: tuple = field(default=(3,), init=False, repr=False)

    def prepare(self, graph, ctx):
        reach = self.guide_reach if self.guide_reach is not None else ctx.extras.get("spur_reach", SPUR_REACH)
        ctx.extras[("tips_guide", id(self))] = _guide(ctx, reach)

    def __call__(self, graph, ctx):
        from pyvane.graph.guided import place_leaf_tips
        guide = ctx.extras[("tips_guide", id(self))]
        return _recorded(self.name, graph, lambda: place_leaf_tips(graph, ctx.radius_map, guide, z_scale=ctx.z_step_pixels,
                                                                    elongation=ctx.elongation) or False,
                         "remove_node", "remove_edge")


@dataclass(frozen=True)
class MarkBorder:
    """Marks the tips of vessels cut by the XY faces of the image (``border=True``): tips near a
    face whose end, continued straight on, reaches the face inside the label; moves them along
    that line to the face (``border.mark_border``). Housekeeping, no knob."""

    name: str = field(default="MarkBorder", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        mark_border(graph, ctx.radius_map)
        return []


@dataclass(frozen=True)
class SplitCrossings:
    """2D only. Splits the places where two vessels at different depths cross in the image: a
    node with four arms (or a few close junctions) whose arms pair into two nearly straight
    lines (each pair's bend at most ``bend`` degrees) of similar widths becomes two edges that
    pass through each other with no node, marked ``crossing=True``
    (``graph.crossings.split_crossings``, vasynth E042). For branch-point counts on clean
    images: on noisy labels it splits wrongly more often. Higher ``bend``: more crossings split,
    more real junctions split."""

    bend: float = 45.0
    name: str = field(default="SplitCrossings", init=False, repr=False)
    ndims: tuple = field(default=(2,), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        from pyvane.graph.crossings import split_crossings
        found = split_crossings(graph, ctx.edt_bg, self.bend)
        return [Decision(self.name, "split_crossing", f["nodes"], np.atleast_2d(f["center"]),
                         value=max(f["bends"]), threshold=self.bend) for f in found]


@dataclass(frozen=True)
class BridgeGaps:
    """Joins two leaf tips that face each other across a gap of at most ``max_gap`` tip radii,
    each pointing at the other within 45 degrees (``graph.gaps.bridge_gaps``, vasynth E045).
    The same rule in 2D and 3D, in um. The degree-2 nodes it leaves are merged. Higher
    ``max_gap``: more breaks closed, more false joins."""

    max_gap: float = 6.0
    name: str = field(default="BridgeGaps", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        from pyvane.graph.gaps import bridge_gaps
        from pyvane.graph.util import calculate_edge_lengths
        edt_um = distance_transform_edt(ctx.label, sampling=ctx.spacing)
        bridges = bridge_gaps(graph, edt_um, ctx.spacing, self.max_gap)
        if bridges:
            remove_degree_two_nodes(graph, keep_rings=ctx.keep_rings)
            calculate_edge_lengths(graph)
        return [Decision(self.name, "join_tips", b["nodes"], b["voxels"], value=b["gap"], threshold=self.max_gap)
                for b in bridges]


def _guide(ctx: Context, reach: float):
    """The projection guide of the label pruned with ``reach`` (3D), built once per reach."""
    from pyvane.graph.guided import projection_guide
    key = ("guide", reach)
    if key not in ctx.extras:
        ctx.extras[key] = projection_guide(ctx.label, prune_ratio_2d=reach)
    return ctx.extras[key]


# ----- the refiner ---------------------------------------------------------------------------

@dataclass
class RefineResult:
    """The refined graph, every decision in order, the number of passes, the paths removed
    (for ``map_foreground_to_graph``) and the distance transform of the label."""

    graph: nx.MultiGraph
    decisions: list[Decision]
    passes: int
    trash_paths: list[np.ndarray]
    edt_bg: np.ndarray


@dataclass(frozen=True)
class Refiner:
    """Runs ``steps`` in order until a whole pass changes nothing (at most ``max_passes``), then
    ``then`` once, in order.

    Args:
        steps: The repeated steps.
        then: The steps run once after the passes.
        max_passes: A safety limit: steps that undo each other would otherwise never stop. A
            warning is issued if it is reached.
        keep_rings: Whether pure rings (isolated loops) are kept, as in ``create_graph``.
        record: Whether the decisions are kept in the result.
        z_lengths: 3D: how a step along z counts in the lengths that decide whether a piece of
            the skeleton stays inside a vessel's body (``Context.z_scale``): "elongation"
            divides it by the label's height over width (an axially blurred vessel is taller
            than wide; vasynth E049), "pixels" counts its size in pixels (``create_graph``'s
            behaviour).
    """

    steps: tuple = ()
    then: tuple = ()
    max_passes: int = 50
    keep_rings: bool = True
    record: bool = True
    z_lengths: str = "elongation"

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "then", tuple(self.then))
        if self.z_lengths not in ("elongation", "pixels"):
            raise ValueError(f"z_lengths must be 'elongation' or 'pixels', got {self.z_lengths!r}")

    # variations
    def replace(self, step) -> "Refiner":
        """The refiner with the step of the same class replaced by ``step``."""
        swap = lambda seq: tuple(step if type(s) is type(step) else s for s in seq)
        if not any(type(s) is type(step) for s in self.steps + self.then):
            raise ValueError(f"no {type(step).__name__} step to replace")
        return dc_replace(self, steps=swap(self.steps), then=swap(self.then))

    def without(self, step_class) -> "Refiner":
        """The refiner without the steps of ``step_class``."""
        keep = lambda seq: tuple(s for s in seq if not isinstance(s, step_class))
        return dc_replace(self, steps=keep(self.steps), then=keep(self.then))

    def insert(self, step, before: str) -> "Refiner":
        """The refiner with ``step`` inserted before the step named ``before``, in the list
        that holds it."""
        for attr in ("steps", "then"):
            seq = list(getattr(self, attr))
            names = [s.name for s in seq]
            if before in names:
                seq.insert(names.index(before), step)
                return dc_replace(self, **{attr: tuple(seq)})
        raise ValueError(f"no step named {before}")

    def append(self, *steps) -> "Refiner":
        """The refiner with ``steps`` added at the end of ``then`` (run once after the passes)."""
        return dc_replace(self, then=self.then + tuple(steps))

    # running
    def check(self, ndim: int) -> None:
        """Raises if a step does not work in ``ndim`` dimensions."""
        wrong = [s.name for s in self.steps + self.then if ndim not in s.ndims]
        if wrong:
            raise ValueError(f"steps {wrong} do not work on {ndim}D data")

    def run(self, graph: nx.MultiGraph, label, spacing=None, contrast: np.ndarray | None = None,
            callback: Callable[[str, nx.MultiGraph, list[Decision]], None] | None = None) -> RefineResult:
        """Refines a copy of ``graph`` (as built by ``pyvane.graph.build``).

        Args:
            graph: The condensed graph of the skeleton.
            label: The binary label, an array or a ``Volume``.
            spacing: The pixel or voxel size in um (or the Volume's).
            contrast: The image contrast, for steps that read it.
            callback: Called after every step call as ``callback(step_name, graph, decisions)``;
                it must not change the graph.
        """
        vol = as_volume(label, spacing)
        self.check(vol.ndim)
        ctx = Context(vol.data, vol.spacing, contrast, self.keep_rings, self.z_lengths)
        spurs = [s for s in self.steps if isinstance(s, PruneSpurs)]
        if spurs:
            ctx.extras["spur_reach"] = spurs[0].reach
        graph = graph.copy()
        ctx.measure_elongation(graph)
        for step in self.steps + self.then:
            step.prepare(graph, ctx)
        decisions, passes, changed = [], 0, True
        while changed and passes < self.max_passes:
            passes += 1
            changed = False
            for step in self.steps:
                made = step(graph, ctx)
                changed |= bool(made)
                if self.record:
                    decisions += made
                if callback is not None:
                    callback(step.name, graph, made)
        if changed:
            warnings.warn(f"the refinement still changed the graph after {self.max_passes} passes")
        for node in graph.nodes:
            graph.nodes[node].setdefault("merged", False)
        for step in self.then:
            made = step(graph, ctx)
            if self.record:
                decisions += made
            if callback is not None:
                callback(step.name, graph, made)
        assign_node_radii_and_outer_props(graph, ctx.edt_bg)
        graph.graph.update({"params": self.to_dict(), "ndim": vol.ndim, "spacing": vol.spacing,
                            "axial_correction": vol.axial_correction, "img_shape": vol.shape})
        return RefineResult(graph, decisions, passes, ctx.trash_paths, ctx.edt_bg)

    def to_dict(self) -> dict:
        """The refiner as plain data: step names and knobs, in order (``from_dict`` rebuilds
        it)."""
        def knobs(s):
            return {k: v for k, v in vars(s).items() if k not in ("name", "ndims")}
        return {"steps": [[s.name, knobs(s)] for s in self.steps],
                "then": [[s.name, knobs(s)] for s in self.then],
                "max_passes": self.max_passes, "keep_rings": self.keep_rings, "z_lengths": self.z_lengths}


def from_dict(d: dict, steps: dict | None = None) -> Refiner:
    """The refiner recorded by ``Refiner.to_dict``.

    Args:
        d: The record.
        steps: Step classes by name for steps that are not pyvane's (e.g. a user's own step);
            pyvane's are in ``STEPS``.
    """
    known = {**STEPS, **(steps or {})}

    def build(entries):
        unknown = [name for name, _ in entries if name not in known]
        if unknown:
            raise ValueError(f"unknown steps {unknown}; pass their classes in `steps`")
        return tuple(known[name](**knobs) for name, knobs in entries)
    return Refiner(steps=build(d["steps"]), then=build(d["then"]), max_passes=d.get("max_passes", 50),
                   keep_rings=d.get("keep_rings", True), z_lengths=d.get("z_lengths", "elongation"))


def default(ndim: int) -> Refiner:
    """pyvane's default refinement for 2D images or 3D stacks (docs/interface_design.md,
    sections 5.4 and 5.7):

    - 3D: ``MergeDegreeTwo``, ``RemoveContacts``, ``PruneSpurs(reach=2.0)``,
      ``CollapseJunctions(reach=1.0)``, ``MergeTunnels(width=3.0)``; then ``PlaceLeafTips``,
      ``MarkBorder``, ``BridgeGaps(max_gap=6)``. Lengths along z are divided by the label's
      elongation (``Refiner.z_lengths``); with it, a junction reach of 1.0 keeps the junctions
      found with 1.5 and z in pixels, with fewer extra ones (vasynth E049);
    - 2D: the same with ``PruneSpurs(reach=2.5)``; then ``MarkBorder``. ``SplitCrossings`` and
      ``BridgeGaps`` are options: ``default(2).append(SplitCrossings(), BridgeGaps())``.
    """
    if ndim == 3:
        return Refiner(steps=(MergeDegreeTwo(), RemoveContacts(), PruneSpurs(reach=2.0),
                              CollapseJunctions(reach=1.0), MergeTunnels(width=3.0)),
                       then=(PlaceLeafTips(), MarkBorder(), BridgeGaps(max_gap=6.0)))
    if ndim == 2:
        return Refiner(steps=(MergeDegreeTwo(), RemoveContacts(), PruneSpurs(reach=2.5),
                              CollapseJunctions(reach=1.5), MergeTunnels(width=3.0)),
                       then=(MarkBorder(),))
    raise ValueError(f"ndim must be 2 or 3, got {ndim}")


def from_knobs(ndim: int, spur_reach: float = SPUR_REACH, junction_reach: float = JUNCTION_REACH,
               tunnel_width: float = TUNNEL_WIDTH, keep_rings: bool = True) -> Refiner:
    """The refiner that ``create_graph`` and ``refine_graph`` run with these knobs: the steps in
    pyvane's order, then (3D) ``PlaceLeafTips`` and ``MarkBorder``, with lengths along z in
    pixels (``z_lengths="pixels"``). As there, ``spur_reach=0`` leaves out the leaf pruning and
    the tip placement."""
    spurs = (PruneSpurs(reach=spur_reach),) if spur_reach > 0 else ()
    tips = (PlaceLeafTips(),) if spur_reach > 0 and ndim == 3 else ()
    return Refiner(steps=(MergeDegreeTwo(), RemoveContacts(), *spurs, CollapseJunctions(reach=junction_reach),
                          MergeTunnels(width=tunnel_width)),
                   then=(*tips, MarkBorder()), keep_rings=keep_rings, z_lengths="pixels")


# pyvane's steps by name, for ``from_dict``
STEPS = {cls.__name__: cls for cls in (MergeDegreeTwo, RemoveContacts, PruneSpurs, CollapseJunctions,
                                       MergeTunnels, PlaceLeafTips, MarkBorder, SplitCrossings, BridgeGaps,
                                       CutDippedZBridges)}
