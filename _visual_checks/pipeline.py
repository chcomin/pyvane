"""Runs pyvane's refiner (``pyvane.refinement``) on a label and summarizes the graph.

A graph is made by ``pyvane.graph.build`` on the label's Lee skeleton, then a ``Refiner``: by
default ``refinement.default(ndim)``, the default of the label's dimension. A knob is swept by
replacing its step in that refiner (``with_knob``); "off" leaves the step out, and a step that
the default does not have (the 2D options ``SplitCrossings`` and ``BridgeGaps``) is added at the
end of ``final_steps``. The labels have unit spacing, so lengths are in voxels.
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np

from pyvane import refinement as ref
from pyvane.graph import build
from pyvane.graph.validate import check_graph
from pyvane.skeletonization import skeletonize as pyvane_skeletonize

OFF = None          # a knob value that leaves the step out


@dataclass
class GraphResult:
    """The refined graph of a label and what is needed to draw and check it.

    Attributes:
        label: The binary label.
        skeleton: Its skeleton (``pyvane.skeletonization.skeletonize``, method "lee").
        graph: The refined graph.
        removed_paths: The paths removed by the refinement, outside the junction spheres.
        decisions: The refiner's decisions (``refinement.Decision``).
        counts: ``graph_counts`` of the graph.
        problems: ``check_graph`` of the graph and label (empty if the graph is valid).
        refiner: The refiner used.
    """
    label: np.ndarray
    skeleton: np.ndarray
    graph: nx.MultiGraph
    removed_paths: list
    decisions: list
    counts: dict
    problems: list
    refiner: ref.Refiner


def skeletonize(label: np.ndarray) -> np.ndarray:
    """Skeleton of a label with Lee's thinning."""
    return pyvane_skeletonize(label, method="lee")


def graph_counts(graph: nx.MultiGraph, decisions: list) -> dict:
    """Counts of the structures each heuristic changes. ``bridges`` and ``splits`` count the
    ``BridgeGaps`` and ``SplitCrossings`` decisions (their edges are merged with others after)."""
    degrees = dict(graph.degree())
    multi_pairs = {(min(u, v), max(u, v)) for u, v in graph.edges()
                   if u != v and graph.number_of_edges(u, v) > 1}
    return {
        "branch_points": sum(degree >= 3 for degree in degrees.values()),
        "leaves": sum(degree == 1 for degree in degrees.values()),
        "border_leaves": sum(bool(border) for _, border in graph.nodes(data="border")),
        "multi_pairs": len(multi_pairs),
        "self_loops": nx.number_of_selfloops(graph),
        "components": nx.number_connected_components(graph),
        "bridges": sum(d.action == "join_tips" for d in decisions),
        "splits": sum(d.action == "split_crossing" for d in decisions),
        "edges": graph.number_of_edges(),
        "skeleton_length_vox": round(sum(length for *_, length in graph.edges(data="skeleton_length_vox")), 1),
    }


def step_of(refiner: ref.Refiner, step_class):
    """The refiner's step of ``step_class``, or None."""
    return next((s for s in refiner.steps if isinstance(s, step_class)), None)


def with_knob(refiner: ref.Refiner, step_class, knob: str | None, value) -> ref.Refiner:
    """The refiner with the step of ``step_class`` set to ``value`` of ``knob`` (``OFF``: the
    step left out; ``knob`` None: a step without knob, present). A step the refiner lacks is
    added at the end of ``final_steps``."""
    if value is OFF:
        return refiner.without(step_class)
    step = step_class(**({knob: value} if knob else {}))
    if step_of(refiner, step_class) is not None:
        return refiner.replace(step)
    return refiner.add_final(step)


def build_graph(label: np.ndarray, skeleton: np.ndarray | None = None,
                refiner: ref.Refiner | None = None) -> GraphResult:
    """Refined graph of a label.

    Args:
        label: Binary 2D or 3D label (unit spacing).
        skeleton: Its skeleton, if already computed.
        refiner: The refiner (default: ``refinement.default(label.ndim)``).
    """
    if skeleton is None:
        skeleton = skeletonize(label)
    if refiner is None:
        refiner = ref.default(label.ndim)
    result = refiner.run(build(skeleton), label)
    return GraphResult(label, skeleton, result.graph, list(result.removed_paths), result.decisions,
                       graph_counts(result.graph, result.decisions),
                       check_graph(result.graph, with_bridges(label, result.decisions)), refiner)


def with_bridges(label: np.ndarray, decisions: list) -> np.ndarray:
    """The label with the voxels of the bridges added by ``BridgeGaps``: a bridge crosses the
    background by design, so ``check_graph`` counts its voxels as label."""
    label = label.copy()
    for decision in decisions:
        if decision.action == "join_tips":
            label[tuple(np.asarray(decision.location, int).T)] = True
    return label


def knob_sweep(label: np.ndarray, step_class, knob: str | None, values,
               base: ref.Refiner | None = None) -> dict:
    """Refined graphs of one label for several values of one step's knob, the other steps as
    in ``base`` (default: ``refinement.default(label.ndim)``). Returns {value: GraphResult}."""
    base = ref.default(label.ndim) if base is None else base
    skeleton = skeletonize(label)
    return {value: build_graph(label, skeleton, with_knob(base, step_class, knob, value))
            for value in values}


@dataclass
class LeafNote:
    """What the leaf rule sees of one leaf branch (``leaf_notes``).

    Attributes:
        center: Tip center.
        reach: In-plane reach out of the parent, in parent radii (``refinement.spurs._xy_reach``).
        guided: Matched to a tip of the projection guide (3D).
        border: Exempt as a branch reaching an XY face and pointing to it.
    """
    center: np.ndarray
    reach: float
    guided: bool
    border: bool

    def text(self) -> str:
        """Short text for a figure: reach in radii, G if guided, B if border."""
        flags = ("G" if self.guided else "") + ("B" if self.border else "")
        return f"{self.reach:.1f}" + (f" {flags}" if flags else "")


def leaf_notes(result: GraphResult, guide_reach: float) -> tuple[list[LeafNote], np.ndarray]:
    """The quantities the leaf rule (``PruneSpurs``) uses, for the leaves attached to
    a junction of a graph (normally made without ``PruneSpurs``, so that every leaf is there).

    The guide is the label's projection pruned with ``guide_reach`` (the reach of the default
    ``PruneSpurs``). The guide matching is the first pass of ``PruneSpurs`` (with its default
    distances), on the final graph, whose border tips were already moved to the face: the values
    can differ slightly from those seen during the refinement.

    Returns:
        The notes and the (n, 2) YX positions of the projection guide tips (empty in 2D).
    """
    # private helpers of pyvane, used here to show what the rule measures
    from pyvane.label_geometry import vessel_radius_map
    from pyvane.refinement.border import is_border_leaf
    from pyvane.refinement.projection import junction_leaves, match_tips, mean_parent_radius, projection_guide
    from pyvane.refinement.spurs import _xy_reach

    graph, label = result.graph, result.label
    radius_map = vessel_radius_map(label)
    guided_tips: set = set()
    guide_tips = np.zeros((0, 2))
    if label.ndim == 3:
        guide = projection_guide(label, min_reach=guide_reach)
        guide_tips = guide.tip_positions
        match_tips(graph, radius_map, guide, guided_tips, set(), match_distance=3.0,
                    direction_length=3.0)
    notes = []
    for tip, parent, data in junction_leaves(graph):
        reach = (_xy_reach(graph, tip, parent, data, radius_map)
                 / mean_parent_radius(graph, parent, radius_map))
        notes.append(LeafNote(np.asarray(graph.nodes[tip]["center"]), reach,
                              tip in guided_tips,
                              is_border_leaf(graph, tip, parent, data, radius_map)))
    return notes, guide_tips


def trace_steps(label: np.ndarray, refiner: ref.Refiner | None = None) -> list[dict]:
    """Counts of the graph after every step call that changed it (``Refiner.run``'s callback).
    A pass starts at the refiner's first step; the steps of ``then`` are pass "then".

    Returns:
        A list of rows {"pass", "step", "decisions", **graph_counts}.
    """
    refiner = ref.default(label.ndim) if refiner is None else refiner
    raw = build(skeletonize(label))
    rows = [{"pass": 0, "step": "raw graph", "decisions": 0, **graph_counts(raw, [])}]
    passes = 0
    then_names = {s.name for s in refiner.final_steps}
    seen_then = False

    def record(step, graph, decisions):
        nonlocal passes, seen_then
        if step == refiner.repeated_steps[0].name and not seen_then:
            passes += 1
        seen_then |= step in then_names and step not in {s.name for s in refiner.repeated_steps}
        if decisions:
            rows.append({"pass": "then" if seen_then else passes, "step": step,
                         "decisions": len(decisions), **graph_counts(graph, decisions)})

    refiner.run(raw, label, callback=record)
    return rows
