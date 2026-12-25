"""The ``Refiner``, which runs the refinement steps on a graph, and ``default``, pyvane's refiner
for 2D images or 3D stacks.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace as dc_replace

import networkx as nx
import numpy as np

from pyvane.label_geometry import junction_trims, skeleton_elongation, vessel_radius_map
from pyvane.metrics.edges import smoothed_centerline
from pyvane.refinement.base import Context, Decision
from pyvane.refinement.border import MarkBorder, _mark_border
from pyvane.refinement.crossings import SplitCrossings
from pyvane.refinement.degree_two import MergeDegreeTwo
from pyvane.refinement.gaps import BridgeGaps
from pyvane.refinement.junctions import CollapseJunctions, MergeJunctionClusters
from pyvane.refinement.bulges import PruneBulges
from pyvane.refinement.spurs import PruneSpurs
from pyvane.refinement.tips import PlaceLeafTips
from pyvane.refinement.zbridges import CutDippedZBridges
from pyvane.volume import as_volume, require_cubic_voxels


def add_edge_geometry(graph: nx.MultiGraph, label) -> None:
    """Adds to every edge of a graph, in place, the two descriptions of its geometry that the later
    stages read. ``Refiner.run`` adds them to the graph it returns; this function is for a graph that
    was not refined. Each edge gets:

    - ``smoothed_path``: the edge's centerline from the center of node min(u, v), along its
      skeleton path, to the center of the other node, smoothed along the path
      (``pyvane.metrics.edges.smoothed_centerline``), an (n, ndim) array in voxel coordinates.
      ``pyvane.metrics.measure_edges`` measures the lengths and the radius statistics on it, and
      the measures of regions of interest and ``line_fit_tortuosity`` read it.
    - ``junction_trim``: the numbers of voxels of ``skeleton_path`` that lie inside the junction
      regions at its start and at its end, 0 at an end that is not a junction
      (``pyvane.label_geometry.junction_trims``).

    The label's elongation, which sets the smoothing and the height of the junction regions, is
    measured at the graph's skeleton paths (``label_geometry.skeleton_elongation``) and recorded in
    ``graph.graph["elongation"]``.

    Args:
        graph: The graph, changed in place.
        label: The binary label the graph was made from, an array or a Volume.
    """
    label = np.asarray(as_volume(label).data, bool)
    radius_map = vessel_radius_map(label)
    elongation = skeleton_elongation(label, radius_map, graph)
    _add_edge_geometry(graph, radius_map, elongation)
    graph.graph["elongation"] = float(elongation)


def _add_edge_geometry(graph: nx.MultiGraph, radius_map: np.ndarray, elongation: float) -> None:
    """The method of ``add_edge_geometry``, with the label's radius map and elongation given."""
    for u, v, key, data in graph.edges(keys=True, data=True):
        data["smoothed_path"] = smoothed_centerline(graph, u, v, key, elongation)
        data["junction_trim"] = junction_trims(graph, u, v, key, radius_map, elongation)


@dataclass
class RefineResult:
    """The result of ``Refiner.run``.

    Args:
        graph: The refined graph.
        decisions: Every change the steps made, in order (``Decision``).
        n_passes: The number of passes over the repeated steps.
        removed_paths: The skeleton paths of the edges the steps removed, without their parts
            inside the junctions at their ends, which remain in the graph: for ``PruneBulges``,
            the voxels of a removed leaf's path in its spurious part (``removed_voxels``), and for
            the other steps the path outside the junction regions (``removed_path``).
        removed_voxels: The mask of the label voxels that the steps found to be spurious parts
            of the label, along with the edges they removed (``Context.removed_voxels``): the union
            of the decisions' ``removed_voxels``. The label itself is not changed.
        added_voxels: The mask of the background voxels that the steps added to the label along
            with the paths they drew through the background (``Context.added_voxels``): the union of
            the decisions' ``added_voxels``, the 2D bridges of ``BridgeGaps``
            (``refinement.bridge_runs``). The label itself is not changed.
    """

    graph: nx.MultiGraph
    decisions: list[Decision]
    n_passes: int
    removed_paths: list[np.ndarray]
    removed_voxels: np.ndarray
    added_voxels: np.ndarray


@dataclass(frozen=True)
class Refiner:
    """Runs refinement steps on a graph.

    A refiner holds two lists of steps. It runs the first list, ``repeated_steps``, in order and
    repeats it until a whole pass leaves the graph unchanged, because one step can create work for
    another: removing a spurious branch, for example, leaves a node with two edges that must be
    merged. It then runs the second list, ``final_steps``, once. A step is turned off by leaving it
    out of the lists. Variants are made with ``replace``, ``without``, ``insert`` and ``add_final``,
    for example
    ``default(3).replace(PruneSpurs(min_reach=3))``. Before changing anything, ``run`` checks that
    every step works in the dimension of the data and raises an error otherwise.

    Args:
        repeated_steps: The steps that are repeated until the graph stops changing.
        final_steps: The steps run once afterwards.
        max_passes: The largest number of passes. It stops steps that undo each other's changes
            from running forever; a warning is issued when it is reached.
        keep_rings: Whether isolated loops, components with no junction, are kept.
        record_decisions: Whether the decisions of the steps are kept in the result.
        z_length_scaling: How a step along z counts in the lengths with which ``CollapseJunctions``
            decides whether a piece of the skeleton lies inside a vessel's body
            (3D only; ``Context.z_scale``). With "elongation", the length along z is divided by how
            many times taller than wide the label is, since the microscope's blur makes each
            vessel's label taller than the vessel (vasynth log E049). With "none", a step along z
            counts one voxel.
    """

    repeated_steps: tuple = ()
    final_steps: tuple = ()
    max_passes: int = 50
    keep_rings: bool = True
    record_decisions: bool = True
    z_length_scaling: str = "elongation"

    def __post_init__(self):
        object.__setattr__(self, "repeated_steps", tuple(self.repeated_steps))
        object.__setattr__(self, "final_steps", tuple(self.final_steps))
        if self.z_length_scaling not in ("elongation", "none"):
            raise ValueError("z_length_scaling must be 'elongation' or 'none', "
                             f"got {self.z_length_scaling!r}")

    @property
    def steps(self) -> tuple:
        """Every step, the repeated ones first."""
        return self.repeated_steps + self.final_steps

    def replace(self, step) -> Refiner:
        """A copy of the refiner in which the step of the same class as ``step`` is replaced by
        it.
        """
        swap = lambda seq: tuple(step if type(s) is type(step) else s for s in seq)
        if not any(type(s) is type(step) for s in self.steps):
            raise ValueError(f"no {type(step).__name__} step to replace")
        return dc_replace(self, repeated_steps=swap(self.repeated_steps),
                          final_steps=swap(self.final_steps))

    def without(self, step_class) -> Refiner:
        """A copy of the refiner without its steps of the class ``step_class``."""
        keep = lambda seq: tuple(s for s in seq if not isinstance(s, step_class))
        return dc_replace(self, repeated_steps=keep(self.repeated_steps),
                          final_steps=keep(self.final_steps))

    def insert(self, step, before: str) -> Refiner:
        """A copy of the refiner with ``step`` inserted before the step named ``before``, in
        whichever of the two lists holds that step.
        """
        for attr in ("repeated_steps", "final_steps"):
            seq = list(getattr(self, attr))
            names = [s.name for s in seq]
            if before in names:
                seq.insert(names.index(before), step)
                return dc_replace(self, **{attr: tuple(seq)})
        raise ValueError(f"no step named {before}")

    def add_final(self, *steps) -> Refiner:
        """A copy of the refiner with ``steps`` added at the end of ``final_steps``, the steps run
        once.
        """
        return dc_replace(self, final_steps=self.final_steps + tuple(steps))

    def check(self, ndim: int) -> None:
        """Raises an error if one of the steps does not work on data of ``ndim`` dimensions."""
        wrong = [s.name for s in self.steps if ndim not in s.supported_ndims]
        if wrong:
            raise ValueError(f"steps {wrong} do not work on {ndim}D data")

    def run(self, graph: nx.MultiGraph, label, spacing=None, contrast: np.ndarray | None = None,
            callback: Callable[[str, nx.MultiGraph, list[Decision]], None] | None = None) -> RefineResult:
        """Refines a copy of ``graph``; the graph given is not changed. The label's voxels must be
        cubes (``pyvane.volume.require_cubic_voxels``).

        Args:
            graph: The graph of a skeleton, as made by ``pyvane.graph.build``.
            label: The binary label the skeleton was made from, an array or a Volume.
            spacing: The voxel size, for an array.
            contrast: The local contrast of the image on the label's grid
                (``segmentation.local_contrast``), for the steps that read it 
                (``CutDippedZBridges``).
            callback: A function called after each call of a step as ``callback(step_name, graph,
                decisions)``, to follow the refinement. It must not change the graph.

        Before the steps run, the nodes with no edge are removed: they come from skeleton pieces of
        a few voxels with no branch, and stand for no vessel. Each removal is recorded as a
        decision of step "Refiner" and action "remove_isolated_node". In 2D, the tips of the
        vessels leaving the image are then marked with the node attribute ``border``
        (``border._mark_border``), which ``PruneBulges`` reads, and marked again after the passes,
        before the final steps, for the leaves that came to own a crossing through a merge. In 3D,
        the step ``MarkBorder`` marks them where the final steps list it.

        Returns:
            The refined graph, with ``graph.graph`` also recording the refiner (``"refinement"``, as
            ``to_dict`` gives it), the spacing, its unit, the axial correction, the image shape and
            the label's elongation (``"elongation"``, ``Context.elongation``), and each edge its
            ``smoothed_path`` and ``junction_trim`` (``add_edge_geometry``).
        """
        vol = as_volume(label, spacing)
        self.check(vol.ndim)
        require_cubic_voxels(vol.spacing)
        context = Context(vol.data, vol.spacing, contrast, self.keep_rings, self.z_length_scaling)
        spurs = [s for s in self.repeated_steps if isinstance(s, PruneSpurs)]
        if spurs:
            context.extras["spur_min_reach"] = spurs[0].min_reach
        graph = graph.copy()
        isolated = [node for node in graph if graph.degree(node) == 0]
        decisions = [Decision("Refiner", "remove_isolated_node", (node,),
                              np.atleast_2d(graph.nodes[node]["center"]))
                     for node in isolated] if self.record_decisions else []
        graph.remove_nodes_from(isolated)
        context.measure_elongation(graph)
        # the marks of an earlier refinement are not kept, since a mark is never removed in a run
        nx.set_node_attributes(graph, False, "border")
        # TODO: in 3D the tips are still marked by the step MarkBorder of the final steps, after
        # PlaceLeafTips has moved them; check the effect of marking them here, as in 2D, once
        # PlaceLeafTips is reconsidered
        if vol.ndim == 2:
            _mark_border(graph, context)
        for step in self.steps:
            step.prepare(graph, context)
        n_passes, changed = 0, True
        while changed and n_passes < self.max_passes:
            n_passes += 1
            changed = False
            for step in self.repeated_steps:
                made = step(graph, context)
                changed |= bool(made)
                if self.record_decisions:
                    decisions += made
                if callback is not None:
                    callback(step.name, graph, made)
        if changed:
            warnings.warn(f"the refinement still changed the graph after {self.max_passes} passes")
        for node in graph.nodes:
            graph.nodes[node].setdefault("merged", False)
        if vol.ndim == 2:
            _mark_border(graph, context)
        for step in self.final_steps:
            made = step(graph, context)
            if self.record_decisions:
                decisions += made
            if callback is not None:
                callback(step.name, graph, made)
        _add_edge_geometry(graph, context.radius_map, context.elongation)
        graph.graph.update({"refinement": self.to_dict(), "ndim": vol.ndim, "spacing": vol.spacing,
                            "unit": vol.unit, "axial_correction": vol.axial_correction,
                            "image_shape": vol.shape, "elongation": float(context.elongation)})
        return RefineResult(graph, decisions, n_passes, context.removed_paths,
                            context.removed_voxels, context.added_voxels)

    def to_dict(self) -> dict:
        """The refiner as plain data that can be saved as JSON: the name and setting of each step,
        in order, and the other attributes. ``from_dict`` rebuilds the refiner from it.
        """
        def knobs(s):
            return {k: v for k, v in vars(s).items() if k not in ("name", "supported_ndims")}
        return {"repeated_steps": [[s.name, knobs(s)] for s in self.repeated_steps],
                "final_steps": [[s.name, knobs(s)] for s in self.final_steps],
                "max_passes": self.max_passes, "keep_rings": self.keep_rings,
                "z_length_scaling": self.z_length_scaling}


def from_dict(d: dict, steps: dict | None = None) -> Refiner:
    """The refiner described by ``d``, a record made by ``Refiner.to_dict``.

    Args:
        d: The record.
        steps: Step classes by name, for steps that are not part of pyvane, such as a step written
            by the user. pyvane's own steps are found in ``STEPS``.
    """
    known = {**STEPS, **(steps or {})}

    def build(entries):
        unknown = [name for name, _ in entries if name not in known]
        if unknown:
            raise ValueError(f"unknown steps {unknown}; pass their classes in `steps`")
        return tuple(known[name](**knobs) for name, knobs in entries)
    return Refiner(repeated_steps=build(d["repeated_steps"]), final_steps=build(d["final_steps"]),
                   max_passes=d.get("max_passes", 50), keep_rings=d.get("keep_rings", True),
                   z_length_scaling=d.get("z_length_scaling", "elongation"))


def default(ndim: int) -> Refiner:
    """pyvane's refiner for 2D images (``ndim`` 2) or 3D stacks (``ndim`` 3).

    In 3D, the repeated steps are ``MergeDegreeTwo``, ``PruneSpurs`` with a smallest reach of 2.0
    and ``CollapseJunctions`` with a longest bridge of 1.0; then ``PlaceLeafTips``, ``MarkBorder``
    and ``BridgeGaps`` with a gap of 6 radii run once. In 2D the refiner marks the vessels leaving
    the image itself (``Refiner.run``), so ``MarkBorder`` is not listed. Lengths along z are divided by the label's
    elongation (see ``Refiner``); with that, a longest bridge of 1.0 finds the junctions that 1.5
    found with lengths in voxels, with fewer spurious ones (vasynth log E049).

    In 2D, the repeated steps are ``MergeDegreeTwo`` and ``PruneBulges`` with its default settings,
    followed by ``BridgeGaps`` with its default settings (a gap of at most 2 typical radii, both
    leaves elongated). ``PruneBulges`` measures a leaf from where its
    part of the label meets the other branches' parts, while ``PruneSpurs`` measures it from the
    parent vessel's centerline and radius, which removed visible branches of real 2D labels;
    ``PruneSpurs(min_reach=2.5)`` was the 2D default before and remains available. No junctions
    are merged: on real 2D projections, short edges between junctions are as often crossings,
    touching vessels or close real junctions as junctions split by the thinning. ``MergeJunctionClusters`` merges the
    junctions joined by the shortest edges; it can be added, to be run once after the pruning,
    with ``default(2).insert(MergeJunctionClusters(), before="BridgeGaps")``. ``SplitCrossings`` is
    not included because it also splits real junctions where the label is noisy; it can be added
    the same way, the order in which it was evaluated. Holes in the label, around which the
    skeleton makes loops, are left to the label regularization (``pyvane.segmentation``).

    The settings were chosen on synthetic stacks and images with a known vessel graph, and checked
    on real ones (vasynth logs E033 to E057); those of ``PruneBulges`` by eye on real 2D labels
    (``docs/prune_bulges.md``); those of the 2D ``BridgeGaps`` by eye on candidate bridges of real 2D
    projections.
    """
    if ndim == 3:
        return Refiner(repeated_steps=(MergeDegreeTwo(), PruneSpurs(min_reach=2.0),
                                       CollapseJunctions(max_bridge_length=1.0)),
                       final_steps=(PlaceLeafTips(), MarkBorder(), BridgeGaps(max_gap=6.0)))
    if ndim == 2:
        # TODO: not used in 2D and can be removed: build leaves no node of degree two, and
        # PruneBulges and BridgeGaps merge the ones they leave (MergeDegreeTwo)
        return Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges()),
                       final_steps=(BridgeGaps(),))
    raise ValueError(f"ndim must be 2 or 3, got {ndim}")


# pyvane's steps by name, for ``from_dict``
STEPS = {cls.__name__: cls for cls in (MergeDegreeTwo, PruneSpurs, CollapseJunctions,
                                       MergeJunctionClusters, PlaceLeafTips, MarkBorder,
                                       SplitCrossings, BridgeGaps, CutDippedZBridges, PruneBulges)}
