"""The ``Refiner``: runs an ordered list of steps until the graph stops changing, then a second
list once; ``default(ndim)`` is pyvane's refinement for 2D images or 3D stacks."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace as dc_replace

import networkx as nx
import numpy as np

from pyvane.graph.edit import set_node_radii
from pyvane.refinement.base import Context, Decision
from pyvane.refinement.border import MarkBorder
from pyvane.refinement.contacts import RemoveContacts
from pyvane.refinement.crossings import SplitCrossings
from pyvane.refinement.degree_two import MergeDegreeTwo
from pyvane.refinement.gaps import BridgeGaps
from pyvane.refinement.junctions import CollapseJunctions
from pyvane.refinement.spurs import PruneSpurs
from pyvane.refinement.tips import PlaceLeafTips
from pyvane.refinement.tunnels import MergeTunnels
from pyvane.refinement.zbridges import CutDippedZBridges
from pyvane.volume import as_volume


@dataclass
class RefineResult:
    """The refined graph, every decision in order, the number of passes, and the skeleton
    paths the steps removed, outside the junctions (``pyvane.graph.map_label_to_centerline``
    uses them)."""

    graph: nx.MultiGraph
    decisions: list[Decision]
    passes: int
    removed_paths: list[np.ndarray]


@dataclass(frozen=True)
class Refiner:
    """Runs ``steps`` in order until a whole pass changes nothing (at most ``max_passes``), then
    ``then`` once, in order.

    Args:
        steps: The repeated steps.
        then: The steps run once after the passes.
        max_passes: A safety limit: steps that undo each other would otherwise never stop. A
            warning is issued if it is reached.
        keep_rings: Whether pure rings (isolated loops) are kept.
        record: Whether the decisions are kept in the result.
        z_lengths: 3D: how a step along z counts in the lengths that decide whether a piece of
            the skeleton stays inside a vessel's body (``Context.z_scale``): "elongation"
            divides it by the label's height over width (an axially blurred vessel is taller
            than wide; vasynth E049), "pixels" counts its size in pixels (pyvane 2's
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
    def replace(self, step) -> Refiner:
        """The refiner with the step of the same class replaced by ``step``."""
        swap = lambda seq: tuple(step if type(s) is type(step) else s for s in seq)
        if not any(type(s) is type(step) for s in self.steps + self.then):
            raise ValueError(f"no {type(step).__name__} step to replace")
        return dc_replace(self, steps=swap(self.steps), then=swap(self.then))

    def without(self, step_class) -> Refiner:
        """The refiner without the steps of ``step_class``."""
        keep = lambda seq: tuple(s for s in seq if not isinstance(s, step_class))
        return dc_replace(self, steps=keep(self.steps), then=keep(self.then))

    def insert(self, step, before: str) -> Refiner:
        """The refiner with ``step`` inserted before the step named ``before``, in the list
        that holds it."""
        for attr in ("steps", "then"):
            seq = list(getattr(self, attr))
            names = [s.name for s in seq]
            if before in names:
                seq.insert(names.index(before), step)
                return dc_replace(self, **{attr: tuple(seq)})
        raise ValueError(f"no step named {before}")

    def append(self, *steps) -> Refiner:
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
        set_node_radii(graph, ctx.edt_bg)
        graph.graph.update({"refinement": self.to_dict(), "ndim": vol.ndim, "spacing": vol.spacing,
                            "axial_correction": vol.axial_correction, "img_shape": vol.shape})
        return RefineResult(graph, decisions, passes, ctx.removed_paths)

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
    """pyvane's default refinement for 2D images or 3D stacks:

    - 3D: ``MergeDegreeTwo``, ``RemoveContacts``, ``PruneSpurs(reach=2.0)``,
      ``CollapseJunctions(reach=1.0)``, ``MergeTunnels(width=3.0)``; then ``PlaceLeafTips``,
      ``MarkBorder``, ``BridgeGaps(max_gap=6)``. Lengths along z are divided by the label's
      elongation (``Refiner.z_lengths``); with it, a junction reach of 1.0 keeps the junctions
      found with 1.5 and z in pixels, with fewer extra ones (vasynth E049);
    - 2D: the same with ``PruneSpurs(reach=2.5)`` and ``CollapseJunctions(reach=1.5)``; then
      ``MarkBorder``, ``BridgeGaps(max_gap=6)`` (on real images every bridge checked joined a
      visible vessel, vasynth E052). ``SplitCrossings`` is an option:
      ``default(2).insert(SplitCrossings(), before="BridgeGaps")`` (crossings are split before
      the gaps are bridged, as evaluated).
    """
    if ndim == 3:
        return Refiner(steps=(MergeDegreeTwo(), RemoveContacts(), PruneSpurs(reach=2.0),
                              CollapseJunctions(reach=1.0), MergeTunnels(width=3.0)),
                       then=(PlaceLeafTips(), MarkBorder(), BridgeGaps(max_gap=6.0)))
    if ndim == 2:
        return Refiner(steps=(MergeDegreeTwo(), RemoveContacts(), PruneSpurs(reach=2.5),
                              CollapseJunctions(reach=1.5), MergeTunnels(width=3.0)),
                       then=(MarkBorder(), BridgeGaps(max_gap=6.0)))
    raise ValueError(f"ndim must be 2 or 3, got {ndim}")


# pyvane's steps by name, for ``from_dict``
STEPS = {cls.__name__: cls for cls in (MergeDegreeTwo, RemoveContacts, PruneSpurs, CollapseJunctions,
                                       MergeTunnels, PlaceLeafTips, MarkBorder, SplitCrossings, BridgeGaps,
                                       CutDippedZBridges)}
