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
    """The result of ``Refiner.run``.

    Args:
        graph: The refined graph.
        decisions: Every change the steps made, in order (``Decision``).
        passes: The number of passes over the repeated steps.
        removed_paths: The skeleton paths of the edges the steps removed, without their parts
            inside the junctions at their ends. ``pyvane.graph.map_label_to_centerline`` uses them
            to leave the label voxels around a removed branch unassigned.
    """

    graph: nx.MultiGraph
    decisions: list[Decision]
    passes: int
    removed_paths: list[np.ndarray]


@dataclass(frozen=True)
class Refiner:
    """Runs refinement steps on a graph.

    A refiner holds two lists of steps. It runs the first list, ``steps``, in order and repeats it
    until a whole pass leaves the graph unchanged, because one step can create work for another:
    removing a spurious branch, for example, leaves a node with two edges that must be merged. It
    then runs the second list, ``then``, once. A step is turned off by leaving it out of the lists.
    Variants are made with ``replace``, ``without``, ``insert`` and ``append``, for example
    ``default(3).replace(PruneSpurs(reach=3))``. Before changing anything, ``run`` checks that
    every step works in the dimension of the data and raises an error otherwise.

    Args:
        steps: The steps that are repeated until the graph stops changing.
        then: The steps run once afterwards.
        max_passes: The largest number of passes. It stops steps that undo each other's changes
            from running forever; a warning is issued when it is reached.
        keep_rings: Whether isolated loops, components with no junction, are kept.
        record: Whether the decisions of the steps are kept in the result.
        z_lengths: How a step along z counts in the lengths with which ``RemoveContacts`` and
            ``CollapseJunctions`` decide whether a piece of the skeleton lies inside a vessel's body
            (3D only; ``Context.z_scale``). With "elongation", the length along z is divided by how
            many times taller than wide the label is, since the microscope's blur makes each
            vessel's label taller than the vessel (vasynth log E049). With "pixels", a step along z
            counts its size in pixels, as in pyvane 2.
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

    def replace(self, step) -> Refiner:
        """A copy of the refiner in which the step of the same class as ``step`` is replaced by
        it."""
        swap = lambda seq: tuple(step if type(s) is type(step) else s for s in seq)
        if not any(type(s) is type(step) for s in self.steps + self.then):
            raise ValueError(f"no {type(step).__name__} step to replace")
        return dc_replace(self, steps=swap(self.steps), then=swap(self.then))

    def without(self, step_class) -> Refiner:
        """A copy of the refiner without its steps of the class ``step_class``."""
        keep = lambda seq: tuple(s for s in seq if not isinstance(s, step_class))
        return dc_replace(self, steps=keep(self.steps), then=keep(self.then))

    def insert(self, step, before: str) -> Refiner:
        """A copy of the refiner with ``step`` inserted before the step named ``before``, in
        whichever of the two lists holds that step.
        """
        for attr in ("steps", "then"):
            seq = list(getattr(self, attr))
            names = [s.name for s in seq]
            if before in names:
                seq.insert(names.index(before), step)
                return dc_replace(self, **{attr: tuple(seq)})
        raise ValueError(f"no step named {before}")

    def append(self, *steps) -> Refiner:
        """A copy of the refiner with ``steps`` added at the end of ``then``, the steps run once."""
        return dc_replace(self, then=self.then + tuple(steps))

    def check(self, ndim: int) -> None:
        """Raises an error if one of the steps does not work on data of ``ndim`` dimensions."""
        wrong = [s.name for s in self.steps + self.then if ndim not in s.ndims]
        if wrong:
            raise ValueError(f"steps {wrong} do not work on {ndim}D data")

    def run(self, graph: nx.MultiGraph, label, spacing=None, contrast: np.ndarray | None = None,
            callback: Callable[[str, nx.MultiGraph, list[Decision]], None] | None = None) -> RefineResult:
        """Refines a copy of ``graph``; the graph given is not changed.

        Args:
            graph: The graph of a skeleton, as made by ``pyvane.graph.build``.
            label: The binary label the skeleton was made from, an array or a Volume.
            spacing: The pixel or voxel size in micrometres, for an array.
            contrast: The local contrast of the image on the label's grid
                (``segmentation.local_contrast``, sharpened with ``segmentation.sharpen_axially`` when
                the label was), for the steps that read it (``CutDippedZBridges``).
            callback: A function called after each call of a step as
                ``callback(step_name, graph, decisions)``, to follow the refinement. It must not change
                the graph.

        Returns:
            The refined graph, with ``graph.graph`` also recording the refiner (``"refinement"``, as
            ``to_dict`` gives it), the spacing, the axial correction and the image shape.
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
        """The refiner as plain data that can be saved as JSON: the name and setting of each step,
        in order, and the other attributes. ``from_dict`` rebuilds the refiner from it.
        """
        def knobs(s):
            return {k: v for k, v in vars(s).items() if k not in ("name", "ndims")}
        return {"steps": [[s.name, knobs(s)] for s in self.steps],
                "then": [[s.name, knobs(s)] for s in self.then],
                "max_passes": self.max_passes, "keep_rings": self.keep_rings, "z_lengths": self.z_lengths}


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
    return Refiner(steps=build(d["steps"]), then=build(d["then"]), max_passes=d.get("max_passes", 50),
                   keep_rings=d.get("keep_rings", True), z_lengths=d.get("z_lengths", "elongation"))


def default(ndim: int) -> Refiner:
    """pyvane's refiner for 2D images (``ndim`` 2) or 3D stacks (``ndim`` 3).

    In 3D, the repeated steps are ``MergeDegreeTwo``, ``RemoveContacts``, ``PruneSpurs`` with a
    reach of 2.0, ``CollapseJunctions`` with a reach of 1.0 and ``MergeTunnels`` with a width of
    3.0; then ``PlaceLeafTips``, ``MarkBorder`` and ``BridgeGaps`` with a gap of 6 radii run once.
    Lengths along z are divided by the label's elongation (see ``Refiner``); with that, a junction
    reach of 1.0 finds the junctions that 1.5 found with lengths in pixels, with fewer spurious ones
    (vasynth log E049).

    In 2D, the steps are the same with a reach of 2.5 for ``PruneSpurs`` and of 1.5 for
    ``CollapseJunctions``, followed by ``MarkBorder`` and ``BridgeGaps``. ``SplitCrossings`` is
    not included because it also splits real junctions where the label is noisy; it can be added
    before ``BridgeGaps`` with ``default(2).insert(SplitCrossings(), before="BridgeGaps")``, the
    order in which it was evaluated.

    The settings were chosen on synthetic stacks and images with a known vessel graph, and checked
    on real ones (vasynth logs E033 to E052).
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
