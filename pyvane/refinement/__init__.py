"""Graph refinement as an ordered list of steps.

A **step** is one heuristic with at most one knob, in its own module. A ``Refiner`` runs its
``steps`` in order, repeating the whole list until a pass changes nothing, then runs its ``then``
steps once, in order. To turn a step off, leave it out of the list; the order of the list is
the order of the steps. ``default(ndim)`` is pyvane's refinement for 2D images or 3D stacks.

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
- ``SplitCrossings``: the larger bend of the two lines, in degrees, against ``bend``;
- ``CutDippedZBridges``: the relative dip of the contrast along the edge, against ``dip``.

The changes a step makes as a consequence of its decisions get their own action and NaN:
``PruneSpurs`` merges the node a removed leaf leaves with two edges ("merge_degree_two",
"merge_edge"), and ``CollapseJunctions`` moves the edges of the merged junction onto the
kept one ("move_edge"). The decisions of ``MergeDegreeTwo``, ``PlaceLeafTips`` and
``MarkBorder`` have no measure (NaN).

Usage::

    from pyvane import refinement as ref
    raw = pyvane.graph.build(skeleton)
    result = ref.default(ndim=3).run(raw, label)
    result.graph, result.decisions

    ref.default(ndim=3).replace(ref.PruneSpurs(reach=3))
    ref.default(ndim=3).without(ref.MergeTunnels)
    ref.default(ndim=3).insert(ref.CutDippedZBridges(), before="RemoveContacts")   # dense stacks;
    # needs run(..., contrast=...), the contrast the label was thresholded on
"""

from pyvane.refinement.base import Context, Decision, Step
from pyvane.refinement.border import MarkBorder
from pyvane.refinement.contacts import RemoveContacts
from pyvane.refinement.crossings import SplitCrossings
from pyvane.refinement.degree_two import MergeDegreeTwo
from pyvane.refinement.gaps import BridgeGaps
from pyvane.refinement.junctions import CollapseJunctions
from pyvane.refinement.refiner import STEPS, Refiner, RefineResult, default, from_dict
from pyvane.refinement.spurs import PruneSpurs
from pyvane.refinement.tips import PlaceLeafTips
from pyvane.refinement.tunnels import MergeTunnels
from pyvane.refinement.zbridges import CutDippedZBridges

__all__ = [
    "STEPS",
    "BridgeGaps",
    "CollapseJunctions",
    "Context",
    "CutDippedZBridges",
    "Decision",
    "MarkBorder",
    "MergeDegreeTwo",
    "MergeTunnels",
    "PlaceLeafTips",
    "PruneSpurs",
    "RefineResult",
    "Refiner",
    "RemoveContacts",
    "SplitCrossings",
    "Step",
    "default",
    "from_dict",
]
