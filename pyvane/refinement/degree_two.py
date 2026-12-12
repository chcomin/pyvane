"""The refinement step ``MergeDegreeTwo``."""

from __future__ import annotations

from dataclasses import dataclass, field

from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.refinement.base import _run_and_record


@dataclass(frozen=True)
class MergeDegreeTwo:
    """Merges the two edges of every node of degree two into a single edge.

    A node with two edges is not a junction, only a point along a vessel. Such nodes are left by
    the other steps, for example when a side branch is removed from a vessel, and this step
    removes them so that each vessel segment between two junctions is one edge. It has no setting.
    """

    name: str = field(default="MergeDegreeTwo", init=False, repr=False)
    supported_ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, context):
        pass

    def __call__(self, graph, context):
        return _run_and_record(self.name, graph,
                               lambda: merge_degree_two_nodes(graph, keep_rings=context.keep_rings),
                               "merge_degree_two", "merge_edge", "merge_degree_two")
