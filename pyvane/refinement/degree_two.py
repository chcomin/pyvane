"""The refinement step ``MergeDegreeTwo``."""

from __future__ import annotations

from dataclasses import dataclass, field

from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.refinement.base import _recorded


@dataclass(frozen=True)
class MergeDegreeTwo:
    """Merges the two edges of every node of degree two into a single edge.

    A node with two edges is not a junction, only a point along a vessel. Such nodes are left by
    the other steps, for example when a side branch is removed from a vessel, and this step
    removes them so that each vessel segment between two junctions is one edge. It has no setting.
    """

    name: str = field(default="MergeDegreeTwo", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        return _recorded(self.name, graph, lambda: merge_degree_two_nodes(graph, keep_rings=ctx.keep_rings),
                         "merge_degree_two", "merge_edge")
