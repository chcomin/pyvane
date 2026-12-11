"""``MergeDegreeTwo``: housekeeping, the two edges of every degree-2 node merged into one."""

from __future__ import annotations

from dataclasses import dataclass, field

from pyvane.graph.edit import merge_degree_two_nodes
from pyvane.refinement.base import _recorded


@dataclass(frozen=True)
class MergeDegreeTwo:
    """Merges the two edges of every degree-2 node into one (``merge_degree_two_nodes``).
    Housekeeping, no knob."""

    name: str = field(default="MergeDegreeTwo", init=False, repr=False)
    ndims: tuple = field(default=(2, 3), init=False, repr=False)

    def prepare(self, graph, ctx):
        pass

    def __call__(self, graph, ctx):
        return _recorded(self.name, graph, lambda: merge_degree_two_nodes(graph, keep_rings=ctx.keep_rings),
                         "merge_degree_two", "merge_edge")
