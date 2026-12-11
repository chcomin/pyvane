"""The vessel graph: built from a skeleton (``build``), edited in place with pyvane's path
conventions (``pyvane.graph.edit``, ``pyvane.graph.paths``), checked (``pyvane.graph.validate``),
drawn (``graph_to_img``) and mapped back onto the label (``pyvane.graph.label_map``).

The graph is a networkx MultiGraph: nodes have ``center`` (a voxel) and ``pixels``; edges have
``path`` (the voxels between the two centers, from the node of smaller index to the larger one)
and ``length`` (in voxels). ``graph.graph`` records ``ndim``, ``spacing``,
``axial_correction`` and ``img_shape``, which the measures read.
"""

from pyvane.graph.build import build
from pyvane.graph.draw import graph_to_img
from pyvane.graph.edit import to_simple_graph
from pyvane.graph.label_map import (
           attribute_volume,
           centerline_map_to_edges,
           map_label_to_centerline,
)
from pyvane.graph.validate import check_graph

__all__ = ["attribute_volume", "build", "centerline_map_to_edges", "check_graph", "graph_to_img",
           "map_label_to_centerline", "to_simple_graph"]
