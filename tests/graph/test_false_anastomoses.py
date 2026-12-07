"""remove_false_anastomoses must not cut a vessel: the two paths around a hole in the label are
left to merge_tunnels."""

import networkx as nx
import numpy as np

from pyvane.graph.creation import create_graph
from pyvane.skeletonization import skeletonize


def test_vessel_with_a_one_pixel_hole_stays_connected():
    yy, xx = np.indices((80, 80))
    label = (np.abs(yy - 40) <= 4) & (xx >= 5) & (xx <= 75)
    label[40, 40] = False                       # a one-pixel hole inside the vessel
    graph = create_graph(skeletonize(label), label)
    assert nx.number_connected_components(graph) == 1
    assert graph.number_of_edges() == 1
