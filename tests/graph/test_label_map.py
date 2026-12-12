"""The label mapped onto the refined graph (pyvane.graph.label_map)."""

import numpy as np
from conftest import draw_tubes as draw

import pyvane as pv
from pyvane.graph import attribute_image, centerline_map_to_edges, map_label_to_centerline

T_SEGMENTS = [((8, 20, 5), (8, 20, 75)), ((8, 20, 40), (8, 55, 40))]


def test_label_voxels_go_to_edges_and_junctions():
    label = draw((17, 60, 80), T_SEGMENTS, 3)
    result = pv.extract(label)
    graph = result.graph
    labeled, centerline_of_id, node_of_id = map_label_to_centerline(graph, label, result.removed_paths)
    assert labeled.shape == label.shape and not node_of_id
    assert (labeled[label] > 0).mean() > 0.8 and not labeled[~label].any()
    edges = {tuple(sorted(e[:2])) + (e[2],) for e in graph.edges(keys=True)}
    assert {tuple(sorted(c["edge"][:2])) + (c["edge"][2],) for c in centerline_of_id.values()} <= edges

    with_junctions = map_label_to_centerline(graph, label, result.removed_paths, junctions=True)
    (junction,) = with_junctions[2].values()
    assert graph.degree(junction) == 3

    per_edge, edge_of_id = centerline_map_to_edges(labeled, centerline_of_id)
    assert len(edge_of_id) == graph.number_of_edges()
    radius = attribute_image(graph, per_edge, edge_of_id=edge_of_id, edge_attribute="mean_radius")
    assert np.isnan(radius[~label]).all() and np.nanmax(radius) > 0
