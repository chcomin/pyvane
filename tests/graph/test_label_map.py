"""The label mapped onto the refined graph (pyvane.graph.label_map)."""

import networkx as nx
import numpy as np
from conftest import draw_tubes as draw

import pyvane as pv
from pyvane.graph import attribute_image, centerline_map_to_edges, map_label_to_centerline

T_SEGMENTS = [((8, 20, 5), (8, 20, 75)), ((8, 20, 40), (8, 55, 40))]


def test_label_voxels_go_to_edges_and_junctions():
    label = draw((17, 60, 80), T_SEGMENTS, 3)
    result = pv.extract(label)
    graph = result.graph
    labeled, centerline_of_id, node_of_id = map_label_to_centerline(graph, label)
    assert labeled.shape == label.shape and not node_of_id
    assert (labeled[label] > 0).mean() > 0.8 and not labeled[~label].any()
    edges = {tuple(sorted(e[:2])) + (e[2],) for e in graph.edges(keys=True)}
    assert {tuple(sorted(c["edge"][:2])) + (c["edge"][2],) for c in centerline_of_id.values()} <= edges

    with_junctions = map_label_to_centerline(graph, label, junctions=True)
    (junction,) = with_junctions[2].values()
    assert graph.degree(junction) == 3

    per_edge, edge_of_id = centerline_map_to_edges(labeled, centerline_of_id)
    assert len(edge_of_id) == graph.number_of_edges()
    radius = attribute_image(graph, per_edge, edge_of_id=edge_of_id, edge_attribute="mean_radius")
    assert np.isnan(radius[~label]).all() and np.nanmax(radius) > 0


def test_label_around_a_removed_spur_goes_to_the_vessel():
    label = np.zeros((40, 80), bool)
    label[16:24, 4:76] = True
    label[8:16, 36:42] = True   # a bump, whose spur the refinement removes
    refiner = pv.refinement.default(2).replace(pv.refinement.PruneBulges(3.0, None))
    result = pv.extract(label, refiner=refiner)
    assert len(result.removed_paths) == 1 and result.graph.number_of_edges() == 1
    # the removed path is the spur's path in the bump's spurious part
    assert result.removed_voxels[tuple(result.removed_paths[0].T)].all()
    labeled, centerline_of_id, _ = map_label_to_centerline(result.graph, label)
    assert (labeled[label] > 0).all()
    assert set(np.unique(labeled[label]).tolist()) == set(centerline_of_id)


def test_shared_and_outside_voxels_are_seeded_once():
    """Two edges over the same voxels, one running out of the label: every id returned is in the
    image and each voxel belongs to the first edge that reaches it."""
    label = np.zeros((20, 30), bool)
    label[8:12, 2:28] = True
    graph = nx.MultiGraph()
    for node, center in enumerate([(10, 3), (10, 26), (2, 26)]):
        graph.add_node(node, center=np.array(center))
    graph.add_edge(0, 1, skeleton_path=np.array([(10, x) for x in range(4, 26)]))
    up = [(y, 26) for y in range(9, 2, -1)]   # leaves the label at y = 7
    graph.add_edge(0, 2, skeleton_path=np.array([(10, x) for x in range(4, 26)] + up))
    labeled, centerline_of_id, _ = map_label_to_centerline(graph, label)
    assert set(np.unique(labeled[label]).tolist()) == set(centerline_of_id)
    edges = [c["edge"] for c in centerline_of_id.values()]
    assert edges.count((0, 1, 0)) == 22 and edges.count((0, 2, 0)) == 2   # (9, 26) and (8, 26)


def test_junction_regions_that_overlap_split_the_path():
    label = draw((17, 60, 80), T_SEGMENTS, 3)
    graph = pv.extract(label).graph
    graph.graph["elongation"] = 50.0   # regions tall enough to cover the short edges
    labeled, centerline_of_id, node_of_id = map_label_to_centerline(graph, label, junctions=True)
    assert set(np.unique(labeled[labeled > 0]).tolist()) == set(centerline_of_id) | set(node_of_id)


def test_paint_junctions_only_and_edges_with_ids_missing():
    label = draw((17, 60, 80), T_SEGMENTS, 3)
    graph = pv.extract(label).graph
    labeled, centerline_of_id, node_of_id = map_label_to_centerline(graph, label, junctions=True)
    painted = attribute_image(graph, labeled, node_of_id=node_of_id, node_attribute="radius")
    (junction_id,) = node_of_id
    assert np.isfinite(painted[labeled == junction_id]).all()
    assert np.isnan(painted[(labeled > 0) & (labeled != junction_id)]).all()
    extra = dict(centerline_of_id)
    extra[max(extra) + 10] = next(iter(extra.values()))
    _, edge_of_id = centerline_map_to_edges(labeled, extra)
    assert set(edge_of_id.values()) == {c["edge"] for c in centerline_of_id.values()}
