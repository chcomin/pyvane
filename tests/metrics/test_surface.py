import networkx as nx
import pytest
import numpy as np

from pyvane.graph.build import build
from pyvane.metrics.surface import measure_surface
from pyvane.skeletonization.lee import skeletonize


def _line_graph(path, start, end):
    graph = nx.MultiGraph()
    graph.add_node(0, center=np.array(start))
    graph.add_node(1, center=np.array(end))
    graph.add_edge(0, 1, skeleton_path=np.asarray(path, int))
    return graph


def _bar():
    label = np.zeros((31, 80), bool)
    label[10:21, 5:75] = True        # 11 wide: the axis is row 15, 5 voxels from each side
    return label


def test_radii_of_a_centered_line_in_a_bar():
    label = _bar()
    path = [(15, x) for x in range(6, 74)]
    measures = measure_surface(_line_graph(path, (15, 5), (15, 74)), label)[(0, 1, 0)]
    middle = slice(10, -10)
    # nearest surface voxels are 5 rows away, plus half a voxel
    assert np.allclose(measures["min_radius_vox"][middle], 5.5)
    assert np.all(measures["max_radius_vox"][middle] < 6.5)
    assert not measures["inner"].any()


def test_an_off_center_line_reaches_the_far_side():
    label = _bar()
    path = [(12, x) for x in range(6, 74)]     # 2 rows from the top side, 8 from the bottom
    measures = measure_surface(_line_graph(path, (12, 5), (12, 74)), label)[(0, 1, 0)]
    middle = slice(10, -10)
    assert np.allclose(measures["min_radius_vox"][middle], 2.5)
    assert np.all(measures["max_radius_vox"][middle] >= 8.5)
    assert np.all(measures["mean_radius_vox"][middle] > 4)


def test_points_near_a_junction_are_inner_and_the_others_are_not():
    label = np.zeros((60, 80), bool)
    label[10:19, 5:75] = True                 # bar, 9 wide, axis row 14
    label[14:55, 36:45] = True                # branch down from its middle, axis column 40
    graph = build(skeletonize(label))
    measures = measure_surface(graph, label)
    junction = max(graph.nodes, key=graph.degree)
    for (u, v, key), m in measures.items():
        path = np.asarray(graph[u][v][key]["skeleton_path"]).reshape(-1, 2)
        distance = np.linalg.norm(path - graph.nodes[junction]["center"], axis=1)
        # where the voxels of the edges meet: some points near the junction, none far from it
        assert m["inner"][distance < 6].any()
        assert not m["inner"][distance > 12].any()
        # points without surface voxels of their own are never inner, as in Voreen
        assert not m["inner"][m["surface_count"] == 0].any()


def test_every_edge_and_point_is_measured_in_path_order():
    label = _bar()
    graph = build(skeletonize(label))
    measures = measure_surface(graph, label)
    assert len(measures) == graph.number_of_edges()
    for (u, v, key), m in measures.items():
        n = len(np.asarray(graph[u][v][key]["skeleton_path"]).reshape(-1, 2))
        assert all(len(a) == n for a in m.values())


def test_annotate_surface_writes_edge_radius_and_roundness():
    from pyvane.metrics.surface import annotate_surface
    label = _bar()
    centered = _line_graph([(15, x) for x in range(6, 74)], (15, 5), (15, 74))
    off_center = _line_graph([(12, x) for x in range(6, 74)], (12, 5), (12, 74))
    annotate_surface(centered, label)
    annotate_surface(off_center, label)
    a, b = centered[0][1][0], off_center[0][1][0]
    assert a["surface_radius_vox"] == pytest.approx(5.6, abs=0.3)
    assert a["roundness"] > 0.85
    # off the axis: the mean radius still reaches across, the roundness drops
    assert b["surface_radius_vox"] > 4 and b["roundness"] < 0.5
    assert len(a["surface_inner"]) == 68
