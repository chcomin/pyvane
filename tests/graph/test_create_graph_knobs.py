"""Tests of create_graph's knobs and outputs."""

import numpy as np
from conftest import draw_tubes as draw

from pyvane.graph.creation import create_graph, create_graph_with_mapping
from pyvane.skeletonization import skeletonize

T_SEGMENTS = [((8, 20, 5), (8, 20, 75)), ((8, 20, 40), (8, 55, 40))]


def t_junction():
    img = np.repeat(draw((17, 60, 80), T_SEGMENTS, 3), 3, axis=0)    # 3x taller label
    return skeletonize(img), img


def test_knobs_are_passed_and_recorded():
    skel, img = t_junction()
    tight = create_graph(skel, img, spur_reach=0.1)
    loose = create_graph(skel, img, spur_reach=10.0)
    assert loose.number_of_edges() <= tight.number_of_edges()
    assert loose.graph["params"]["spur_reach"] == 10.0
    default = create_graph(skel, img)
    assert set(default.graph["params"]) == {"spur_reach", "junction_reach", "tunnel_width"}


def test_full_output_and_mapping():
    skel, img = t_junction()
    graph, edt_bg, trash_paths = create_graph(skel, img, full_output=True)
    assert edt_bg.shape == img.shape and isinstance(trash_paths, list)
    assert all("radius" in data for _, data in graph.nodes(data=True))
    assert all("trim_amount" in data and "outer_length" in data
               for *_, data in graph.edges(data=True))
    graph, labeled, id_cl_map = create_graph_with_mapping(skel, img)
    assert labeled.shape == img.shape and id_cl_map
    # most of the foreground is assigned to the graph
    assert (labeled[img] > 0).mean() > 0.8
