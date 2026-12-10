"""Vertical bridges between vessels stacked in Z (pyvane.graph.zbridges, refine.CutDippedZBridges)."""

import numpy as np
import pytest
from conftest import draw_tubes as draw

from pyvane import refine as ref
from pyvane.graph.creation import build
from pyvane.graph.zbridges import dip_depth, dipped_z_bridges, steep_interior_edges
from pyvane.skeletonization import skeletonize


def test_dip_depth():
    assert dip_depth([1, 2, 3]) == (0.0, 0.0)                  # one maximum
    dip, relative = dip_depth([4, 1, 2, 3])
    assert dip == pytest.approx(2.0) and relative == pytest.approx(2 / 3)
    assert dip_depth([2, 1])[1] == 0.0                          # too short


def _stacked_vessels():
    """Two vessels along x at z 6 and z 20, joined by a vertical bridge at x 40, each with a
    side branch (so that the bridge ends at junctions). The contrast is high on the vessels
    and low in the middle of the bridge."""
    segments = [((6, 20, 5), (6, 20, 75)), ((20, 20, 5), (20, 20, 75)),
                ((6, 20, 40), (20, 20, 40)),
                ((6, 20, 40), (6, 5, 40)), ((20, 20, 40), (20, 35, 40))]
    label = draw((27, 40, 80), segments, 2)
    contrast = np.where(label, 10.0, 0.0).astype(np.float32)
    contrast[11:16, :, 36:45] *= 0.3                            # the dip, between the vessels
    return label, contrast


def test_the_bridge_is_a_steep_interior_edge_and_is_cut():
    label, contrast = _stacked_vessels()
    graph = build(skeletonize(label))
    steep = steep_interior_edges(graph, (1, 1, 1))
    assert len(steep) == 1
    (cut,) = dipped_z_bridges(graph, contrast, (1, 1, 1), dip=0.5)
    assert cut[3] == pytest.approx(0.7, abs=0.05)


def test_step_cuts_the_bridge_and_records_the_dip():
    label, contrast = _stacked_vessels()
    graph = build(skeletonize(label))
    refiner = ref.default(3).insert(ref.CutDippedZBridges(dip=0.5), before="RemoveContacts")
    result = refiner.run(graph, label, contrast=contrast)
    cuts = [d for d in result.decisions if d.action == "cut_z_bridge"]
    assert len(cuts) == 1
    assert cuts[0].threshold == 0.5 and cuts[0].value >= 0.5
    import networkx as nx
    assert nx.number_connected_components(result.graph) == 2


def test_step_keeps_the_bridge_without_a_dip():
    label, _ = _stacked_vessels()
    graph = build(skeletonize(label))
    flat = np.where(label, 10.0, 0.0).astype(np.float32)
    refiner = ref.default(3).insert(ref.CutDippedZBridges(dip=0.5), before="RemoveContacts")
    result = refiner.run(graph, label, contrast=flat)
    assert not [d for d in result.decisions if d.action == "cut_z_bridge"]


def test_step_needs_the_contrast_and_3d():
    label, _ = _stacked_vessels()
    graph = build(skeletonize(label))
    refiner = ref.default(3).insert(ref.CutDippedZBridges(), before="RemoveContacts")
    with pytest.raises(ValueError, match="contrast"):
        refiner.run(graph, label)
    with pytest.raises(ValueError):
        ref.default(2).insert(ref.CutDippedZBridges(), before="RemoveContacts").check(2)


def test_step_round_trips_through_a_dict():
    refiner = ref.default(3).insert(ref.CutDippedZBridges(dip=0.4), before="RemoveContacts")
    assert ref.from_dict(refiner.to_dict()) == refiner
