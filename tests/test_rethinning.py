import numpy as np
import pytest

import pyvane as pv
from pyvane.refinement import MergeDegreeTwo, PruneBulges, PruneSpurs, Refiner

from graph.test_bulges import _loop_with_bump


def _bulge_refiner(threshold):
    return Refiner(repeated_steps=(MergeDegreeTwo(), PruneBulges(threshold, None)), final_steps=())


def _tips(graph):
    return {tuple(int(c) for c in graph.nodes[n]["center"]) for n in graph.nodes
            if graph.degree(n) == 1}


@pytest.mark.parametrize("height,kept", [(6, False), (10, True)])
def test_kept_leaves_keep_their_tip_and_removed_ones_are_gone(height, kept):
    label = _loop_with_bump(height)
    once = _bulge_refiner(2.0).run(pv.graph.build(pv.skeletonization.skeletonize(label)), label).graph
    result = pv.extract_rethinned(label, (1, 1), refiner=_bulge_refiner(2.0), measure_edges=False)
    graph = result.graph
    assert _tips(graph) == _tips(once)
    assert any(t[0] < 60 for t in _tips(graph)) == kept
    assert not any(t[0] > 140 for t in _tips(graph))         # the corner spur
    sizes = graph.graph["rethinning_sizes"]
    assert len(sizes) >= 2 and sizes[-1] == sizes[-2]


def test_the_final_graph_runs_along_the_final_skeleton():
    label = _loop_with_bump(10)
    result = pv.extract_rethinned(label, (1, 1), refiner=_bulge_refiner(2.0), measure_edges=False)
    skeleton = result.skeleton.data
    for u, v, data in result.graph.edges(data=True):
        path = np.asarray(data["skeleton_path"], int).reshape(-1, 2)
        assert skeleton[tuple(path.T)].all()
    # at the fixed point the last refinement removes nothing
    assert not [d for d in result.decisions if d.step == "PruneBulges"]


def test_rethinning_in_3d():
    z, y, x = np.mgrid[:21, :70, :70]
    label = np.zeros(z.shape, bool)

    def tube(a, b, r):
        p = np.stack([z, y, x], -1).astype(float)
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(p - (a + t[..., None] * (b - a)), axis=-1) <= r

    corners = [(10, 20, 10), (10, 20, 60), (10, 60, 60), (10, 60, 10), (10, 20, 10)]
    for a, b in zip(corners[:-1], corners[1:]):
        label |= tube(a, b, 3)
    label |= tube((10, 20, 35), (10, 5, 35), 2)          # a branch 15 voxels long, radius 2
    label |= tube((10, 60, 35), (10, 64, 35), 2.5)        # a short bump
    refiner = Refiner(repeated_steps=(MergeDegreeTwo(), PruneSpurs(min_reach=2.5)), final_steps=())
    result = pv.extract_rethinned(label, (1, 1, 1), refiner=refiner,
                                  measure_edges=False)
    tips = _tips(result.graph)
    assert len(tips) == 1 and next(iter(tips))[1] < 12
