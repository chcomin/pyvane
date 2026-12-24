"""Shared helpers for the tests: binary images of tubes."""

import numpy as np
import pytest


def draw_tubes(shape, segments, radius):
    """Binary image of tubes of ``radius`` voxels around the segments ((z, y, x), (z, y, x))."""
    zz, yy, xx = np.indices(shape)
    voxels = np.stack([zz, yy, xx], -1).astype(float)
    img = np.zeros(shape, bool)
    for start, end in segments:
        start, end = np.asarray(start, float), np.asarray(end, float)
        axis = end - start
        t = np.clip(((voxels - start) @ axis) / (axis @ axis), 0, 1)
        img |= np.linalg.norm(voxels - (start + t[..., None] * axis), axis=-1) <= radius
    return img


@pytest.fixture
def draw():
    return draw_tubes


def pyvane2_refiner(ndim, min_reach=2.5, max_bridge_length=1.5, keep_rings=True):
    """pyvane 2's refinement, which many tests were written for, without the steps removed since
    (RemoveContacts, MergeHoleLoops): MergeDegreeTwo, PruneSpurs and (3D) CollapseJunctions with its
    settings (a setting of 0 leaves its step out), then (3D) PlaceLeafTips when leaves are pruned
    and (3D) MarkBorder, with lengths along z in voxels."""
    from pyvane import refinement as ref
    steps = [ref.MergeDegreeTwo()]
    if min_reach > 0:
        steps.append(ref.PruneSpurs(min_reach=min_reach))
    if max_bridge_length > 0 and ndim == 3:
        steps.append(ref.CollapseJunctions(max_bridge_length=max_bridge_length))
    tips = (ref.PlaceLeafTips(),) if min_reach > 0 and ndim == 3 else ()
    border = (ref.MarkBorder(),) if ndim == 3 else ()
    return ref.Refiner(repeated_steps=tuple(steps), final_steps=(*tips, *border),
                       keep_rings=keep_rings, z_length_scaling="none")


def pyvane2_graph(skeleton, label, **settings):
    """The graph of a skeleton refined by ``pyvane2_refiner`` with ``settings``."""
    from pyvane.graph import build
    label = np.asarray(label, bool)
    return pyvane2_refiner(label.ndim, **settings).run(build(skeleton), label).graph
