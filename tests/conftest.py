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


def knob_refiner(ndim, spur_reach=2.5, junction_reach=1.5, tunnel_width=3.0, keep_rings=True):
    """pyvane 2's refinement, which many tests were written for: the five steps with its three
    knobs (a knob of 0 leaves its step out), then (3D) PlaceLeafTips when leaves are pruned and
    MarkBorder, with lengths along z in pixels."""
    from pyvane import refinement as ref
    steps = [ref.MergeDegreeTwo(), ref.RemoveContacts()]
    if spur_reach > 0:
        steps.append(ref.PruneSpurs(reach=spur_reach))
    if junction_reach > 0:
        steps.append(ref.CollapseJunctions(reach=junction_reach))
    if tunnel_width > 0:
        steps.append(ref.MergeTunnels(width=tunnel_width))
    tips = (ref.PlaceLeafTips(),) if spur_reach > 0 and ndim == 3 else ()
    return ref.Refiner(steps=tuple(steps), then=(*tips, ref.MarkBorder()), keep_rings=keep_rings,
                       z_lengths="pixels")


def knob_graph(skeleton, label, **knobs):
    """The graph of a skeleton refined by ``knob_refiner`` with ``knobs``."""
    from pyvane.graph import build
    label = np.asarray(label, bool)
    return knob_refiner(label.ndim, **knobs).run(build(skeleton), label).graph
