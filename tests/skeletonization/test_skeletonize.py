import numpy as np
import pytest
from scipy import ndimage as ndi

from pyvane.skeletonization import METHODS
from pyvane.skeletonization import skeletonize as skeletonize_any
from pyvane.skeletonization.lee import skeletonize

S26 = np.ones((3, 3, 3))


@pytest.mark.parametrize("w", [1, 2, 3, 4, 5, 6])
def test_bars_of_any_width_keep_a_full_line(w):
    b = np.zeros((w + 6, w + 6, 40), bool)
    b[3:3 + w, 3:3 + w, 5:35] = True
    s = skeletonize(b)
    assert ndi.label(s, S26)[1] == 1
    xs = np.nonzero(s)[2]
    assert xs.max() - xs.min() >= 30 - w - 2


@pytest.mark.parametrize("r,center", [(2.0, 7.5), (3.3, 7.5), (2.0, 7.0), (3.3, 7.0)])
def test_capsules_are_not_removed(r, center):
    z, y, x = np.mgrid[:16, :16, :70]
    xc = np.clip(x, 10, 54)
    cap = np.sqrt((z - center) ** 2 + (y - center) ** 2 + (x - xc) ** 2) <= r
    s = skeletonize(cap)
    xs = np.nonzero(s)[2]
    assert ndi.label(s, S26)[1] == 1
    assert xs.min() <= 10 + r and xs.max() >= 54 - r


def test_topology_is_preserved():
    z, y, x = np.mgrid[:9, :40, :40]
    rr = np.sqrt((y - 20) ** 2 + (x - 20) ** 2)
    ring = (np.abs(rr - 12) <= 2.5) & (np.abs(z - 4) <= 2.5)
    s = skeletonize(ring)
    assert ndi.label(s, S26)[1] == 1
    # the skeleton is a closed loop: removing any voxel keeps it connected
    pts = np.argwhere(s)
    t = s.copy()
    t[tuple(pts[0])] = False
    assert ndi.label(t, S26)[1] == 1
    z, y, x = np.mgrid[:21, :21, :21]
    d = np.sqrt((z - 10) ** 2 + (y - 10) ** 2 + (x - 10) ** 2)
    shell = (d <= 8) & (d >= 5)
    s = skeletonize(shell)
    assert ndi.label(~s)[1] == 2  # the cavity is kept


def test_skeleton_is_thin():
    rng = np.random.default_rng(0)
    vol = ndi.gaussian_filter(rng.random((30, 60, 60)), 3) > 0.52
    s = skeletonize(vol)
    blocks = ndi.convolve(s.astype(np.uint8), np.ones((2, 2, 2), np.uint8), mode="constant")
    assert (blocks == 8).sum() == 0
    assert ndi.label(s, S26)[1] == ndi.label(vol, S26)[1]


def test_dispatcher():
    b = np.zeros((8, 8, 30), np.uint8)
    b[2:6, 2:6, 5:25] = 1
    assert skeletonize_any(b).sum() >= 18          # default: Lee with the end points kept
    assert skeletonize_any(b, method="lee", elongation=1.5).dtype == bool
    with pytest.raises(ValueError):
        skeletonize_any(b, method="other")


def _blob():
    rng = np.random.default_rng(1)
    return ndi.gaussian_filter(rng.random((28, 48, 48)), 2.5) > 0.53


def _betti(mask):
    """Components (26-connected) and cavities (6-connected background pieces off the border)."""
    b0 = ndi.label(mask, S26)[1]
    background, n = ndi.label(np.pad(~mask, 1))
    return b0, n - 1


# scikit-image's thinning deletes small isolated objects of even width, so it does not keep
# the components of the blob (one reason for the "lee" method)
@pytest.mark.parametrize("method", sorted(set(METHODS) - {"skimage"}))
def test_every_method_keeps_components_and_cavities_and_is_thin(method):
    vol = _blob()
    s = skeletonize_any(vol, method=method)
    assert s.shape == vol.shape and s.dtype == bool
    assert not (s & ~vol).any()
    assert _betti(s) == _betti(vol)
    blocks = ndi.convolve(s.astype(np.uint8), np.ones((2, 2, 2), np.uint8), mode="constant")
    assert (blocks == 8).sum() == 0


@pytest.mark.parametrize("method", sorted(METHODS))
def test_every_method_takes_2d_images(method):
    img = np.zeros((30, 40), bool)
    img[10:16, 4:36] = True
    img[4:26, 18:22] = True
    s = skeletonize_any(img, method=method)
    assert s.shape == img.shape and s.dtype == bool
    assert ndi.label(s, np.ones((3, 3)))[1] == 1


def _t_shape(width, n=40, stem=14):
    """A through-bar along y and a stem along +x, square cross-sections of the given width."""
    m = np.zeros((n, n, n), bool)
    c = n // 2
    sl = slice(c - width // 2, c - width // 2 + width)
    m[sl, 4:n - 4, sl] = True
    m[sl, sl, c:c + stem] = True
    return m


@pytest.mark.parametrize("width", [2, 3, 4, 5, 6])
def test_palagyi_kuba_keeps_every_branch_of_a_t(width):
    from pyvane.graph.build import _graph_from_skeleton
    graph = _graph_from_skeleton(skeletonize_any(_t_shape(width), method="palagyi_kuba"))
    assert sum(1 for n in graph.nodes if graph.degree(n) == 1) == 3


@pytest.mark.parametrize("width,voxels", [(2, 43), (3, 42), (4, 40), (5, 39)])
def test_palagyi_kuba_matches_the_original_c_code(width, voxels):
    """Voxel counts of the C implementation pyvane used through ctypes (same shapes)."""
    assert skeletonize_any(_t_shape(width), method="palagyi_kuba").sum() == voxels


def _end_points(skeleton):
    """The voxels of a skeleton with exactly one neighbor (8- or 26-connectivity)."""
    footprint = np.ones((3,) * skeleton.ndim)
    neighbors = ndi.convolve(skeleton.astype(int), footprint, mode="constant") - 1
    return {tuple(p) for p in np.argwhere(skeleton & (neighbors == 1))}


def _tube_t(radius=2.5):
    """A 3D T of round tubes: a bar along x and a branch along y from its middle."""
    z, y, x = np.mgrid[:13, :40, :50]
    bar = (z - 6) ** 2 + (y - 8) ** 2 <= radius ** 2
    bar &= (x >= 5) & (x <= 44)
    branch = (z - 6) ** 2 + (x - 25) ** 2 <= radius ** 2
    branch &= (y >= 8) & (y <= 34)
    return bar | branch


def test_defaults_of_the_new_options_change_nothing():
    t = _tube_t()
    assert np.array_equal(skeletonize(t), skeletonize(t, fixed=None, preserve_ends=True))
    assert np.array_equal(skeletonize(t), skeletonize(t, fixed=np.zeros(t.shape, bool)))


def test_without_end_preservation_a_tree_shrinks_to_one_voxel():
    t = _tube_t()
    assert skeletonize(t, preserve_ends=False).sum() == 1
    bar = np.zeros((20, 60), bool)
    bar[5:14, 5:55] = True
    assert skeletonize(bar, preserve_ends=False).sum() == 1


def test_without_end_preservation_a_loop_stays_a_loop():
    y, x = np.mgrid[:60, :60]
    ring = np.abs(np.hypot(y - 30, x - 30) - 18) <= 3
    s = skeletonize(ring, preserve_ends=False)
    assert ndi.label(s, np.ones((3, 3)))[1] == 1
    assert not _end_points(s)
    assert s.sum() > 80


def test_fixed_voxels_hold_branches_and_the_others_shrink_back():
    t = _tube_t()
    tips = [(6, 8, 5), (6, 8, 44)]           # the two ends of the bar; the branch end is free
    fixed = np.zeros(t.shape, bool)
    for p in tips:
        fixed[p] = True
    s = skeletonize(t, fixed=fixed, preserve_ends=False)
    assert all(s[p] for p in tips)
    assert _end_points(s) == set(tips)
    assert ndi.label(s, S26)[1] == 1
    # the free branch shrank back to the bar: no skeleton voxel far along y
    assert np.argwhere(s)[:, 1].max() <= 10


def test_fixed_voxels_outside_the_object_are_ignored():
    bar = np.zeros((20, 60), bool)
    bar[5:14, 5:55] = True
    fixed = np.zeros(bar.shape, bool)
    fixed[0, 0] = True
    assert skeletonize(bar, fixed=fixed, preserve_ends=False).sum() == 1


def test_fixed_must_match_the_image_shape():
    with pytest.raises(ValueError):
        skeletonize(np.ones((5, 5), bool), fixed=np.zeros((4, 4), bool))
