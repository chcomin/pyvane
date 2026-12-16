"""Label regularization (pyvane.segmentation.regularize_label): ladders cut into one slit unless
that splits a piece, the median's changes guarded per cluster against a limit capped by the mean
vessel width, new pieces at the image side reverted, one-voxel holes filled only where pinched
off at a corner; pieces never joined or split."""

import numpy as np
import pytest
from scipy import ndimage as ndi

import pyvane as pv
from pyvane.segmentation import regularization
from pyvane.segmentation import regularize_label

SIDES_AND_CORNERS = np.ones((3, 3), bool)


def enclosed_holes(label):
    background, count = ndi.label(~label)
    on_side = np.concatenate([background[0], background[-1], background[:, 0], background[:, -1]])
    return len(set(range(1, count + 1)) - set(on_side.tolist()))


def pieces(label):
    return ndi.label(label, SIDES_AND_CORNERS)[1]


def zigzag_ladder(label, row, first_x, last_x):
    """One-voxel holes alternating between ``row`` and ``row + 1``, each touching the next at a
    corner: two vessels barely merged."""
    for x in range(first_x, last_x + 1):
        label[row + 1 if x % 2 == 0 else row, x] = False


def test_straight_vessel_is_unchanged():
    label = np.zeros((30, 50), bool)
    label[10:16, :] = True                                          # runs out of the image
    result = regularize_label(label, (0.5, 0.5))
    assert np.array_equal(result.data, label) and result.spacing == (0.5, 0.5)
    assert result.metadata["regularization"]["clusters"] == 0


def test_ragged_outline_is_smoothed():
    label = np.zeros((30, 50), bool)
    label[10:16, :] = True
    label[9, 20] = True                                             # a one-voxel bump
    label[15, 30] = False                                           # a one-voxel notch
    result = regularize_label(label)
    expected = np.zeros_like(label)
    expected[10:16, :] = True
    assert np.array_equal(result.data, expected)
    assert result.metadata["regularization"]["removed_voxels"] == 1
    assert result.metadata["regularization"]["added_voxels"] == 1


def test_ladder_becomes_one_slit():
    label = np.zeros((25, 40), bool)
    label[9:16, 4:36] = True
    zigzag_ladder(label, 12, 8, 22)
    result = regularize_label(label)
    assert enclosed_holes(label) == 15 and enclosed_holes(result.data) == 1
    assert pieces(result.data) == 1
    assert result.metadata["regularization"]["cut_voxels"] > 0


def test_ladder_that_is_the_only_connection_is_not_cut():
    """Two vessels joined only by a ladder: cutting it would separate them, so the piece check
    leaves it uncut."""
    label = np.zeros((25, 40), bool)
    label[9:12, :] = True
    label[13:16, :] = True
    label[12, 8:23] = True
    zigzag_ladder(label, 12, 8, 22)
    result = regularize_label(label)
    assert result.metadata["regularization"]["cut_voxels"] == 0
    assert pieces(result.data) == 1


def test_mean_width_of_a_strip():
    label = np.zeros((30, 200), bool)
    label[10:16, 10:190] = True
    assert regularization.mean_width(label) == pytest.approx(6, rel=0.05)
    assert regularization.mean_width(np.zeros((5, 5), bool)) == np.inf


def test_limit_is_capped_by_the_mean_width():
    """Filling the gap between two vessels side by side makes a region about twice as wide; the
    limit is held at twice the mean width of the label instead."""
    label = np.zeros((40, 80), bool)
    label[8:14, :] = True
    label[15:21, :] = True
    filled = label.copy()
    filled[14, 20:40] = True
    clusters, count = ndi.label(filled != label, SIDES_AND_CORNERS)
    (limit,) = regularization.cluster_limits(label, filled, clusters, count)
    local_width = 2 * ndi.distance_transform_edt(filled).max()
    assert limit == pytest.approx(regularization.CEILING_WIDTHS * regularization.mean_width(label))
    assert limit < local_width

    # below the ceiling, the limit is the local width: twice the distance to the background at
    # the middle of a vessel 3 voxels wide
    thin = np.zeros((40, 80), bool)
    thin[10:13, :] = True
    pierced = thin.copy()
    pierced[11, 40] = False
    clusters, count = ndi.label(pierced != thin, SIDES_AND_CORNERS)
    assert regularization.cluster_limits(thin, pierced, clusters, count)[0] == pytest.approx(4.0)


def test_a_length_at_the_limit_is_accepted():
    """Removing a one-voxel bump has a depth of exactly 1: accepted at a limit of 1, rejected
    below it."""
    label = np.zeros((20, 30), bool)
    label[8:12, :] = True
    label[7, 15] = True
    smoothed = label.copy()
    smoothed[7, 15] = False
    clusters, count = ndi.label(label != smoothed, SIDES_AND_CORNERS)
    rejects = [bool(regularization._cluster_rejects(label, smoothed, clusters, count, np.array([limit]))[0])
               for limit in (1.0, 1.0 - 1e-3)]
    assert rejects == [False, True]


def test_new_piece_at_the_image_side_is_reverted():
    """A change that leaves a piece made only of added voxels at the image side goes back."""
    label = np.zeros((20, 30), bool)
    label[0:9, 10] = True                                           # a vessel leaving the image
    label[0, 11] = True
    smoothed = label.copy()
    smoothed[0, 10:12] = False                                      # its end shortened, which
    smoothed[0, 12] = True                                          #   passes the four tests, and
    guarded, record = regularization.guard_clusters(label, smoothed)  # a voxel cut off from it
    assert pieces(smoothed) == 2
    assert record["new_side_pieces"] == record["reverted_clusters"] == 1
    assert np.array_equal(guarded, label)


def test_one_voxel_holes_filled_only_when_pinched_off_at_a_corner():
    label = np.zeros((20, 30), bool)
    label[5:15, 5:25] = True
    label[10, 10] = False                                           # a hole of the vessel
    label[5, 15] = False                                            # a notch in the outline,
    label[6, 16] = False                                            #   and a hole at its corner
    expected = label.copy()
    expected[6, 16] = True
    assert np.array_equal(regularization.fill_diagonal_holes(label), expected)


def test_pieces_are_never_joined_or_split():
    """On random blobs, every piece of the result comes from one piece of the label, and no piece
    of the label gives two; small pieces may be deleted."""
    generator = np.random.default_rng(1)
    for _ in range(20):
        noise = ndi.gaussian_filter(generator.normal(size=(100, 100)), 2)
        label = noise > np.quantile(noise, 0.6)
        result = regularize_label(label).data
        before, _ = ndi.label(label, SIDES_AND_CORNERS)
        after, count = ndi.label(result, SIDES_AND_CORNERS)
        both = (before > 0) & (after > 0)
        pairs = set(zip(before[both].tolist(), after[both].tolist()))
        assert len({new for _, new in pairs}) == len(pairs) == count
        assert len({old for old, _ in pairs}) == len(pairs)


def test_only_2d_square_voxels():
    with pytest.raises(NotImplementedError, match="2D"):
        regularize_label(np.zeros((5, 5, 5), bool))
    with pytest.raises(ValueError, match="cubic"):
        regularize_label(np.zeros((5, 5), bool), (1.0, 2.0))


def test_metadata_kept():
    label = pv.Volume(np.zeros((10, 10), bool), (1.0, 1.0), {"unit": "um"})
    result = regularize_label(label)
    assert result.unit == "um" and "regularization" in result.metadata
