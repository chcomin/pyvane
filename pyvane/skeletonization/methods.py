"""The skeletonization methods and the function ``skeletonize``, which calls one of them by name."""

import numpy as np


def skeletonize_lee(image: np.ndarray, elongation: float = 1.0) -> np.ndarray:
    """Lee's thinning with the end points preserved (``pyvane.skeletonization.lee``).

    Args:
        image: 2D or 3D binary image.
        elongation: Only for 3D images. The number of times the objects are taller than wide
            along z, for example because the microscope blurs the image more along z. The
            object is thinned as if its z coordinates were divided by this factor, which must
            be at least 1.
    """
    from pyvane.skeletonization.lee import skeletonize
    return skeletonize(image, elongation)


def skeletonize_skimage(image: np.ndarray) -> np.ndarray:
    """scikit-image's Lee thinning (``skimage.morphology.skeletonize``)."""
    from skimage.morphology import skeletonize
    return skeletonize(np.asarray(image) != 0).astype(bool)


def skeletonize_multiscale(image: np.ndarray, spacing=(1.0, 1.0, 1.0), scale: float = 2.0,
                           elongation: float = 1.0) -> np.ndarray:
    """The salient skeleton (``pyvane.skeletonization.multiscale``), in which a branch is kept
    only when it protrudes beyond the ball of its parent vessel scaled by ``scale``.

    Args:
        image: 2D or 3D binary image.
        spacing: The size of a voxel along (z, y, x), or of a pixel along (y, x) in 2D. The
            distances that decide which branches are kept are measured with it.
        scale: The factor, larger than 1, by which the balls are enlarged. Larger values
            remove longer protrusions.
        elongation: Only for 3D images; the z spacing is divided by this factor.
    """
    from pyvane.skeletonization.multiscale import skeletonize
    return skeletonize(image, spacing=spacing, scale=scale, elongation=elongation)


def skeletonize_palagyi_kuba(image: np.ndarray) -> np.ndarray:
    """Palágyi and Kuba's parallel thinning, which removes voxels from the six directions in
    turn (``pyvane.skeletonization.palagyi_kuba``).
    """
    from pyvane.skeletonization.palagyi_kuba import skeletonize
    return skeletonize(image)


METHODS = {
    "lee": skeletonize_lee,
    "skimage": skeletonize_skimage,
    "multiscale": skeletonize_multiscale,
    "palagyi_kuba": skeletonize_palagyi_kuba,
}


def skeletonize(image: np.ndarray, method: str = "lee", **options) -> np.ndarray:
    """The skeleton of a binary image, computed with the method named by ``method``.

    A skeleton is one voxel wide, runs along the middle of the object, and has the topology of the
    object (taken as 26-connected, with a 6-connected background, in 3D; 8- and 4-connected in
    2D). The methods differ in which small branches they keep:

    - "lee" (the default) is Lee's directional thinning with the end points of the skeleton
      preserved (``pyvane.skeletonization.lee``). It grows few spurious branches. A leaf branch
      whose width is an even number of voxels can be lost; that module explains why and how its
      version avoids most of these losses.
    - "skimage" is scikit-image's implementation of Lee's method. It also erodes the free ends of
      branches of even width and can delete isolated objects of even width. It is kept to compare
      with results obtained with it.
    - "multiscale" is the salient skeleton (``pyvane.skeletonization.multiscale``). Voxels are
      removed in the order of their distance to the background, and an end point is kept only where
      its branch protrudes beyond the ball of its parent vessel scaled by a factor, so short bumps
      on the surface do not become branches.
    - "palagyi_kuba" is Palágyi and Kuba's parallel thinning, which removes voxels from the six
      directions in turn (``pyvane.skeletonization.palagyi_kuba``). Its result does not depend on
      the order in which voxels are visited, but it keeps more of the thin fins that the surface
      grows, which become spurious branches.

    Args:
        image: 2D or 3D binary image, in which nonzero values belong to the object.
        method: "lee", "skimage", "multiscale" or "palagyi_kuba".
        **options: Options passed on to the method: ``elongation`` for "lee", and ``spacing``,
            ``scale`` and ``elongation`` for "multiscale".

    Returns:
        The boolean skeleton, with the shape of ``image``.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {sorted(METHODS)}")
    return METHODS[method](image, **options)
