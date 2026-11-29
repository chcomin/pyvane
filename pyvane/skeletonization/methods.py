"""Entry points of the skeletonization methods and ``skeletonize``, which calls one by name.

Every method takes a 2D or 3D binary image (nonzero is object) and returns a boolean skeleton
of the same shape, one voxel wide, with the topology of the object (26-connected object,
6-connected background).

Methods:

- ``"lee"`` (default): ``skeletonize_lee``, Lee's directional thinning with the end points
  preserved (``pyvane.skeletonization.lee``). Few spurs; can lose a leaf branch whose width in
  voxels is even (see that module).
- ``"skimage"``: ``skeletonize_skimage``, scikit-image's implementation of Lee's method. It
  also erodes the free ends of branches of even width, and isolated objects of even width
  disappear; kept for comparison with earlier results.
- ``"multiscale"``: ``skeletonize_multiscale``, the salient skeleton
  (``pyvane.skeletonization.multiscale``): distance-ordered thinning that keeps an end point
  only where the branch protrudes beyond its parent's scaled ball.
- ``"palagyi_kuba"``: ``skeletonize_palagyi_kuba``, Palágyi and Kuba's 6-subiteration parallel
  curve thinning (``pyvane.skeletonization.palagyi_kuba``). Independent of the visiting
  order; keeps more surface fins (spurs) than Lee.
"""

import numpy as np


def skeletonize_lee(image: np.ndarray, elongation: float = 1.0) -> np.ndarray:
    """Lee's thinning with the end points preserved.

    Args:
        image: 2D or 3D binary image.
        elongation: 3D only: how many times taller than wide the object is along z; the
            object is thinned as if its z coordinates were divided by it (at least 1).
    """
    from pyvane.skeletonization.lee import skeletonize
    return skeletonize(image, elongation)


def skeletonize_skimage(image: np.ndarray) -> np.ndarray:
    """scikit-image's Lee thinning (``skimage.morphology.skeletonize``)."""
    from skimage.morphology import skeletonize
    return skeletonize(np.asarray(image) != 0).astype(bool)


def skeletonize_multiscale(image: np.ndarray, spacing=(1.0, 1.0, 1.0), scale: float = 2.0,
                           elongation: float = 1.0) -> np.ndarray:
    """The salient skeleton: a branch is kept when it protrudes beyond its parent's ball scaled
    by ``scale``.

    Args:
        image: 2D or 3D binary image.
        spacing: Voxel size (z, y, x), or (y, x) in 2D; distances are physical.
        scale: Scale factor of the balls (> 1); larger values remove longer protrusions.
        elongation: 3D only: the z spacing is divided by it.
    """
    from pyvane.skeletonization.multiscale import skeletonize
    return skeletonize(image, spacing=spacing, scale=scale, elongation=elongation)


def skeletonize_palagyi_kuba(image: np.ndarray) -> np.ndarray:
    """Palágyi and Kuba's 6-subiteration curve thinning."""
    from pyvane.skeletonization.palagyi_kuba import skeletonize
    return skeletonize(image)


METHODS = {
    "lee": skeletonize_lee,
    "skimage": skeletonize_skimage,
    "multiscale": skeletonize_multiscale,
    "palagyi_kuba": skeletonize_palagyi_kuba,
}


def skeletonize(image: np.ndarray, method: str = "lee", **options) -> np.ndarray:
    """Skeleton of a binary image with the given method.

    Args:
        image: 2D or 3D binary image (nonzero is object).
        method: "lee" (default), "skimage", "multiscale" or "palagyi_kuba".
        **options: Options of the method (``elongation`` for "lee"; ``spacing``, ``scale``,
            ``elongation`` for "multiscale").

    Returns:
        Boolean skeleton with the shape of ``image``.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {sorted(METHODS)}")
    return METHODS[method](image, **options)
