"""Skeletonization of binary images: ``skeletonize(image, method=...)`` and one entry point per
method (``pyvane.skeletonization.methods``)."""

from pyvane.skeletonization.methods import (
                                            METHODS,
                                            skeletonize,
                                            skeletonize_lee,
                                            skeletonize_multiscale,
                                            skeletonize_palagyi_kuba,
                                            skeletonize_skimage,
)

__all__ = ["METHODS", "skeletonize", "skeletonize_lee", "skeletonize_multiscale",
           "skeletonize_palagyi_kuba", "skeletonize_skimage"]
