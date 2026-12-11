"""Segmentation of vessel images into a binary label: a local threshold in noise units
(``local_threshold``) and the functions it is made of.

The segmentation is a separate step: pyvane's graph extraction (``pyvane.extract``) starts from
the label. No setting fits every acquisition, so check the label before extracting the graph.
"""

from pyvane.segmentation.cleanup import fill_holes, remove_small_components
from pyvane.segmentation.contrast import local_contrast, noise_level
from pyvane.segmentation.sharpening import estimate_axial_sigma, sharpen_axially
from pyvane.segmentation.threshold import DEFAULTS, local_threshold

__all__ = ["DEFAULTS", "estimate_axial_sigma", "fill_holes", "local_contrast", "local_threshold",
           "noise_level", "remove_small_components", "sharpen_axially"]
