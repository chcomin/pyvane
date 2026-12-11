"""Python Vascular Network Analysis: from a binary label of blood vessels to their graph and its
measures.

The stages, one subpackage each:

- ``io``: images and stacks read as ``Volume`` objects (data and pixel or voxel size);
- ``segmentation``: the binary label (a separate step: its settings depend on the acquisition);
- ``skeletonization``: the label's medial lines;
- ``graph``: the graph of the skeleton, and its mapping back onto the label;
- ``refinement``: the graph's artifacts removed, step by step;
- ``metrics``: lengths, radii, tortuosity, densities.

``extract`` runs the stages from the label to the measured graph.
"""

from pyvane import graph, io, metrics, refinement, segmentation, skeletonization
from pyvane.pipeline import Extraction, extract
from pyvane.skeletonization import skeletonize
from pyvane.volume import Volume, resample

__all__ = ["Extraction", "Volume", "extract", "graph", "io", "metrics", "refinement", "resample",
           "segmentation", "skeletonization", "skeletonize"]
