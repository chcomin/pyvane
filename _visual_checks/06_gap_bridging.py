# %% [markdown]
# # BridgeGaps: breaks in a vessel
#
# Rule (`BridgeGaps(max_gap)`, `graph.gaps.bridge_gaps`): two leaf tips are joined by a
# straight edge when they are at most `max_gap` tip radii apart and each points at the other
# within 45 degrees. A tip's radius is the median distance to the background along its edge
# (the larger of the two tips' radii is used), and its direction is taken over the last 2 tip
# radii of its edge. Tips are joined in order of gap (weighted by the angle), each tip at most
# once. Only tips are joined: a tip facing the side of a vessel is left alone.
#
# `BridgeGaps(max_gap=6)` is in the 3D default; in 2D it is an option. Sweep: off, 3, 6, 12;
# the expected counts are those at 6 in every variant.
#
# Units: a tube drawn with radius 2 measures a tip radius of about 3 voxels (the distance from
# the axis to the nearest background voxel), so 6 tip radii are about 18 voxels between tips.
# The skeleton of a vessel end stops near the center of its round cap, so the tips are about
# as far apart as the tube axes' ends. Bridges are drawn in lime.

# %%
import sys
from pathlib import Path

HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
sys.path[:0] = [str(HERE), str(HERE.parent)]

from labels import Sample, Scene  # noqa: E402
from pipeline import OFF  # noqa: E402
from report import Report  # noqa: E402

from pyvane import refine as ref  # noqa: E402

report = Report("06_gap_bridging")
GAP_VALUES = [OFF, 3.0, 6.0, 12.0]
MID, RADIUS = 8, 2

# %% [markdown]
# ## Breaks of increasing length
# Four vessels (radius 2) along x, each broken once; the axis ends are 8, 14, 24 and 40 voxels
# apart (about 2.7, 4.7, 8 and 13 tip radii).
#
# **What to look for**
# - At 6, the two shortest breaks are bridged (6 pieces left of 8); at 12, the 24-voxel one
#   too; at 3, the shortest only (2.7 radii, near the threshold).
# - The bridge is a straight edge from tip to tip, and the vessel becomes one edge again (the
#   degree-2 nodes are merged).
# - Elongated: the z-spurs are removed before the bridging and do not produce false tips. The
#   tips sit at the axis depth (`PlaceLeafTips`), so the directions are along x, but the
#   14-voxel break is not bridged: the tips stop at the axis ends, 6.3 tip radii apart, while
#   in the round label the thinning reaches one voxel past each axis end (5.4 radii). This is
#   the threshold's calibration, not a tilt (expected counts set accordingly).

# %%
breaks = Scene((17, 140, 150))
for row, gap in enumerate([8, 14, 24, 40]):
    y = 20 + 33 * row
    left_end = 75 - gap // 2
    breaks.tube((MID, y, 8), (MID, y, left_end), RADIUS)
    breaks.tube((MID, y, left_end + gap), (MID, y, 142), RADIUS)
breaks_sample = Sample(
    "breaks", breaks, "breaks of 8-40 voxels",
    expected={"all": {"bridges": 2, "components": 6, "branch_points": 0, "leaves": 12},
              "3D elongated": {"bridges": 1, "components": 7, "leaves": 14}})
breaks_results = report.sweep(breaks_sample, ref.BridgeGaps, "max_gap", GAP_VALUES,
                              expected_value=6.0)

# %%
report.viewer(breaks_sample, "3D elongated")

# %% [markdown]
# ## Tips that do not face each other
# Four pairs of vessel ends (radius 2), each about 10 voxels apart:
# - row 1: offset sideways by 4 voxels over a 10-voxel gap (22 degrees off the axis): bridged;
# - row 2: offset sideways by 10 voxels over an 8-voxel gap (51 degrees): not bridged;
# - row 3: two vessels side by side, their ends passing each other (one points +x, the other
#   -x, 10 voxels apart in y and overlapping by 10 in x): the line between the tips points
#   backwards for both, not bridged;
# - row 4: a vessel ending 8 voxels short of the side of another vessel (a T with a gap): one
#   tip only, not bridged.
#
# **What to look for**
# - One bridge, on row 1.
# - No bridge joins tips of different rows (they are 30 voxels apart, beyond 6 tip radii).

# %%
alignment = Scene((17, 150, 120))
alignment.tube((MID, 20, 8), (MID, 20, 55), RADIUS).tube((MID, 24, 65), (MID, 24, 112), RADIUS)
alignment.tube((MID, 50, 8), (MID, 50, 56), RADIUS).tube((MID, 60, 64), (MID, 60, 112), RADIUS)
alignment.tube((MID, 80, 8), (MID, 80, 65), RADIUS).tube((MID, 90, 55), (MID, 90, 112), RADIUS)
alignment.tube((MID, 140, 8), (MID, 140, 112), RADIUS).tube((MID, 105, 60), (MID, 130, 60), RADIUS)
alignment_sample = Sample(
    "tip_alignment", alignment, "tips offset, passing, or facing a vessel's side",
    expected={"all": {"bridges": 1, "components": 7}})
alignment_results = report.sweep(alignment_sample, ref.BridgeGaps, "max_gap", GAP_VALUES,
                                 expected_value=6.0)

# %% [markdown]
# ## Breaks across depths (3D only)
# Two vessels (radius 2) along x, each broken into two pieces at different depths:
# - top: the pieces' axes 6 voxels apart in z over a 10-voxel gap in x (31 degrees): bridged;
# - bottom: 12 voxels apart in z over an 8-voxel gap (56 degrees): not bridged.
#
# **What to look for**
# - One bridge, visible in the XZ row as a slanted segment.
# - Elongated: the labels of the two pieces overlap in z; the tips sit at the axis depth
#   (`PlaceLeafTips`), so the angles are the same as in the round label.

# %%
depth = Scene((29, 80, 120))
depth.tube((11, 20, 8), (11, 20, 55), RADIUS).tube((17, 20, 65), (17, 20, 112), RADIUS)
depth.tube((8, 60, 8), (8, 60, 56), RADIUS).tube((20, 60, 64), (20, 60, 112), RADIUS)
depth_sample = Sample(
    "depth_breaks", depth, "breaks with the pieces at different depths",
    expected={"all": {"bridges": 1, "components": 3}}, only=("3D round", "3D elongated"))
depth_results = report.sweep(depth_sample, ref.BridgeGaps, "max_gap", GAP_VALUES,
                             expected_value=6.0)

# %%
report.viewer(depth_sample, "3D elongated")

# %%
report.finish()
